import math
from dataclasses import dataclass, fields
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from src.ring_attention import ring_attention
from src.runtime import RuntimeContext, sdpa_attention_context
from src.sequence_parallel import gather_frames
from src.ulysses_attention import ulysses_attention


@dataclass
class DiTConfig:
    in_channels: int = 4
    patch_size: int = 2
    num_frames: int = 16
    spatial_size: int = 16
    hidden_dim: int = 256
    depth: int = 4
    num_heads: int = 4
    mlp_ratio: float = 4.0
    action_dim: int = 4
    action_dropout: float = 0.1
    grad_checkpoint: bool = False

    @classmethod
    def from_mapping(cls, config: dict) -> "DiTConfig":
        valid_keys = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in config.items() if key in valid_keys})

    def __post_init__(self):
        self.in_channels = int(self.in_channels)
        self.patch_size = int(self.patch_size)
        self.num_frames = int(self.num_frames)
        self.spatial_size = int(self.spatial_size)
        self.hidden_dim = int(self.hidden_dim)
        self.depth = int(self.depth)
        self.num_heads = int(self.num_heads)
        self.mlp_ratio = float(self.mlp_ratio)
        self.action_dim = int(self.action_dim)
        self.action_dropout = float(self.action_dropout)
        self.grad_checkpoint = bool(self.grad_checkpoint)
        assert self.hidden_dim % self.num_heads == 0, "hidden_dim must be divisible by num_heads"
        assert self.spatial_size % self.patch_size == 0, "spatial_size must be divisible by patch_size"


class RMSNorm(nn.Module):
    """Forces float32 variance reduction to prevent fp16 NaN overflow on V100."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class TimestepEmbedder(nn.Module):
    """Supports frame-level Diffusion Forcing timesteps t: (B, T) as well as scalar t: (B,)."""
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(1)
        B, T = t.shape
        t_flat = t.reshape(B * T)

        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t_flat[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype)).reshape(B, T, -1)


def sample_action_drop_mask(actions: torch.Tensor, dropout_prob: float) -> torch.Tensor:
    mask_shape = (actions.shape[0], 1, 1)
    if dropout_prob <= 0.0:
        return torch.zeros(mask_shape, dtype=torch.bool, device=actions.device)
    return torch.rand(mask_shape, device=actions.device) < dropout_prob


class ActionEmbedder(nn.Module):
    def __init__(self, action_dim: int, hidden_dim: int, dropout_prob: float = 0.1):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.null_action = nn.Parameter(torch.zeros(1, 1, action_dim))
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, actions: torch.Tensor, *, drop_mask: torch.Tensor | None = None) -> torch.Tensor:
        if drop_mask is None and self.training:
            # An all-false mask keeps null_action in the DDP gradient graph.
            drop_mask = sample_action_drop_mask(actions, self.dropout_prob)
        if drop_mask is not None:
            actions = torch.where(drop_mask, self.null_action.expand_as(actions), actions)
        return self.net(actions)


def _xla_dense_attention(q, k, v, *, causal: bool, mask: torch.Tensor | None):
    # Use XLA-native dense operations and keep softmax in FP32.
    scores = (q @ k.transpose(-2, -1)).float() * (q.shape[-1] ** -0.5)
    if causal:
        query_positions = torch.arange(q.shape[-2], device=q.device)
        key_positions = torch.arange(k.shape[-2], device=q.device)
        mask = query_positions[:, None] >= key_positions[None, :]
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    return scores.softmax(dim=-1).to(v.dtype) @ v


def _dense_attention(q, k, v, *, causal: bool, mask: torch.Tensor | None = None):
    if q.device.type == "xla":
        return _xla_dense_attention(q, k, v, causal=causal, mask=mask)
    with sdpa_attention_context(q.device.type):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, is_causal: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.is_causal = is_causal
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        return self.q_norm(q), self.k_norm(k), v

    def forward(self, x: torch.Tensor, sequence_parallel: RuntimeContext | None = None) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        if sequence_parallel is None:
            out = _dense_attention(q, k, v, causal=self.is_causal)
        elif sequence_parallel.sequence_parallel == "ring":
            out = ring_attention(q, k, v, sequence_parallel.sequence_group)
        else:
            out = ulysses_attention(q, k, v, sequence_parallel.sequence_group)

        return self.proj(out.transpose(1, 2).flatten(2))

    def forward_with_kv(
        self,
        x: torch.Tensor,
        history_kv: tuple[torch.Tensor, torch.Tensor] | None,
        temporal_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        q, k, v = self._project_qkv(x)
        local_kv = (k, v)
        if history_kv is not None:
            k = torch.cat((history_kv[0], k), dim=-2)
            v = torch.cat((history_kv[1], v), dim=-2)
        out = _dense_attention(q, k, v, mask=temporal_mask, causal=temporal_mask is None)
        return self.proj(out.transpose(1, 2).flatten(2)), local_kv


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class CausalVideoDiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_s = RMSNorm(dim)
        self.attn_s = Attention(dim, num_heads, is_causal=False)

        self.norm_t = RMSNorm(dim)
        self.attn_t = Attention(dim, num_heads, is_causal=True)

        self.norm_m = RMSNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, dim),
        )

        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        sequence_parallel: RuntimeContext | None = None,
        *,
        capture_history: bool = False,
        history_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        temporal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, S, D = x.shape
        mods = self.adaLN(c).unsqueeze(2).chunk(9, dim=-1)
        shift_s, scale_s, gate_s, shift_t, scale_t, gate_t, shift_m, scale_m, gate_m = mods

        h = modulate(self.norm_s(x), shift_s, scale_s).reshape(B * T, S, D)
        x = x + gate_s * self.attn_s(h).reshape(B, T, S, D)

        h = modulate(self.norm_t(x), shift_t, scale_t).permute(0, 2, 1, 3).reshape(B * S, T, D)
        if capture_history or history_kv is not None:
            temporal_out, local_kv = self.attn_t.forward_with_kv(h, history_kv, temporal_mask)
        else:
            temporal_out = self.attn_t(h, sequence_parallel)
        x = x + gate_t * temporal_out.reshape(B, S, T, D).permute(0, 2, 1, 3)

        h = modulate(self.norm_m(x), shift_m, scale_m)
        x = x + gate_m * self.mlp(h)
        if capture_history:
            return x, local_kv
        return x


@dataclass(frozen=True)
class TemporalKVCache:
    """Temporal key/value tensors for one clean history prefix and action branch."""

    frames: int
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    action_drop_mask: torch.Tensor | None


class CausalVideoDiT(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        self.sequence_parallel: RuntimeContext | None = None
        p = cfg.patch_size
        num_patches = (cfg.spatial_size // p) ** 2

        # Per-frame 2D patch embedding avoids Apple MPS Conv3d + bfloat16 kernel gaps
        self.patch_embed = nn.Conv2d(
            cfg.in_channels, cfg.hidden_dim, kernel_size=p, stride=p
        )
        self.pos_spatial = nn.Parameter(torch.randn(1, 1, num_patches, cfg.hidden_dim) * 0.02)
        self.pos_temporal = nn.Parameter(torch.randn(1, cfg.num_frames, 1, cfg.hidden_dim) * 0.02)

        self.t_embedder = TimestepEmbedder(cfg.hidden_dim)
        self.a_embedder = ActionEmbedder(cfg.action_dim, cfg.hidden_dim, cfg.action_dropout)

        self.blocks = nn.ModuleList([
            CausalVideoDiTBlock(cfg.hidden_dim, cfg.num_heads, cfg.mlp_ratio)
            for _ in range(cfg.depth)
        ])

        self.final_norm = RMSNorm(cfg.hidden_dim)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_dim, 2 * cfg.hidden_dim))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.unpatch = nn.Linear(cfg.hidden_dim, p * p * cfg.in_channels)
        nn.init.zeros_(self.unpatch.weight)
        nn.init.zeros_(self.unpatch.bias)

    def set_sequence_parallel(self, rt: RuntimeContext) -> None:
        if rt.sequence_parallel == "ulysses" and self.cfg.num_heads % rt.sequence_parallel_size:
            raise ValueError("Ulysses requires model.num_heads to be divisible by train.sequence_parallel_size.")
        self.sequence_parallel = rt if rt.sequence_parallel_size > 1 else None

    def _embed_frames(
        self, x: torch.Tensor, t: torch.Tensor, actions: torch.Tensor, positions: torch.Tensor,
        action_drop_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, T, H, W = x.shape
        p = self.cfg.patch_size
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        tokens = self.patch_embed(x_2d).flatten(2).transpose(1, 2).reshape(B, T, (H // p) * (W // p), -1)
        tokens = tokens + self.pos_spatial + positions
        c = self.t_embedder(t) + self.a_embedder(actions, drop_mask=action_drop_mask)
        return tokens, c

    def _decode_frames(self, tokens: torch.Tensor, c: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        B, C, T, H, W = shape
        p = self.cfg.patch_size
        shift, scale = self.final_adaLN(c).unsqueeze(2).chunk(2, dim=-1)
        tokens = modulate(self.final_norm(tokens), shift, scale)
        out = self.unpatch(tokens).reshape(B, T, H // p, W // p, p, p, C)
        return out.permute(0, 6, 1, 2, 4, 3, 5).reshape(B, C, T, H, W)

    def _check_history_cache_mode(self) -> None:
        if self.training or self.sequence_parallel is not None:
            raise ValueError("History K/V caching requires a dense model in evaluation mode.")

    @torch.no_grad()
    def prefill_history(
        self,
        context: torch.Tensor,
        context_actions: torch.Tensor,
        *,
        action_drop_mask: torch.Tensor | None = None,
    ) -> TemporalKVCache:
        """Run the clean history prefix once and retain each layer's temporal keys and values."""
        self._check_history_cache_mode()
        B, _, frames, _, _ = context.shape
        if not 0 < frames < self.cfg.num_frames or context_actions.shape[:2] != (B, frames):
            raise ValueError("History prefill requires aligned context and actions with room for future frames.")
        timesteps = context.new_zeros((B, frames))
        tokens, c = self._embed_frames(context, timesteps, context_actions, self.pos_temporal[:, :frames], action_drop_mask)
        layers = []
        for block in self.blocks:
            tokens, kv = block(tokens, c, capture_history=True)
            # Store the projected tensors without retaining the fused Q/K/V buffer.
            layers.append((kv[0].contiguous(), kv[1].clone(memory_format=torch.contiguous_format)))
        mask = action_drop_mask.clone() if action_drop_mask is not None else None
        return TemporalKVCache(frames, tuple(layers), mask)

    @torch.no_grad()
    def forward_with_history_cache(
        self,
        noisy_future: torch.Tensor,
        future_timesteps: torch.Tensor,
        future_actions: torch.Tensor,
        cache: TemporalKVCache,
    ) -> torch.Tensor:
        """Predict future velocities using prefilled history at the same temporal positions."""
        self._check_history_cache_mode()
        B, _, frames, _, _ = noisy_future.shape
        end = cache.frames + frames
        if not frames or end > self.cfg.num_frames or future_actions.shape[:2] != (B, frames):
            raise ValueError("Cached prediction requires aligned future inputs that fit the model frame capacity.")
        if future_timesteps.ndim == 1:
            future_timesteps = future_timesteps.unsqueeze(1).expand(B, frames)
        tokens, c = self._embed_frames(
            noisy_future, future_timesteps, future_actions, self.pos_temporal[:, cache.frames:end], cache.action_drop_mask,
        )
        # Future query i can see the whole history and future keys up to i.
        temporal_indices = torch.arange(end, device=noisy_future.device)
        temporal_mask = temporal_indices <= temporal_indices[cache.frames:, None]
        for block, history_kv in zip(self.blocks, cache.layers, strict=True):
            tokens = block(tokens, c, history_kv=history_kv, temporal_mask=temporal_mask)
        return self._decode_frames(tokens, c, noisy_future.shape)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        actions: torch.Tensor,
        *,
        action_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, _, T, _, _ = x.shape

        if t.ndim == 1:
            t = t.unsqueeze(1).expand(B, T)

        total_frames = T
        positions = self.pos_temporal[:, :T]
        sequence_parallel = self.sequence_parallel
        if sequence_parallel is not None:
            size = sequence_parallel.sequence_parallel_size
            local_length = (T + size - 1) // size
            start = sequence_parallel.sequence_rank * local_length
            frames = slice(start, start + local_length)
            x, t, actions, positions = x[:, :, frames], t.expand(B, T)[:, frames], actions[:, frames], positions[:, frames]
            padding = local_length - x.shape[2]
            if padding:
                # Tail padding cannot affect real queries in causal attention.
                x = F.pad(x, (0, 0, 0, 0, 0, padding))
                t = F.pad(t, (0, padding))
                actions = F.pad(actions, (0, 0, 0, padding))
                positions = F.pad(positions, (0, 0, 0, 0, 0, padding))
        tokens, c = self._embed_frames(x, t, actions, positions, action_drop_mask)

        for block in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                tokens = checkpoint(block, tokens, c, sequence_parallel, use_reentrant=False)
            else:
                tokens = block(tokens, c, sequence_parallel)

        out = self._decode_frames(tokens, c, x.shape)
        if sequence_parallel is not None:
            out = gather_frames(out, sequence_parallel.sequence_group)[:, :, :total_frames]
        return out

import math
from dataclasses import dataclass, fields
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from src.quantization import QUANTIZATION_MODES, make_linear
from src.ring_attention import ring_attention
from src.runtime import RuntimeContext, sdpa_attention_context
from src.sequence_parallel import gather_frames
from src.ulysses_attention import ulysses_attention
from src.vsa import SpatialVSA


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
    spatial_attention: str = "dense"
    vsa_tile_size: int = 4
    vsa_top_k: int | None = None
    vsa_backend: str = "gather"
    quantization: str = "none"
    output_spatial_conv: bool = False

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
        if isinstance(self.action_dropout, bool) or not 0 <= float(self.action_dropout) <= 1:
            raise ValueError("model.action_dropout must be a probability between 0 and 1.")
        self.action_dropout = float(self.action_dropout)
        self.grad_checkpoint = bool(self.grad_checkpoint)
        if not isinstance(self.output_spatial_conv, bool):
            raise ValueError("model.output_spatial_conv must be a boolean.")
        assert self.hidden_dim % self.num_heads == 0, "hidden_dim must be divisible by num_heads"
        assert self.spatial_size % self.patch_size == 0, "spatial_size must be divisible by patch_size"
        if self.spatial_attention not in ("dense", "vsa"):
            raise ValueError("model.spatial_attention must be 'dense' or 'vsa'.")
        if self.quantization not in QUANTIZATION_MODES:
            raise ValueError("model.quantization must be 'none', 'w8a8', or 'w4a16'.")
        if self.spatial_attention == "vsa":
            patch_grid = self.spatial_size // self.patch_size
            tile = self.vsa_tile_size
            if type(tile) is not int or tile < 1 or patch_grid % tile or tile > patch_grid:
                raise ValueError("model.vsa_tile_size must divide the spatial patch grid side.")
            tiles = (patch_grid // tile) ** 2
            if self.vsa_top_k is not None and (type(self.vsa_top_k) is not int or not 1 <= self.vsa_top_k <= tiles):
                raise ValueError(f"model.vsa_top_k must be null or an integer from 1 to {tiles}.")
            if self.vsa_backend not in ("gather", "flex"):
                raise ValueError("model.vsa_backend must be 'gather' or 'flex'.")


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
    def __init__(
        self, dim: int, num_heads: int, is_causal: bool = False, *,
        vsa: SpatialVSA | None = None, quantization: str = "none",
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.is_causal = is_causal
        self.qkv = make_linear(dim, dim * 3, bias=False, mode=quantization)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = make_linear(dim, dim, bias=False, mode=quantization)
        self.vsa = vsa

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        return self.q_norm(q), self.k_norm(k), v

    def forward(self, x: torch.Tensor, sequence_parallel: RuntimeContext | None = None) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        if self.vsa is not None:
            out = self.vsa(x, q, k, v)
        elif sequence_parallel is None:
            out = _dense_attention(q, k, v, causal=self.is_causal)
        elif sequence_parallel.sequence_parallel == "ring":
            out = ring_attention(q, k, v, sequence_parallel.sequence_group)
        else:
            out = ulysses_attention(
                q, k, v, sequence_parallel.sequence_group, qkv_pack=sequence_parallel.ulysses_qkv_pack,
            )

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
    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: float = 4.0, *,
        spatial_vsa: SpatialVSA | None = None, quantization: str = "none",
    ):
        super().__init__()
        self.norm_s = RMSNorm(dim)
        self.attn_s = Attention(dim, num_heads, vsa=spatial_vsa, quantization=quantization)

        self.norm_t = RMSNorm(dim)
        self.attn_t = Attention(dim, num_heads, is_causal=True, quantization=quantization)

        self.norm_m = RMSNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            make_linear(dim, mlp_hidden, mode=quantization),
            nn.GELU(approximate="tanh"),
            make_linear(mlp_hidden, dim, mode=quantization),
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

        patch_grid = cfg.spatial_size // p
        self.blocks = nn.ModuleList()
        for _ in range(cfg.depth):
            vsa = None
            if cfg.spatial_attention == "vsa":
                top_k = cfg.vsa_top_k if cfg.vsa_top_k is not None else (patch_grid // cfg.vsa_tile_size) ** 2
                vsa = SpatialVSA(cfg.hidden_dim, cfg.num_heads, patch_grid, cfg.vsa_tile_size, top_k, cfg.vsa_backend)
            self.blocks.append(CausalVideoDiTBlock(
                cfg.hidden_dim, cfg.num_heads, cfg.mlp_ratio, spatial_vsa=vsa, quantization=cfg.quantization,
            ))

        self.final_norm = RMSNorm(cfg.hidden_dim)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_dim, 2 * cfg.hidden_dim))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.unpatch = nn.Linear(cfg.hidden_dim, p * p * cfg.in_channels)
        nn.init.zeros_(self.unpatch.weight)
        nn.init.zeros_(self.unpatch.bias)
        self.output_spatial_conv = None
        if cfg.output_spatial_conv:
            # A zero residual preserves the original velocity and its gradient at initialization.
            self.output_spatial_conv = nn.Conv2d(cfg.in_channels, cfg.in_channels, 3, padding=1, bias=False)
            nn.init.zeros_(self.output_spatial_conv.weight)

    def set_sequence_parallel(self, rt: RuntimeContext) -> None:
        if rt.sequence_parallel == "ulysses" and self.cfg.num_heads % rt.sequence_parallel_size:
            raise ValueError("Ulysses requires model.num_heads to be divisible by train.sequence_parallel_size.")
        self.sequence_parallel = rt if rt.sequence_parallel_size > 1 else None

    def load_warm_start(self, state, *, from_dense: bool) -> None:
        """Allow a dense checkpoint to initialize the new VSA gates at zero."""
        if from_dense and self.cfg.spatial_attention == "vsa":
            state = dict(state)
            for index, block in enumerate(self.blocks):
                name = f"blocks.{index}.attn_s.vsa.gate.weight"
                if name not in state:
                    state[name] = torch.zeros_like(block.attn_s.vsa.gate.weight)
        self.load_state_dict(state)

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
        out = out.permute(0, 6, 1, 2, 4, 3, 5).reshape(B, C, T, H, W)
        if self.output_spatial_conv is not None:
            # Mix neighboring patches only after restoring spatial order. Frames stay independent.
            frames = out.transpose(1, 2).reshape(B * T, C, H, W)
            residual = self.output_spatial_conv(frames)
            out = out + residual.reshape(B, T, C, H, W).transpose(1, 2)
        return out

    def _check_history_cache_mode(self) -> None:
        if self.training or self.sequence_parallel is not None:
            raise ValueError("History K/V caching requires a dense model in evaluation mode.")

    def _cached_window(
        self,
        x: torch.Tensor,
        actions: torch.Tensor,
        cache: TemporalKVCache | None,
        action_drop_mask: torch.Tensor | None,
    ) -> tuple[int, int, int]:
        if self.sequence_parallel is not None:
            raise ValueError("History K/V caching requires dense attention.")
        if self.training and action_drop_mask is None:
            raise ValueError("Training with a history cache requires an explicit action drop mask.")
        if x.ndim != 5 or x.shape[1] != self.cfg.in_channels or x.shape[-2:] != (
            self.cfg.spatial_size, self.cfg.spatial_size,
        ):
            raise ValueError("Cached inputs must match the model's latent channels and spatial size.")

        batch, _, frames, _, _ = x.shape
        start = cache.frames if cache is not None else 0
        end = start + frames
        if not batch or not frames or end > self.cfg.num_frames:
            raise ValueError("Cached inputs need at least one frame within the model frame capacity.")
        if actions.shape != (batch, frames, self.cfg.action_dim) or actions.device != x.device:
            raise ValueError("Cached inputs require aligned actions on the latent device.")
        if action_drop_mask is not None:
            # The same per-clip mask must broadcast over any history or future length.
            mask_shape = (1,) * (3 - action_drop_mask.ndim) + action_drop_mask.shape
            if action_drop_mask.dtype != torch.bool or action_drop_mask.device != x.device or mask_shape not in (
                (1, 1, 1), (batch, 1, 1),
            ):
                raise ValueError("The cached action drop mask must be boolean and broadcast to [B, 1, 1].")
        if cache is not None:
            cache_shape = (
                batch * self.pos_spatial.shape[2], self.cfg.num_heads, start,
                self.cfg.hidden_dim // self.cfg.num_heads,
            )
            if start < 1 or len(cache.layers) != len(self.blocks) or any(
                len(layer) != 2 or any(tensor.shape != cache_shape or tensor.device != x.device for tensor in layer)
                for layer in cache.layers
            ):
                raise ValueError("The history cache does not match the model or input batch.")
        return batch, start, end

    @staticmethod
    def _offset_temporal_mask(start: int, end: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(end, device=device)
        return positions <= positions[start:, None]

    @torch.no_grad()
    def prefill_history(
        self,
        context: torch.Tensor,
        context_actions: torch.Tensor,
        *,
        action_drop_mask: torch.Tensor | None = None,
    ) -> TemporalKVCache:
        """Run the clean history prefix once and retain each layer's temporal keys and values."""
        return self._extend_history(context, context_actions, None, action_drop_mask)

    @torch.no_grad()
    def append_history(
        self,
        clean_latents: torch.Tensor,
        actions: torch.Tensor,
        cache: TemporalKVCache,
    ) -> TemporalKVCache:
        """Append a clean chunk at the next absolute positions and retain the previous cache."""
        return self._extend_history(clean_latents, actions, cache, cache.action_drop_mask)

    def _extend_history(
        self,
        clean_latents: torch.Tensor,
        actions: torch.Tensor,
        cache: TemporalKVCache | None,
        action_drop_mask: torch.Tensor | None,
    ) -> TemporalKVCache:
        batch, start, end = self._cached_window(clean_latents, actions, cache, action_drop_mask)
        if cache is None and end == self.cfg.num_frames:
            raise ValueError("History prefill requires room for future frames.")
        timesteps = clean_latents.new_zeros((batch, end - start))
        tokens, c = self._embed_frames(
            clean_latents, timesteps, actions, self.pos_temporal[:, start:end], action_drop_mask,
        )
        temporal_mask = self._offset_temporal_mask(start, end, clean_latents.device) if cache is not None else None
        history_layers = cache.layers if cache is not None else (None,) * len(self.blocks)
        layers = []
        for block, history_kv in zip(self.blocks, history_layers, strict=True):
            tokens, (keys, values) = block(
                tokens, c, capture_history=True, history_kv=history_kv, temporal_mask=temporal_mask,
            )
            if history_kv is None:
                # Store the projected tensors without retaining the fused Q/K/V buffer.
                layers.append((keys.contiguous(), values.clone(memory_format=torch.contiguous_format)))
            else:
                layers.append((torch.cat((history_kv[0], keys), dim=-2), torch.cat((history_kv[1], values), dim=-2)))
        if cache is None and action_drop_mask is not None:
            action_drop_mask = action_drop_mask.clone()
        return TemporalKVCache(end, tuple(layers), action_drop_mask)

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
        return self._forward_cached(noisy_future, future_timesteps, future_actions, cache)

    def _forward_cached(
        self, x: torch.Tensor, t: torch.Tensor, actions: torch.Tensor, cache: TemporalKVCache,
    ) -> torch.Tensor:
        batch, start, end = self._cached_window(x, actions, cache, cache.action_drop_mask)
        frames = end - start
        if t.ndim == 1:
            t = t.unsqueeze(1)
        if t.ndim != 2 or t.shape[0] not in (1, batch) or t.shape[1] not in (1, frames) or t.device != x.device:
            raise ValueError("Cached prediction requires timesteps broadcastable to [B, T] on the latent device.")
        tokens, c = self._embed_frames(
            x, t.expand(batch, frames), actions, self.pos_temporal[:, start:end], cache.action_drop_mask,
        )
        # Future query i can see the whole history and future keys up to i.
        temporal_mask = self._offset_temporal_mask(start, end, x.device)
        for block, (keys, values) in zip(self.blocks, cache.layers, strict=True):
            history_kv = (keys.detach(), values.detach())
            if self.cfg.grad_checkpoint and self.training:
                tokens = checkpoint(
                    block, tokens, c, history_kv=history_kv, temporal_mask=temporal_mask, use_reentrant=False,
                )
            else:
                tokens = block(tokens, c, history_kv=history_kv, temporal_mask=temporal_mask)
        return self._decode_frames(tokens, c, x.shape)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        actions: torch.Tensor,
        *,
        action_drop_mask: torch.Tensor | None = None,
        history_cache: TemporalKVCache | None = None,
    ) -> torch.Tensor:
        if history_cache is not None:
            cached_mask = history_cache.action_drop_mask
            if action_drop_mask is not None and action_drop_mask is not cached_mask and (
                cached_mask is None or not torch.equal(action_drop_mask, cached_mask)
            ):
                raise ValueError("Cached prediction uses the history cache's action drop mask.")
            return self._forward_cached(x, t, actions, history_cache)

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

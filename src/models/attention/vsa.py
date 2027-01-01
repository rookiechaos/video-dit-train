import torch
import torch.nn as nn
import torch.nn.functional as F

from src.runtime import sdpa_attention_context


class SpatialVSA(nn.Module):
    """Frame-local attention with coarse tile routing and selected fine attention."""

    def __init__(
        self, dim: int, num_heads: int, grid_size: int, tile_size: int, top_k: int, backend: str,
    ) -> None:
        super().__init__()
        self.tile_size = tile_size
        self.tiles_per_axis = grid_size // tile_size
        self.num_tiles = self.tiles_per_axis**2
        self.block_tokens = tile_size**2
        self.top_k = top_k
        self.backend = backend
        self.gate = nn.Linear(dim, num_heads, bias=False)
        nn.init.zeros_(self.gate.weight)

    def _pack_tiles(self, tensor: torch.Tensor) -> torch.Tensor:
        frames, heads, _, channels = tensor.shape
        tiles, size = self.tiles_per_axis, self.tile_size
        grid = tensor.reshape(frames, heads, tiles, size, tiles, size, channels)
        return grid.transpose(3, 4).reshape(frames, heads, self.num_tiles, self.block_tokens, channels)

    def _unpack_tiles(self, tensor: torch.Tensor) -> torch.Tensor:
        frames, heads, _, _, channels = tensor.shape
        tiles, size = self.tiles_per_axis, self.tile_size
        grid = tensor.reshape(frames, heads, tiles, tiles, size, size, channels)
        return grid.transpose(3, 4).reshape(frames, heads, self.num_tiles * self.block_tokens, channels)

    def _gather_attention(self, q, k, v, indices):
        frames, heads = q.shape[:2]
        query = q.flatten(0, 1)
        indices = indices.flatten(0, 1)
        groups = torch.arange(query.shape[0], device=q.device).view(-1, 1, 1)
        keys = k.flatten(0, 1)[groups, indices].flatten(2, 3)
        values = v.flatten(0, 1)[groups, indices].flatten(2, 3)
        with sdpa_attention_context(q.device.type):
            output = F.scaled_dot_product_attention(query, keys, values)
        return output.unflatten(0, (frames, heads))

    def forward(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if q.device.type == "xla":
            raise ValueError("Spatial VSA requires CPU, MPS, or CUDA.")
        if self.backend == "flex" and self.top_k < self.num_tiles and q.device.type != "cuda":
            raise ValueError("Sparse FlexAttention requires CUDA.")

        query_tiles, key_tiles, value_tiles = (self._pack_tiles(tensor) for tensor in (q, k, v))
        with torch.amp.autocast(q.device.type, enabled=False):
            pooled_q, pooled_k, pooled_v = (
                tiles.float().mean(dim=-2) for tiles in (query_tiles, key_tiles, value_tiles)
            )
            scores = (pooled_q @ pooled_k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
            coarse = scores.softmax(dim=-1) @ pooled_v

        if self.top_k == self.num_tiles:
            with sdpa_attention_context(q.device.type):
                fine = F.scaled_dot_product_attention(q, k, v)
        else:
            indices = scores.detach().topk(self.top_k, dim=-1).indices
            if self.backend == "flex":
                from src.models.attention.vsa_cuda import flex_sparse_attention

                fine_tiles = flex_sparse_attention(
                    query_tiles.flatten(2, 3), key_tiles.flatten(2, 3), value_tiles.flatten(2, 3),
                    indices, self.block_tokens,
                ).unflatten(-2, (self.num_tiles, self.block_tokens))
            else:
                fine_tiles = self._gather_attention(query_tiles, key_tiles, value_tiles, indices)
            fine = self._unpack_tiles(fine_tiles)

        coarse = self._unpack_tiles(coarse.unsqueeze(-2).expand(-1, -1, -1, self.block_tokens, -1))
        gate = self.gate(x).transpose(1, 2).unsqueeze(-1)
        return fine + (gate.float() * coarse).to(fine.dtype)

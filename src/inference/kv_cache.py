"""Temporal cache storage and mask construction shared by training and sampling."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TemporalKVCache:
    """Temporal key/value tensors for one clean history prefix and action branch."""

    frames: int
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    action_drop_mask: torch.Tensor | None


def offset_temporal_mask(start: int, end: int, device: torch.device) -> torch.Tensor:
    """Future query i sees the whole history and future keys up to i."""
    positions = torch.arange(end, device=device)
    return positions <= positions[start:, None]


def extend_layer(
    history_kv: tuple[torch.Tensor, torch.Tensor] | None, keys: torch.Tensor, values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append along the time axis, leaving a previous prefix available for other branches."""
    if history_kv is None:
        # Avoid retaining a fused Q/K/V buffer when a layer is first cached.
        return keys.contiguous(), values.clone(memory_format=torch.contiguous_format)
    return torch.cat((history_kv[0], keys), dim=-2), torch.cat((history_kv[1], values), dim=-2)

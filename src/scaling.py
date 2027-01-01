from dataclasses import replace
from functools import cache
from math import isqrt

import torch

from src.models.dit import CausalVideoDiT, DiTConfig


def _parameter_counts(config: DiTConfig) -> tuple[int, int]:
    # One block gives the exact per-block cost without allocating any weights.
    with torch.device("meta"):
        model = CausalVideoDiT(replace(config, depth=1))
    total = sum(parameter.numel() for parameter in model.parameters())
    block = sum(parameter.numel() for parameter in model.blocks[0].parameters())
    return total - block, block


def count_model_parameters(config: DiTConfig) -> int:
    """Count the parameters of a DiT configuration without allocating weights."""
    fixed, block = _parameter_counts(config)
    return fixed + max(0, config.depth) * block


def scale_model_config(base: DiTConfig, target_params: int, *, head_multiple: int = 1) -> DiTConfig:
    """Return a configuration near the target size with the same input and head shapes."""
    if type(target_params) is not int or target_params < 1:
        raise ValueError("target_params must be a positive integer.")
    if min(base.hidden_dim, base.num_heads, base.depth) < 1:
        raise ValueError("The base model must have positive width, depth, and head count.")
    if type(head_multiple) is not int or head_multiple < 1 or base.num_heads % head_multiple:
        raise ValueError("head_multiple must be a positive divisor of the base head count.")

    base_count = count_model_parameters(base)
    if target_params == base_count:
        return replace(base)

    head_dim = base.hidden_dim // base.num_heads

    @cache
    def counts_at_width(heads: int) -> tuple[int, int]:
        return _parameter_counts(replace(base, hidden_dim=heads * head_dim, num_heads=heads))

    def depth_bounds(heads: int) -> tuple[int, int]:
        # Allow half to twice the proportional depth, rounded out to whole blocks.
        proportional_depth = base.depth * heads
        minimum_depth = max(1, proportional_depth // (2 * base.num_heads))
        maximum_depth = (2 * proportional_depth + base.num_heads - 1) // base.num_heads
        return minimum_depth, maximum_depth

    fixed, block = counts_at_width(head_multiple)
    minimum = fixed + depth_bounds(head_multiple)[0] * block
    if target_params < minimum:
        raise ValueError(f"The smallest model in this scaling family has {minimum:,} parameters.")

    # Find the first width whose minimum depth meets the target. Wider models
    # cannot get any closer. The time embedder alone has a width-squared matrix.
    low, high = 1, isqrt(target_params) // (head_multiple * head_dim) + 1
    while low < high:
        units = (low + high) // 2
        heads = units * head_multiple
        fixed, block = counts_at_width(heads)
        if fixed + depth_bounds(heads)[0] * block < target_params:
            low = units + 1
        else:
            high = units

    candidates = []
    for heads in range(head_multiple, (low + 1) * head_multiple, head_multiple):
        fixed, block = counts_at_width(heads)
        minimum_depth, maximum_depth = depth_bounds(heads)
        lower_depth = (target_params - fixed) // block
        depth = min(max(minimum_depth, lower_depth), maximum_depth)
        for candidate_depth in range(depth, min(depth + 1, maximum_depth) + 1):
            total = fixed + candidate_depth * block
            imbalance = abs(candidate_depth * base.num_heads - heads * base.depth)
            candidates.append((abs(total - target_params), total, imbalance, candidate_depth, heads))

    _, _, _, depth, heads = min(candidates)
    return replace(base, hidden_dim=heads * head_dim, num_heads=heads, depth=depth)

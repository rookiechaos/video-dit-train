from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from src.models.dit import DiTConfig
from src.quantization import QuantizedLinear
from src.models.attention.vsa import SpatialVSA


@dataclass(frozen=True)
class CompressionState:
    quantization: str
    vsa_top_k: int | None


def apply_compression(model: torch.nn.Module | None, state: CompressionState) -> None:
    """Select the active computation using the model's existing parameters."""
    if model is None:
        return
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            module.mode = state.quantization
        elif isinstance(module, SpatialVSA):
            module.top_k = state.vsa_top_k if state.vsa_top_k is not None else module.num_tiles


@dataclass(frozen=True)
class CompressionSchedule:
    target: CompressionState
    qat_start_step: int
    vsa_stages: tuple[tuple[int, int], ...]

    def at(self, step: int) -> CompressionState:
        """Return the training computation for the given optimizer attempt."""
        quantization = self.target.quantization if step >= self.qat_start_step else "none"
        top_k = self.target.vsa_top_k
        for stage_step, stage_top_k in self.vsa_stages:
            if stage_step > step:
                break
            top_k = stage_top_k
        return CompressionState(quantization, top_k)

    @contextmanager
    def benchmark(self, step: int, *models: torch.nn.Module | None):
        """Evaluate the target compression and restore the current training stage."""
        training = self.at(step)
        if training == self.target:
            yield
            return
        for model in models:
            apply_compression(model, self.target)
        try:
            yield
        finally:
            for model in models:
                apply_compression(model, training)


def build_compression_schedule(train_config: Mapping, model_config: DiTConfig) -> CompressionSchedule:
    qat_start_step = train_config.get("qat_start_step", 1)
    if type(qat_start_step) is not int or qat_start_step < 1:
        raise ValueError("train.qat_start_step must be a positive integer.")
    if "qat_start_step" in train_config and model_config.quantization == "none":
        raise ValueError("train.qat_start_step requires model.quantization to be w8a8 or w4a16.")

    tile_count = None
    top_k = None
    if model_config.spatial_attention == "vsa":
        tile_count = (model_config.spatial_size // model_config.patch_size // model_config.vsa_tile_size) ** 2
        top_k = model_config.vsa_top_k if model_config.vsa_top_k is not None else tile_count
    stages = []
    if "vsa_top_k_schedule" in train_config:
        if tile_count is None:
            raise ValueError("train.vsa_top_k_schedule requires model.spatial_attention: vsa.")
        entries = train_config["vsa_top_k_schedule"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("train.vsa_top_k_schedule must be a nonempty list of step and top_k mappings.")
        for entry in entries:
            if not isinstance(entry, Mapping) or entry.keys() != {"step", "top_k"}:
                raise ValueError("Each train.vsa_top_k_schedule entry must contain step and top_k.")
            step, budget = entry["step"], entry["top_k"]
            if type(step) is not int or (step <= stages[-1][0] if stages else step != 1):
                raise ValueError("VSA schedule steps must start at 1 and strictly increase.")
            budget = tile_count if budget is None else budget
            if type(budget) is not int or not 1 <= budget <= tile_count:
                raise ValueError(f"VSA schedule top_k must be null or an integer from 1 to {tile_count}.")
            stages.append((step, budget))
        if stages[-1][1] != top_k:
            raise ValueError("The last VSA schedule stage must match model.vsa_top_k.")

    return CompressionSchedule(CompressionState(model_config.quantization, top_k), qat_start_step, tuple(stages))

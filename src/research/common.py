from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.distillation import supports_cfg_teacher, validate_distillation_resume
from src.model import CausalVideoDiT, DiTConfig


def load_model(
    checkpoint: Path, weights: str = "ema", device: str = "cpu", *, require_cfg: bool = False,
) -> CausalVideoDiT:
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    validate_distillation_resume(state, None)
    cfg = state["config"]
    model_cfg = DiTConfig.from_mapping(cfg["model"])
    if require_cfg and not supports_cfg_teacher(state, model_cfg, weights):
        raise ValueError("This experiment requires separate conditional and null-action branches. Use a baseline with action dropout.")
    model = CausalVideoDiT(model_cfg)
    model.load_state_dict(state[weights])
    return model.eval().to(device)


def load_tensors(path: Path, device: str = "cpu") -> dict:
    result = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(result, dict):
        raise ValueError("Expected a dictionary of tensors and settings.")
    return result


def save_tensors(path: Path, result: dict, *, inputs: tuple[Path, ...] = ()) -> None:
    if path.resolve() in {input_path.resolve() for input_path in inputs}:
        raise ValueError("Choose an output different from the inputs.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as temporary:
        staged = Path(temporary) / path.name
        torch.save(result, staged)
        staged.replace(path)

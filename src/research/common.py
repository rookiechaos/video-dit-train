from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.distillation import validate_checkpoint_guidance, validate_distillation_resume, validate_weight_tensors
from src.guidance import DEFAULT_CFG_GUIDANCE_SCALE, validate_guidance_branches
from src.model import CausalVideoDiT, DiTConfig


def load_model(
    checkpoint: Path, weights: str = "ema", device: str = "cpu", *, require_cfg: bool = False,
) -> CausalVideoDiT:
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    validate_distillation_resume(state, None)
    cfg = state["config"]
    model_cfg = DiTConfig.from_mapping(cfg["model"])
    scale = DEFAULT_CFG_GUIDANCE_SCALE if require_cfg else 1.0
    # Only the deterministic demo accepts an untrained model. It cannot teach a student.
    if state.get("research_fixture") == "causal-v1" and state.get("step") == 0:
        validate_guidance_branches(model_cfg.action_dropout, scale, "Causal fixture")
    else:
        validate_checkpoint_guidance(
            state, model_cfg, scale, "Research inference", weights_key=weights, require_standard=require_cfg,
        )
    validate_weight_tensors(state.get(weights), context=f"Research {weights}")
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

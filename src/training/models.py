"""Construct the student and EMA from the same weights before distributed wrapping."""

from pathlib import Path

import torch

from src.checkpoint import read_checkpoint
from src.core.hashing import file_sha256
from src.core.runtime import RuntimeContext, model_initialization_rng, wrap_model
from src.data import cache_file_version
from src.models.dit import CausalVideoDiT, CausalVideoDiTBlock, DiTConfig
from src.objectives.distillation import VelocityDistillation, validate_weight_tensors
from src.training.ema import EMAModel, ema_history


def training_parent(path: str, rt: RuntimeContext, evidence: dict) -> dict:
    """Compare the entire parent, including optimizer state and inherited sampling policy."""
    if rt.world_size == 1:
        state = read_checkpoint(path)
    else:
        source = Path(path)
        version = cache_file_version(source.stat())
        state = read_checkpoint(source)
        evidence["parent_sha256"] = file_sha256(source)
        if cache_file_version(source.stat()) != version:
            raise ValueError(f"Parent checkpoint changed while loading {source}.")
    for key in ("model", "ema"):
        if key == "model" or state.get(key):
            # A roll-back can legitimately restore a still-cold output head.
            validate_weight_tensors(state.get(key), context=f"Parent {key}", require_projection=False)
    return state


def initialize_models(
    m_cfg: DiTConfig, t_cfg: dict, rt: RuntimeContext, *, seed: int,
    init_state: dict | None, resuming: bool, distillation: VelocityDistillation | None,
) -> tuple[CausalVideoDiT, torch.nn.Module, EMAModel]:
    """Apply warm-start weights once. A resume restores all training state after wrapping."""
    student_sampling_steps = distillation.student_sampling_steps if distillation else None
    with model_initialization_rng(rt, seed):
        raw_model = CausalVideoDiT(m_cfg)
    if init_state is not None:
        from_dense = init_state["config"].get("model", {}).get("spatial_attention", "dense") == "dense"
        raw_model.load_warm_start(init_state["model"], from_dense=from_dense)
    if student_sampling_steps is not None and distillation.init_from_teacher and not resuming:
        try:
            raw_model.load_warm_start(
                distillation.teacher.state_dict(), from_dense=distillation.teacher.cfg.spatial_attention == "dense",
            )
        except RuntimeError as exc:
            raise ValueError("Euler warm-start needs matching teacher and student weights. Set init_from_teacher to false to train a different architecture.") from exc
    if rt.is_main:
        params_m = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(
            f"[Init] device={rt.device} | dtype={rt.dtype} | strategy={rt.dist_strategy} "
            f"(world={rt.world_size}) | params={params_m:.2f}M"
        )
        if rt.sequence_parallel_size > 1:
            print(f"[Sequence parallel] {rt.sequence_parallel} | group={rt.sequence_parallel_size} | data replicas={rt.data_world_size}")
        if rt.sequence_parallel == "ulysses":
            print(f"[Ulysses] QKV packing={rt.ulysses_qkv_pack}")
        if m_cfg.spatial_attention == "vsa":
            print(f"[VSA] backend={m_cfg.vsa_backend} | tile={m_cfg.vsa_tile_size} | top_k={m_cfg.vsa_top_k or 'all'}")
        if m_cfg.quantization != "none":
            print(f"[QAT] fake quantization={m_cfg.quantization}")
        if distillation is not None:
            scale = distillation.guidance_scale if distillation.mode in ("cfg", "euler") else None
            guidance = f" | scale={scale:g}" if scale is not None else ""
            step_schedule = ""
            if student_sampling_steps is not None:
                step_schedule = f" | Euler steps={distillation.teacher_sampling_steps}->{student_sampling_steps}"
            print(
                f"[Distillation] teacher={distillation.checkpoint} | "
                f"weights={distillation.weights_key} | mode={distillation.mode}{guidance}{step_schedule} "
                f"| weight={distillation.weight:g}"
            )

    ema_update_every = t_cfg.get("ema_update_every", 10 if rt.dist_strategy == "fsdp" else 1)
    ema = EMAModel(
        unwrapped_model=raw_model,
        rt=rt,
        decay=float(t_cfg.get("ema_decay", 0.9999)),
        warmup_steps=int(t_cfg.get("warmup_steps", 100)),
        update_every=ema_update_every,
        half_life_clips=t_cfg.get("ema_half_life_clips"),
    )
    if init_state is not None and ema.ema_model is not None:
        ema.ema_model.load_warm_start(init_state.get("ema") or init_state["model"], from_dense=from_dense)
        if init_state.get("ema"):
            updates, origin = ema_history(init_state)
            ema.initialization = origin if updates == 0 and origin in ("random", "teacher") else "ema"
        else:
            ema.initialization = "model"
    elif student_sampling_steps is not None and distillation.init_from_teacher and not resuming:
        ema.initialization = "teacher"

    raw_model.set_sequence_parallel(rt)
    if ema.ema_model is not None and rt.dist_strategy != "fsdp":
        ema.ema_model.set_sequence_parallel(rt)
    model = wrap_model(raw_model, rt, block_cls=CausalVideoDiTBlock)
    return raw_model, model, ema

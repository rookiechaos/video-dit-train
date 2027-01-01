"""Strict validation for new training recipes, independent of checkpoint readers."""

import math
import re
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

import yaml


class _RecipeLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Check explicit keys before PyYAML flattens any inherited YAML defaults.
        seen = set()
        for key, _ in node.value:
            if key.tag not in ("tag:yaml.org,2002:str", "tag:yaml.org,2002:merge"):
                raise ValueError(f"Expected a string key on line {key.start_mark.line + 1}.")
            if key.value in seen:
                raise ValueError(f"Duplicate key {key.value!r} on line {key.start_mark.line + 1}.")
            seen.add(key.value)
        return super().construct_mapping(node, deep)


# PyYAML's default loader treats plain learning rates such as 3e-4 as strings.
_SCIENTIFIC = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+$")
_RecipeLoader.add_implicit_resolver("tag:yaml.org,2002:float", _SCIENTIFIC, list("-+0123456789."))


def load_recipe_yaml(stream) -> dict:
    cfg = yaml.load(stream, Loader=_RecipeLoader)
    if not isinstance(cfg, dict):
        raise ValueError("Expected a YAML mapping for the recipe.")
    return cfg


@dataclass(frozen=True)
class FlowSettings:
    """One set of defaults for training noise, validation and standalone replay."""

    ctx_aug_prob: float
    max_ctx_noise: float
    shared_clip_time: bool
    val_batches: int | None

    @classmethod
    def from_train(cls, train: dict) -> "FlowSettings":
        return cls(
            ctx_aug_prob=float(train.get("df_ctx_aug_prob", 0.5)),
            max_ctx_noise=float(train.get("df_max_ctx_noise", 0.15)),
            shared_clip_time=train.get("shared_clip_time", False),
            val_batches=train.get("val_batches", 8),
        )

    def validation_options(self, *, unconditional: bool) -> dict:
        return {
            "ctx_aug_prob": self.ctx_aug_prob, "max_ctx_noise": self.max_ctx_noise,
            "shared_clip_time": self.shared_clip_time, "unconditional": unconditional,
            "max_batches": self.val_batches,
        }


def comparable_training_options(train: dict) -> dict:
    """Compare older checkpoints and re-serialized presets using the actual LR."""
    lr = train.get("lr")
    if isinstance(lr, str) and _SCIENTIFIC.fullmatch(lr):
        return {**train, "lr": float(lr)}
    return dict(train)


def _number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


_CHECKS = {
    "a positive integer": lambda v: type(v) is int and v > 0,
    "a nonnegative integer": lambda v: type(v) is int and v >= 0,
    "an integer": lambda v: type(v) is int,
    "a finite nonnegative number": lambda v: _number(v) and v >= 0,
    "a finite positive number": lambda v: _number(v) and v > 0,
    "a number between 0 and 1": lambda v: _number(v) and 0 <= v <= 1,
    "a boolean": lambda v: type(v) is bool,
    "a string": lambda v: isinstance(v, str),
    "a list": lambda v: isinstance(v, list),
    "a YAML mapping": lambda v: isinstance(v, dict),
}


def _section(name, values, groups, *, choices=None, nullable=(), required=()):
    """Validate provided fields without filling in defaults that depend on the runtime."""
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a YAML mapping.")
    choices = choices or {}
    fields = {key: kind for kind, keys in groups.items() for key in keys.split()}
    for key in required:
        if key not in values:
            raise ValueError(f"Missing required {name}.{key}.")
    for key, value in values.items():
        path = f"{name}.{key}"
        if value is None and key in nullable:
            continue
        if key in choices:
            if value not in choices[key]:
                raise ValueError(f"{path} must be one of {choices[key]}.")
        elif key not in fields:
            match = get_close_matches(str(key), sorted(fields.keys() | choices.keys()), n=1)
            hint = f" Did you mean {name}.{match[0]}?" if match else ""
            raise ValueError(f"Unknown setting {path}.{hint}")
        elif not _CHECKS[fields[key]](value):
            raise ValueError(f"{path} must be {fields[key]}.")


def validate_training_options(train: dict) -> None:
    """Check the shared train section before the local pipeline or DiT trainer starts."""
    if isinstance(train, dict):
        train.update(comparable_training_options(train))
    _section("train", train, {
        "a positive integer": (
            "batch_size grad_accum max_steps log_every val_every save_every val_batch_size val_batches "
            "ema_update_every sequence_parallel_size qat_start_step generated_history_frames "
            "self_rollout_frames self_rollout_blocks rollout_context_frames"
        ),
        "a nonnegative integer": "warmup_steps seed",
        "a finite nonnegative number": "lr weight_decay temporal_delta_weight counterfactual_weight",
        "a finite positive number": "ema_half_life_clips",
        "a number between 0 and 1": (
            "df_ctx_aug_prob df_max_ctx_noise df_sampler_match_prob ema_decay "
            "counterfactual_pair_prob generated_history_prob self_rollout_prob"
        ),
        "a boolean": "prefer_fp16 shared_clip_time",
        "a list": "generated_history_prob_schedule temporal_delta_lags vsa_top_k_schedule",
        "a string": "output_dir",
        "a YAML mapping": "workbench",
    }, choices={
        "device": ("auto", "xla"), "dist_strategy": ("none", "ddp", "fsdp", "xla"),
        "sequence_parallel": ("none", "ring", "ulysses"), "ulysses_qkv_pack": ("torch", "triton"),
        "resume_mode": ("restart_stream", "exact"), "xla_gradient_check": ("host", "device"),
        "euler_step_sampling": ("uniform", "stratified"),
    }, nullable=("ema_half_life_clips", "val_batches"))
    if train.get("seed", 0) >= 2**32:
        raise ValueError("train.seed must be an unsigned 32-bit integer.")
    if train.get("ema_decay") == 1:
        raise ValueError("train.ema_decay must be less than 1.")
    if train.get("self_rollout_prob", 0) not in (0, 1):
        raise ValueError("train.self_rollout_prob must be 0 or 1 for student rollout training.")
    if train.get("self_rollout_blocks", 2) not in (2, 3):
        raise ValueError("train.self_rollout_blocks must be 2 or 3.")
    if "output_dir" in train and not train["output_dir"].strip():
        raise ValueError("train.output_dir cannot be blank.")
    if "workbench" in train:
        _section("train.workbench", train["workbench"], {
            "a boolean": "enabled",
            "a string": "alexnet_weights",
            "a list": "indices noise_levels windows_s",
            "a nonnegative integer": "seed",
            "a finite positive number": "fps tau_s",
        }, choices={"backend": ("latent", "rgb", "lpips_alex")})


def validate_training_template(cfg: dict) -> None:
    """Validate supplied fields before a launcher fills in omitted training settings."""
    from src.models.dit import DiTConfig

    _section("recipe", cfg, {"a YAML mapping": "model data train distillation benchmark pusht"},
             required=("model", "train"), nullable=("distillation", "benchmark"))
    validate_training_options(cfg["train"])
    _section("model", cfg["model"], {
        "a positive integer": (
            "in_channels patch_size num_frames spatial_size hidden_dim depth num_heads action_dim vsa_tile_size vsa_top_k"
        ),
        "a finite positive number": "mlp_ratio",
        "a number between 0 and 1": "action_dropout",
        "a boolean": "grad_checkpoint output_spatial_conv",
        "a string": "spatial_attention quantization",
    }, choices={"vsa_backend": ("gather", "flex")}, nullable=("vsa_top_k",))
    try:
        model = DiTConfig(**cfg["model"])
    except AssertionError as exc:
        raise ValueError(f"Invalid model dimensions. {exc}") from exc
    if model.hidden_dim * model.mlp_ratio < 1:
        raise ValueError("model.mlp_ratio must produce a nonempty hidden layer.")
    _section("data", cfg.get("data", {}), {
        "a string": "data_dir latent_sha256",
        "a positive integer": "synthetic_samples epoch_clip_multiple",
        "a nonnegative integer": "num_workers",
        "an integer": "loader_seed",
        "a number between 0 and 1": "motion_sample_fraction",
        "a YAML mapping": "video_vae",
    }, choices={"sampler": ("uniform_clip", "episode_balanced")}, nullable=("data_dir",))
    _section("benchmark", cfg.get("benchmark") or {}, {
        "a boolean": "enabled counterfactual two_block_rollout three_block_rollout",
        "a positive integer": "every num_samples context_frames prediction_frames sampling_steps batch_size",
        "a nonnegative integer": "rollout_horizon seed",
        "a finite nonnegative number": "guidance_scale",
        "a string": "selection_metric",
    }, choices={"selection_weights": ("ema", "model"), "guidance_mode": ("conditional", "cfg", "distilled")})
    _section("distillation", cfg.get("distillation") or {}, {
        "a string": "teacher_checkpoint",
        "a positive integer": "teacher_sampling_steps fake_updates_per_student_step",
        "a finite nonnegative number": "weight guidance_scale fake_score_lr",
        "a number between 0 and 1": "on_policy_euler_prob t_min t_max",
        "a boolean": "init_from_teacher",
    }, choices={"mode": ("velocity", "cfg", "euler", "dmd"), "teacher_weights": ("ema", "model")},
        nullable=("teacher_checkpoint", "guidance_scale"))
    _section("pusht", cfg.get("pusht", {}), {
        "a string": "repo_id dataset_revision vae_id vae_revision",
        "a positive integer": "image_size stride max_episodes encode_batch_size",
        "a number between 0 and 1": "val_ratio test_ratio",
    })


def validate_training_recipe(cfg: dict, *, output_override: bool = False) -> None:
    """Validate a complete recipe without changing how archived checkpoints are read."""
    validate_training_template(cfg)
    if "data" not in cfg:
        raise ValueError("Missing required recipe.data.")
    for key in ("batch_size", "max_steps", "lr", "output_dir"):
        if key not in cfg["train"] and not (output_override and key == "output_dir"):
            raise ValueError(f"Missing required train.{key}.")


def read_training_recipe(path: Path, *, output_override: bool = False) -> dict:
    """Read and validate a complete training file before any launcher creates output."""
    cfg = load_recipe_yaml(Path(path).read_bytes())
    validate_training_recipe(cfg, output_override=output_override)
    return cfg

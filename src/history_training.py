from dataclasses import dataclass

import torch

from src.distillation import validate_weight_tensors
from src.ema import EMAModel
from src.inference.guidance import DEFAULT_CFG_GUIDANCE_SCALE, validate_guidance_branches, validate_guidance_scale
from src.inference.kv_cache import TemporalKVCache
from src.models.dit import CausalVideoDiT, sample_action_drop_mask
from src.noise import SamplerAlignedNoise
from src.runtime import RuntimeContext
from src.inference.sampling import forecast_cached_block, forecast_latents
from src.teacher_evidence import ActionBranchCounts, require_observed_branches


def _read_probability(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a number between 0 and 1.")
    return float(value)


def _generated_history_schedule(train_config: dict) -> tuple[tuple[int, float], ...]:
    probability = _read_probability(train_config.get("generated_history_prob", 0.0), "train.generated_history_prob")
    if "generated_history_prob_schedule" not in train_config:
        return ((1, probability),)

    field = "train.generated_history_prob_schedule"
    if probability:
        raise ValueError(f"{field} requires train.generated_history_prob to be omitted or zero.")
    entries = train_config["generated_history_prob_schedule"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{field} must be a nonempty list of step and probability mappings.")
    schedule = []
    previous_step = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.keys() != {"step", "probability"}:
            raise ValueError(f"{field}[{index}] must contain step and probability.")
        step = entry["step"]
        if type(step) is not int or step <= previous_step or (index == 0 and step != 1):
            raise ValueError(f"{field} must start at step 1 and use strictly increasing integer steps.")
        probability = _read_probability(entry["probability"], f"{field}[{index}].probability")
        schedule.append((step, probability))
        previous_step = step
    return tuple(schedule)


def generated_history_enabled(train_config: dict) -> bool:
    return any(probability > 0 for _, probability in _generated_history_schedule(train_config))


@dataclass(frozen=True)
class GeneratedContext:
    """The generated tail and batch rows where it replaces clean conditioning."""

    indices: torch.Tensor
    latents: torch.Tensor
    start_frame: int

    def replace(self, noisy_clip: torch.Tensor) -> torch.Tensor:
        conditioned = noisy_clip.clone()
        end_frame = self.start_frame + self.latents.shape[2]
        conditioned[self.indices, :, self.start_frame:end_frame] = self.latents
        return conditioned


@dataclass(frozen=True)
class GeneratedHistory:
    ema_model: torch.nn.Module
    generator: torch.Generator
    probability_schedule: tuple[tuple[int, float], ...]
    aligned_probability: float
    context_frames: int
    generated_frames: int
    sampling_steps: int
    dtype: torch.dtype
    guidance_scale: float | None

    @property
    def probability(self) -> float:
        return self.probability_schedule[0][1]

    def probability_at(self, step: int) -> float:
        start_step, start_probability = self.probability_schedule[0]
        if step <= start_step:
            return start_probability
        for end_step, end_probability in self.probability_schedule[1:]:
            if step < end_step:
                progress = (step - start_step) / (end_step - start_step)
                return (1 - progress) * start_probability + progress * end_probability
            start_step, start_probability = end_step, end_probability
        return start_probability

    def verify_ema(
        self, ema: EMAModel, branches: ActionBranchCounts, sampling_steps: int | None, baked_guidance: float | None,
    ) -> bool:
        """Check the first active roll-in. Recheck inherited legacy weights after the first EMA update."""
        scale = 1.0 if self.guidance_scale is None else self.guidance_scale
        if ema.initialization in ("random", "teacher") and not ema.updates:
            raise ValueError("EMA history requires an updated EMA. Delay generated history or load a trained EMA.")
        if (dropout := ema.inherited_dropout()) is not None:
            validate_guidance_branches(dropout, scale, "Inherited EMA history")
            if branches.legacy_branches:
                return False
        require_observed_branches(
            branches.snapshot(sampling_steps, baked_guidance), "ema", conditional=scale != 0, null=scale != 1,
        )
        validate_weight_tensors(self.ema_model.state_dict(), context="EMA history")
        return True

    @torch.no_grad()
    def generate(
        self, x0: torch.Tensor, actions: torch.Tensor, frame_mask: torch.Tensor, *, step: int = 1,
    ) -> GeneratedContext | None:
        """Roll in the EMA history tail for a subset of sampler-aligned clips."""
        probability = self.probability_at(step)
        if probability == 0:
            return None

        # Use an independent RNG so roll-in leaves the training noise and dropout streams unchanged.
        draws = torch.rand(x0.shape[0], device="cpu", generator=self.generator).to(x0.device)
        selected = ~frame_mask[:, 0] & (draws < probability / self.aligned_probability)
        indices = selected.nonzero(as_tuple=True)[0]
        if indices.numel() == 0:
            return None

        prefix_frames = self.context_frames - self.generated_frames
        context = x0[indices, :, :prefix_frames]
        history_actions = actions[indices, :self.context_frames]
        noise_shape = (indices.numel(), x0.shape[1], self.generated_frames, *x0.shape[3:])
        noise = torch.randn(noise_shape, device="cpu", dtype=x0.dtype, generator=self.generator).to(x0.device)
        latents = forecast_latents(
            self.ema_model, context, history_actions, noise, self.sampling_steps, self.dtype,
            guidance_scale=self.guidance_scale,
        )
        return GeneratedContext(indices, latents, prefix_frames)


@dataclass(frozen=True)
class StudentRollout:
    sampler: SamplerAlignedNoise
    generator: torch.Generator
    dtype: torch.dtype
    blocks: int = 2

    @property
    def observed_frames(self) -> int:
        return self.sampler.context_frames - (self.blocks - 1) * self.sampler.prediction_frames

    @torch.no_grad()
    def history_cache(self, model: CausalVideoDiT, x0: torch.Tensor, actions: torch.Tensor) -> TemporalKVCache:
        """Denoise the preceding blocks with the current student and append their clean K/V."""
        observed = self.observed_frames
        block_frames = self.sampler.prediction_frames
        action_mask = sample_action_drop_mask(actions, model.cfg.action_dropout)
        # Match the EMA arm's random stream, including its per-clip selection draws.
        torch.rand(x0.shape[0], generator=self.generator, device="cpu")
        was_training = model.training
        model.eval()
        try:
            with torch.amp.autocast(x0.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
                cache = model.prefill_history(x0[:, :, :observed], actions[:, :observed], action_drop_mask=action_mask)
                for start in range(observed, self.sampler.context_frames, block_frames):
                    end = start + block_frames
                    block_actions = actions[:, start:end]
                    noise = torch.randn(
                        x0[:, :, start:end].shape, generator=self.generator, device="cpu", dtype=x0.dtype,
                    ).to(x0.device)
                    block = forecast_cached_block(model, cache, block_actions, noise, self.sampler.sampling_steps, self.dtype)
                    cache = model.append_history(block, block_actions, cache)
                return cache
        finally:
            model.train(was_training)


def build_student_rollout(
    train_config: dict, sampler: SamplerAlignedNoise | None, rt: RuntimeContext, seed: int,
) -> StudentRollout | None:
    probability = train_config.get("self_rollout_prob", 0.0)
    if isinstance(probability, bool) or probability not in (0.0, 1.0):
        raise ValueError("train.self_rollout_prob must be 0 or 1 for student rollout training.")
    blocks = train_config.get("self_rollout_blocks", 2)
    if type(blocks) is not int or blocks not in (2, 3):
        raise ValueError("train.self_rollout_blocks must be 2 or 3.")
    if probability == 0:
        if blocks == 3:
            raise ValueError("Three-block self-rollout requires train.self_rollout_prob: 1.0.")
        return None
    if rt.dist_strategy == "fsdp" or rt.sequence_parallel_size > 1 or rt.device_type == "xla":
        raise ValueError("Student self-rollout requires dense single-device or DDP training on CPU, CUDA or MPS.")
    if generated_history_enabled(train_config):
        raise ValueError("Choose either student self-rollout or EMA-generated history.")
    if sampler is None or sampler.probability != 1.0:
        raise ValueError("Student self-rollout requires train.df_sampler_match_prob: 1.0.")
    frames = train_config.get("self_rollout_frames", sampler.prediction_frames)
    if (type(frames) is not int or frames != sampler.prediction_frames
            or (blocks - 1) * frames >= sampler.context_frames):
        raise ValueError("Student roll-in blocks must have the forecast block length and leave a clean observed prefix.")
    generator = torch.Generator(device="cpu").manual_seed((seed + rt.data_rank + 1234567) % (1 << 64))
    return StudentRollout(sampler, generator, rt.dtype, blocks)


def build_generated_history(
    train_config: dict,
    sampler_noise: SamplerAlignedNoise | None,
    benchmark_options: dict | None,
    ema_model: torch.nn.Module | None,
    rt: RuntimeContext,
    seed: int,
    *,
    single_pass: bool,
) -> GeneratedHistory | None:
    schedule = _generated_history_schedule(train_config)
    probability = max(probability for _, probability in schedule)
    if probability == 0:
        return None
    if rt.dist_strategy == "fsdp" or ema_model is None:
        raise ValueError("Generated history requires an on-device EMA model. Use single-device training or DDP.")
    if sampler_noise is None or probability > sampler_noise.probability:
        raise ValueError("Generated history probabilities must not exceed the sampler-aligned clip probability.")

    context_frames = sampler_noise.context_frames
    if context_frames < 2:
        raise ValueError("Generated history requires benchmark.context_frames to be at least 2.")
    max_frames = min(sampler_noise.prediction_frames, context_frames - 1)
    generated_frames = train_config.get("generated_history_frames", min(max_frames, context_frames // 2))
    if type(generated_frames) is not int or not 1 <= generated_frames <= max_frames:
        raise ValueError(f"train.generated_history_frames must be an integer between 1 and {max_frames}.")

    guidance_scale = None
    if not single_pass:
        options = benchmark_options or {}
        mode = options.get("guidance_mode", "conditional")
        if mode == "cfg":
            guidance_scale = validate_guidance_scale(
                options.get("guidance_scale", DEFAULT_CFG_GUIDANCE_SCALE), "benchmark.guidance_scale"
            )
        elif mode != "conditional" or options.get("guidance_scale", 1.0) != 1.0:
            raise ValueError("Generated history requires valid conditional or CFG benchmark guidance settings.")
        validate_guidance_branches(
            ema_model.cfg.action_dropout, guidance_scale if guidance_scale is not None else 1.0, "EMA history generation",
        )

    # Sequence peers share the data rank and therefore make identical roll-in draws.
    generator = torch.Generator(device="cpu").manual_seed((seed + rt.data_rank + 1234567) % (1 << 64))
    return GeneratedHistory(
        ema_model, generator, schedule, sampler_noise.probability, context_frames,
        generated_frames, sampler_noise.sampling_steps, rt.dtype, guidance_scale,
    )

from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from src.model import DiTConfig
from src.runtime import RuntimeContext


def _cpu_generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed % (1 << 64))


def _forecast_latents(
    model: torch.nn.Module,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    sampling_steps: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    context_frames = context.shape[2]
    latent = torch.cat((context, noise), dim=2)
    timesteps = latent.new_zeros((latent.shape[0], latent.shape[2]))
    future = latent[:, :, context_frames:]
    step_size = 1.0 / sampling_steps

    # The flow target points from clean latents to noise, so generation steps backward.
    with torch.amp.autocast(device_type=latent.device.type, dtype=dtype, enabled=dtype != torch.float32):
        for step in range(sampling_steps):
            timesteps[:, context_frames:] = 1.0 - step * step_size
            velocity = model(latent, timesteps, actions)
            future.sub_(velocity[:, :, context_frames:].float(), alpha=step_size)
    return future


def _rollout_latents(
    model: torch.nn.Module,
    latents: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    first_block: torch.Tensor,
    context_frames: int,
    sampling_steps: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_size = first_block.shape[2]
    true_history = [first_block]
    generated_history = [first_block]
    generated_context = torch.cat((latents[:, :, :context_frames], first_block), dim=2)[:, :, -context_frames:]

    for start in range(block_size, noise.shape[2], block_size):
        context_end = start + context_frames
        block_noise = noise[:, :, start : start + block_size]
        window_actions = actions[:, start : context_end + block_noise.shape[2]]
        true_block = _forecast_latents(
            model, latents[:, :, start:context_end], window_actions, block_noise, sampling_steps, dtype
        )
        generated_block = _forecast_latents(
            model, generated_context, window_actions, block_noise, sampling_steps, dtype
        )
        true_history.append(true_block)
        generated_history.append(generated_block)
        generated_context = torch.cat((generated_context, generated_block), dim=2)[:, :, -context_frames:]

    return torch.cat(true_history, dim=2), torch.cat(generated_history, dim=2)


def _case_noise(seed: int, shape: torch.Size, block_size: int) -> torch.Tensor:
    channels, frames, height, width = shape
    generator = _cpu_generator(seed)
    options = dict(generator=generator, device="cpu", dtype=torch.float32)
    # Keep the short forecast's noise invariant when adding longer rollout horizons.
    first_block = torch.randn((channels, block_size, height, width), **options)
    if frames == block_size:
        return first_block
    later_frames = [torch.randn((channels, 1, height, width), **options) for _ in range(frames - block_size)]
    return torch.cat([first_block, *later_frames], dim=1)


def _frame_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction - target).square().mean(dim=(1, 3, 4))


def _json_number(value: float) -> float | None:
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class BenchmarkResult:
    metrics: dict[str, float | int]
    cases: list[dict]


@dataclass(frozen=True)
class QualityBenchmark:
    dataset: Dataset
    clip_indices: tuple[int, ...]
    case_ids: tuple[str, ...]
    noise_seeds: tuple[int, ...]
    every: int
    context_frames: int
    prediction_frames: int
    sampling_steps: int
    batch_size: int
    seed: int
    rollout_horizon: int

    @property
    def protocol(self) -> dict:
        return {
            "version": 1,
            "case_ids": list(self.case_ids),
            "noise_seeds": list(self.noise_seeds),
            "context_frames": self.context_frames,
            "prediction_frames": self.prediction_frames,
            "sampling_steps": self.sampling_steps,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "rollout_horizon": self.rollout_horizon,
        }

    def evaluate(self, model: torch.nn.Module, rt: RuntimeContext) -> dict[str, float | int]:
        return self.evaluate_cases(model, rt).metrics

    @torch.no_grad()
    def evaluate_cases(self, model: torch.nn.Module, rt: RuntimeContext) -> BenchmarkResult:
        was_training = model.training
        model.eval()
        try:
            return self._evaluate(model, rt)
        finally:
            model.train(was_training)

    def _evaluate(self, model: torch.nn.Module, rt: RuntimeContext) -> BenchmarkResult:
        num_clips = len(self.clip_indices)
        local_count = len(range(rt.rank, num_clips, rt.world_size))
        total_with_padding = ((num_clips + rt.world_size - 1) // rt.world_size) * rt.world_size
        # Equal case counts keep wrapped models' forward collectives in sync across ranks.
        positions = range(rt.rank, total_with_padding, rt.world_size)
        context_end = self.context_frames
        block_end = context_end + self.prediction_frames
        clip_end = context_end + max(self.prediction_frames, self.rollout_horizon)
        width = 1 + 2 * self.prediction_frames + 2 * self.rollout_horizon
        case_stats = torch.zeros((num_clips, width), device=rt.device, dtype=torch.float32)

        for start in range(0, len(positions), self.batch_size):
            indices = [position % num_clips for position in positions[start : start + self.batch_size]]
            clips = [self.dataset[self.clip_indices[index]] for index in indices]
            for index, clip in zip(indices, clips):
                if clip["latent"].shape[1] < clip_end or clip["action"].shape[0] < clip_end:
                    raise ValueError(f"Benchmark case {self.case_ids[index]!r} needs at least {clip_end} frames.")
            latents = torch.stack([clip["latent"][:, :clip_end] for clip in clips]).to(rt.device, torch.float32)
            actions = torch.stack([clip["action"][:clip_end] for clip in clips]).to(rt.device, torch.float32)
            control_future_actions = torch.stack([
                self.dataset[self.clip_indices[(index + 1) % num_clips]]["action"][context_end:block_end]
                for index in indices
            ]).to(rt.device, torch.float32)
            control_actions = torch.cat((actions[:, :context_end], control_future_actions), dim=1)

            context = latents[:, :, :context_end]
            target = latents[:, :, context_end:]
            noise = torch.stack([
                _case_noise(self.noise_seeds[index], target.shape[1:], self.prediction_frames)
                for index in indices
            ]).to(rt.device)

            initial_noise = noise[:, :, :self.prediction_frames]
            block_actions = actions[:, :block_end]
            prediction = _forecast_latents(model, context, block_actions, initial_noise, self.sampling_steps, rt.dtype)
            control = _forecast_latents(model, context, control_actions, initial_noise, self.sampling_steps, rt.dtype)
            rollout_errors = []
            if self.rollout_horizon:
                true_history, generated_history = _rollout_latents(
                    model, latents, actions, noise, prediction, self.context_frames, self.sampling_steps, rt.dtype
                )
                rollout_errors = [_frame_mse(generated_history, target), _frame_mse(true_history, target)]

            valid = min(len(indices), max(0, local_count - start))
            if valid == 0:
                continue
            initial_target = target[:, :, :self.prediction_frames]
            changed = (block_actions[:, context_end:] != control_future_actions).flatten(1).any(1, keepdim=True)
            rows = torch.cat((changed, _frame_mse(prediction, initial_target), _frame_mse(control, initial_target),
                              *rollout_errors), dim=1)
            first_row = rt.rank + start * rt.world_size
            case_stats[first_row : first_row + valid * rt.world_size : rt.world_size] = rows[:valid]

        if rt.is_dist:
            dist.all_reduce(case_stats, op=dist.ReduceOp.SUM)
        return self._summarize(case_stats.tolist())

    def _summarize(self, rows: list[list[float]]) -> BenchmarkResult:
        num_clips = len(rows)
        prediction_end = 1 + self.prediction_frames
        control_end = prediction_end + self.prediction_frames
        generated_end = control_end + self.rollout_horizon
        averages = [sum(column) / num_clips for column in zip(*rows)]
        frame_errors = averages[1:prediction_end]
        latent_mse = sum(frame_errors) / self.prediction_frames
        control_mse = sum(averages[prediction_end:control_end]) / self.prediction_frames
        metrics = {
            "benchmark_samples": num_clips,
            "benchmark_latent_mse": latent_mse,
            "benchmark_mismatched_action_mse": control_mse,
            "benchmark_action_gap": control_mse - latent_mse,
            "benchmark_changed_action_pairs": sum(int(row[0]) for row in rows),
            **{f"benchmark_latent_mse_h{h}": value for h, value in enumerate(frame_errors, start=1)},
        }
        rollout_fields = (("generated", control_end, generated_end), ("real", generated_end, None))
        if self.rollout_horizon:
            for history, start, end in rollout_fields:
                errors = averages[start:end]
                metrics[f"benchmark_rollout_{history}_mse"] = sum(errors) / self.rollout_horizon
                for frame, error in enumerate(errors, start=1):
                    metrics[f"benchmark_rollout_{history}_mse_h{frame}"] = error

        cases = []
        for index, row in enumerate(rows):
            prediction_errors = row[1:prediction_end]
            control_errors = row[prediction_end:control_end]
            prediction_mse = sum(prediction_errors) / self.prediction_frames
            control_mse = sum(control_errors) / self.prediction_frames
            case = {
                "case_id": self.case_ids[index],
                "control_case_id": self.case_ids[(index + 1) % num_clips],
                "noise_seed": self.noise_seeds[index],
                "changed_action": bool(row[0]),
                "latent_mse": _json_number(prediction_mse),
                "mismatched_action_mse": _json_number(control_mse),
                "action_gap": _json_number(control_mse - prediction_mse),
                "latent_mse_by_frame": list(map(_json_number, prediction_errors)),
                "mismatched_action_mse_by_frame": list(map(_json_number, control_errors)),
            }
            if self.rollout_horizon:
                for history, start, end in rollout_fields:
                    errors = row[start:end]
                    case[f"rollout_{history}_mse"] = _json_number(sum(errors) / self.rollout_horizon)
                    case[f"rollout_{history}_mse_by_frame"] = list(map(_json_number, errors))
            cases.append(case)
        return BenchmarkResult(metrics, cases)


def _read_int(options: dict, name: str, default: int, minimum: int = 1) -> int:
    value = options.get(name, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"benchmark.{name} must be an integer of at least {minimum}.")
    return value


def _resolve_cases(dataset: Dataset, case_ids: list[str]) -> tuple[int, ...]:
    index_by_id = {}
    for index in range(len(dataset)):
        case_id = _dataset_case_id(dataset, index)
        if case_id in index_by_id:
            raise ValueError(f"Duplicate benchmark case ID {case_id!r} in the dataset.")
        index_by_id[case_id] = index
    try:
        return tuple(index_by_id[case_id] for case_id in case_ids)
    except KeyError as exc:
        raise ValueError(f"Benchmark case {exc.args[0]!r} is missing from the dataset.") from exc


def _dataset_case_id(dataset: Dataset, index: int) -> str:
    return dataset.case_id(index) if hasattr(dataset, "case_id") else str(index)


def build_quality_benchmark(
    config: dict | None,
    dataset: Dataset,
    model_cfg: DiTConfig,
    batch_size: int,
    *,
    protocol: dict | None = None,
) -> QualityBenchmark | None:
    """Build a fixed validation subset and sampling protocol once for a run."""
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("benchmark must be a YAML mapping.")
    enabled = config.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("benchmark.enabled must be a boolean.")
    if not enabled and protocol is None:
        return None

    options = config if protocol is None else protocol
    if protocol is not None:
        required = {"version", "case_ids", "noise_seeds", "context_frames", "prediction_frames", "sampling_steps",
                    "batch_size", "seed", "rollout_horizon"}
        if not isinstance(protocol, dict) or type(protocol.get("version")) is not int or protocol["version"] != 1:
            raise ValueError("Unsupported benchmark protocol version.")
        if missing := required - protocol.keys():
            raise ValueError(f"Benchmark protocol is missing fields {', '.join(sorted(missing))}.")

    context_frames = _read_int(options, "context_frames", 4)
    prediction_frames = _read_int(options, "prediction_frames", 8)
    if context_frames + prediction_frames > model_cfg.num_frames:
        raise ValueError("benchmark.context_frames + benchmark.prediction_frames must fit model.num_frames.")
    rollout_horizon = _read_int(options, "rollout_horizon", 0, minimum=0)
    if rollout_horizon and rollout_horizon < prediction_frames:
        raise ValueError("benchmark.rollout_horizon must be zero or at least benchmark.prediction_frames.")
    seed = _read_int(options, "seed", 2026, minimum=0)

    if protocol is not None:
        case_ids = protocol["case_ids"]
        noise_seeds = protocol["noise_seeds"]
        if (not isinstance(case_ids, list) or len(case_ids) < 2 or
                any(not isinstance(value, str) or not value for value in case_ids) or
                len(set(case_ids)) != len(case_ids)):
            raise ValueError("Benchmark protocol must contain at least two unique case IDs.")
        if (not isinstance(noise_seeds, list) or len(noise_seeds) != len(case_ids) or
                any(type(value) is not int or not 0 <= value < 1 << 64 for value in noise_seeds)):
            raise ValueError("Benchmark protocol must contain one valid noise seed per case ID.")
        clip_indices = _resolve_cases(dataset, case_ids)
    else:
        num_samples = min(_read_int(config, "num_samples", 16, minimum=2), len(dataset))
        if num_samples < 2:
            raise ValueError("The quality benchmark requires at least two evaluation cases.")
        clip_indices = torch.randperm(len(dataset), generator=_cpu_generator(seed), device="cpu")[:num_samples].tolist()
        case_ids = [_dataset_case_id(dataset, index) for index in clip_indices]
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("The quality benchmark requires unique case IDs.")
        noise_seeds = [(seed + index) % (1 << 64) for index in clip_indices]

    return QualityBenchmark(
        dataset=dataset,
        clip_indices=tuple(clip_indices),
        case_ids=tuple(case_ids),
        noise_seeds=tuple(noise_seeds),
        every=_read_int(config, "every", 100),
        context_frames=context_frames,
        prediction_frames=prediction_frames,
        sampling_steps=_read_int(options, "sampling_steps", 8),
        batch_size=_read_int(options, "batch_size", min(batch_size, 2)),
        seed=seed,
        rollout_horizon=rollout_horizon,
    )

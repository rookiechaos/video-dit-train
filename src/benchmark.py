from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
import math
from time import perf_counter

import torch
from torch.utils.data import Dataset

from src.counterfactual import COUNTERFACTUAL_METRICS, counterfactual_action_metrics
from src.data import CachedEpisodeDataset, CachedVideoActionDataset, benchmark_data_identity, cache_file_version
from src.distributed_inputs import rank_inputs
from src.inference.guidance import DEFAULT_CFG_GUIDANCE_SCALE, validate_guidance_scale
from src.models.dit import DiTConfig
from src.runtime import RuntimeContext, all_reduce_sum, dispatch_xla_step, sync_device
from src.inference.sampling import Forecast, forecast_latents, rollout_growing_prefix, rollout_latents


BENCHMARK_DATA_IDENTITY_VERSION = 3
BENCHMARK_PROTOCOL_VERSION = 4
BENCHMARK_WEIGHTS = ("model", "ema")


def _cpu_generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed % (1 << 64))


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


@dataclass
class _ForecastTimer:
    runtime: RuntimeContext
    elapsed_seconds: float = 0.0
    batches: int = 0
    cases: int = 0
    rollout_batches: int = 0
    phase_seconds: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def phase(self, name: str):
        sync_device(self.runtime)
        start = perf_counter()
        yield
        sync_device(self.runtime)
        self.phase_seconds[name] = self.phase_seconds.get(name, 0.0) + (perf_counter() - start)
        if name == "rollout":
            self.rollout_batches += 1

    def measure(
        self, forecast: Forecast, context: torch.Tensor, actions: torch.Tensor, noise: torch.Tensor,
    ) -> torch.Tensor:
        sync_device(self.runtime)
        start = perf_counter()
        prediction = forecast(context, actions, noise)
        sync_device(self.runtime)
        self.elapsed_seconds += perf_counter() - start
        self.batches += 1
        self.cases += context.shape[0]
        return prediction

    def report(self, sampling_steps: int, forwards_per_step: int, kv_cache: bool) -> dict[str, float | int | str]:
        elapsed_ms = self.elapsed_seconds * 1000
        timing = {
            "scope": "rank_0_forecast_batches",
            "forecast_batches": self.batches,
            "forecast_case_evaluations": self.cases,
            "total_forecast_ms": elapsed_ms,
            "mean_forecast_batch_ms": elapsed_ms / self.batches,
            "mean_prefill_batch_ms": self.phase_seconds.get("prefill", 0.0) * 1000 / self.batches,
            "mean_denoise_batch_ms": self.phase_seconds["denoise"] * 1000 / self.batches,
            "model_forwards_per_euler_step": forwards_per_step,
            "model_forwards": self.batches * sampling_steps * forwards_per_step,
            "history_prefills": self.batches * forwards_per_step if kv_cache else 0,
        }
        if self.rollout_batches:
            timing["generated_rollout_batches"] = self.rollout_batches
            timing["mean_generated_rollout_batch_ms"] = self.phase_seconds["rollout"] * 1000 / self.rollout_batches
        return timing


@dataclass(frozen=True)
class BenchmarkResult:
    metrics: dict[str, float | int]
    cases: list[dict]
    timing: dict[str, float | int | str] | None = None


def _case_versions(dataset: Dataset, indices) -> tuple:
    """Track the files fingerprinted for a live benchmark without retaining all frames in memory."""
    if not isinstance(dataset, (CachedEpisodeDataset, CachedVideoActionDataset)) or not dataset.files:
        return ()
    return tuple(cache_file_version(dataset.files[index].stat()) for index in indices)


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
    guidance_mode: str = "conditional"
    guidance_scale: float = 1.0
    protocol_version: int = 2
    data_identity: dict | None = None
    counterfactual: bool = False
    two_block_rollout: bool = False
    three_block_rollout: bool = False
    case_versions: tuple = field(default=(), repr=False)

    @property
    def two_block_horizon(self) -> int:
        return 2 * self.prediction_frames if self.two_block_rollout else 0

    @property
    def three_block_horizon(self) -> int:
        return 3 * self.prediction_frames if self.three_block_rollout else 0

    @property
    def protocol(self) -> dict:
        record = {
            "version": self.protocol_version,
            "case_ids": list(self.case_ids),
            "noise_seeds": list(self.noise_seeds),
            "context_frames": self.context_frames,
            "prediction_frames": self.prediction_frames,
            "sampling_steps": self.sampling_steps,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "rollout_horizon": self.rollout_horizon,
        }
        if self.protocol_version >= 2:
            record.update(guidance_mode=self.guidance_mode, guidance_scale=self.guidance_scale)
        if self.protocol_version >= BENCHMARK_DATA_IDENTITY_VERSION:
            record["data_identity"] = self.data_identity
        if self.counterfactual:
            record["counterfactual"] = True
        if self.two_block_rollout:
            record["two_block_rollout"] = True
        if self.three_block_rollout:
            record["three_block_rollout"] = True
        return record

    def evaluate(self, model: torch.nn.Module, rt: RuntimeContext) -> dict[str, float | int]:
        return self.evaluate_cases(model, rt).metrics

    def _check_cases(self, rt: RuntimeContext) -> None:
        if self.case_versions:
            # File versions differ between local copies. Share validation failures only.
            with rank_inputs(rt, "benchmark cache"):
                if self.case_versions != _case_versions(self.dataset, self.clip_indices):
                    raise ValueError("Benchmark cache changed after protocol creation. Restore the original data and restart.")

    @torch.no_grad()
    def evaluate_cases(
        self, model: torch.nn.Module, rt: RuntimeContext, *, measure_time: bool = False, kv_cache: bool = False,
    ) -> BenchmarkResult:
        if kv_cache and (rt.sequence_parallel_size > 1 or rt.dist_strategy == "fsdp"):
            raise ValueError("History K/V caching requires dense attention without FSDP.")
        scale = self.guidance_scale if self.guidance_mode == "cfg" else None
        sampler_model = model.module if kv_cache and isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        timer = _ForecastTimer(rt) if measure_time and rt.is_main else None
        forecast = partial(
            forecast_latents, sampler_model, sampling_steps=self.sampling_steps, dtype=rt.dtype,
            guidance_scale=scale, kv_cache=kv_cache, measure_phase=timer.phase if timer is not None else nullcontext,
        )
        if rt.device_type == "xla":
            run_window = forecast

            def forecast(context, actions, noise):
                prediction = run_window(context, actions, noise)
                # Bound the lazy graph to one Euler window during long rollouts.
                dispatch_xla_step(rt)
                return prediction

        if timer is not None:
            forecast = partial(timer.measure, forecast)
        self._check_cases(rt)
        was_training = model.training
        model.eval()
        try:
            result = self._evaluate(forecast, rt, timer=timer)
        finally:
            model.train(was_training)
        self._check_cases(rt)
        if timer is None:
            return result
        forwards_per_step = 1 if scale in (None, 0.0, 1.0) else 2
        return BenchmarkResult(result.metrics, result.cases, timer.report(self.sampling_steps, forwards_per_step, kv_cache))

    def _evaluate(self, forecast: Forecast, rt: RuntimeContext, *, timer: _ForecastTimer | None = None) -> BenchmarkResult:
        num_clips = len(self.clip_indices)
        data_rank, data_size = rt.data_rank, rt.data_world_size
        local_count = len(range(data_rank, num_clips, data_size))
        total_with_padding = ((num_clips + data_size - 1) // data_size) * data_size
        # Equal case counts keep all forward collectives aligned. Sequence peers evaluate the same cases.
        positions = range(data_rank, total_with_padding, data_size)
        context_end = self.context_frames
        block_end = context_end + self.prediction_frames
        growing_horizons = tuple(horizon for horizon in (self.two_block_horizon, self.three_block_horizon) if horizon)
        growing_horizon = max(growing_horizons, default=0)
        clip_end = context_end + max(self.prediction_frames, self.rollout_horizon, growing_horizon)
        width = 1 + 2 * (self.prediction_frames + self.rollout_horizon + sum(growing_horizons))
        if self.counterfactual:
            width += len(COUNTERFACTUAL_METRICS)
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
            sliding_noise = noise[:, :, :self.rollout_horizon]
            rollout_timing = timer.phase("rollout") if timer is not None and self.rollout_horizon else nullcontext()
            with rollout_timing:
                prediction = forecast(context, block_actions, initial_noise)
                if self.rollout_horizon:
                    generated_history = rollout_latents(
                        forecast, latents, actions, sliding_noise, prediction, context_end, generated=True,
                    )
            control = forecast(context, control_actions, initial_noise)
            rollout_errors = []
            if self.rollout_horizon:
                true_history = rollout_latents(
                    forecast, latents, actions, sliding_noise, prediction, context_end, generated=False,
                )
                sliding_target = target[:, :, :self.rollout_horizon]
                rollout_errors.extend((_frame_mse(generated_history, sliding_target), _frame_mse(true_history, sliding_target)))
            if growing_horizon:
                growing_noise = noise[:, :, :growing_horizon]
                growing_target = target[:, :, :growing_horizon]
                growing_errors = []
                for generated in (True, False):
                    prefix = rollout_growing_prefix(
                        forecast, latents, actions, growing_noise, prediction, context_end, generated=generated,
                    )
                    growing_errors.append(_frame_mse(prefix, growing_target))
                rollout_errors.extend(errors[:, :horizon] for horizon in growing_horizons for errors in growing_errors)
            counterfactual_scores = []
            if self.counterfactual:
                history_actions = torch.stack([clip["action"][:context_end] for clip in clips])
                counterfactual_scores.append(counterfactual_action_metrics(
                    forecast, context, history_actions, initial_noise,
                    [self.clip_indices[index] for index in indices],
                ))

            valid = min(len(indices), max(0, local_count - start))
            if valid > 0 and rt.sequence_rank == 0:
                initial_target = target[:, :, :self.prediction_frames]
                changed = (block_actions[:, context_end:] != control_future_actions).flatten(1).any(1, keepdim=True)
                rows = torch.cat((changed, _frame_mse(prediction, initial_target), _frame_mse(control, initial_target),
                                  *rollout_errors, *counterfactual_scores), dim=1)
                first_row = data_rank + start * data_size
                case_stats[first_row : first_row + valid * data_size : data_size] = rows[:valid]
            dispatch_xla_step(rt)

        return self._summarize(all_reduce_sum(case_stats, rt).tolist())

    def _summarize(self, rows: list[list[float]]) -> BenchmarkResult:
        num_clips = len(rows)
        prediction_end = 1 + self.prediction_frames
        control_end = prediction_end + self.prediction_frames
        rollout_fields = []
        rollout_end = control_end
        for name, horizon in (
            ("rollout", self.rollout_horizon), ("two_block", self.two_block_horizon), ("three_block", self.three_block_horizon),
        ):
            if horizon:
                for history in ("generated", "real"):
                    rollout_fields.append((f"{name}_{history}_mse", rollout_end, rollout_end + horizon))
                    rollout_end += horizon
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
        for name, start, end in rollout_fields:
            errors = averages[start:end]
            metrics[f"benchmark_{name}"] = sum(errors) / (end - start)
            for frame, error in enumerate(errors, start=1):
                metrics[f"benchmark_{name}_h{frame}"] = error
        if self.counterfactual:
            metrics.update({
                f"benchmark_counterfactual_{name}": value
                for name, value in zip(COUNTERFACTUAL_METRICS, averages[rollout_end:])
            })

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
            for name, start, end in rollout_fields:
                errors = row[start:end]
                case[name] = _json_number(sum(errors) / (end - start))
                case[f"{name}_by_frame"] = list(map(_json_number, errors))
            if self.counterfactual:
                case.update({
                    f"counterfactual_{name}": _json_number(value)
                    for name, value in zip(COUNTERFACTUAL_METRICS, row[rollout_end:])
                })
            cases.append(case)
        return BenchmarkResult(metrics, cases)


def _read_int(options: dict, name: str, default: int, minimum: int = 1) -> int:
    value = options.get(name, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"benchmark.{name} must be an integer of at least {minimum}.")
    return value


def _block_rollout_horizon(options: dict, name: str, frames: int) -> int:
    enabled = options.get(name, False)
    if not isinstance(enabled, bool):
        raise ValueError(f"benchmark.{name} must be a boolean.")
    return frames if enabled else 0


def _rollout_horizons(options: dict, prediction_frames: int) -> tuple[int, int, int]:
    rollout_horizon = _read_int(options, "rollout_horizon", 0, minimum=0)
    if rollout_horizon and rollout_horizon < prediction_frames:
        raise ValueError("benchmark.rollout_horizon must be zero or at least benchmark.prediction_frames.")
    return (
        rollout_horizon,
        _block_rollout_horizon(options, "two_block_rollout", 2 * prediction_frames),
        _block_rollout_horizon(options, "three_block_rollout", 3 * prediction_frames),
    )


def benchmark_required_horizon(options: dict) -> int:
    """Return the episode forecast length, or zero to use the original clip dataset."""
    return max(_rollout_horizons(options, _read_int(options, "prediction_frames", 8)))


def benchmark_primary_metric(protocol: dict) -> str:
    if protocol.get("three_block_rollout", False):
        return "benchmark_three_block_generated_mse"
    if protocol.get("two_block_rollout", False):
        return "benchmark_two_block_generated_mse"
    if protocol["rollout_horizon"]:
        return "benchmark_rollout_generated_mse"
    return "benchmark_latent_mse"


def benchmark_selection_weights(config: dict, *, default_weights: str = "model") -> str:
    weights = config.get("selection_weights", default_weights)
    if weights not in BENCHMARK_WEIGHTS:
        raise ValueError("benchmark.selection_weights must be 'model' or 'ema'.")
    return weights


def resolve_benchmark_selection(config: dict, protocol: dict, *, default_weights: str = "model") -> dict[str, str]:
    """Resolve a weight source and a lower-is-better target error available in this protocol."""
    weights = benchmark_selection_weights(config, default_weights=default_weights)
    metric = config.get("selection_metric", "auto")
    if metric == "auto":
        return {"weights": weights, "metric": benchmark_primary_metric(protocol)}
    if not isinstance(metric, str):
        raise ValueError("benchmark.selection_metric must be 'auto' or a benchmark MSE key.")

    prediction_frames = _read_int(protocol, "prediction_frames", 8)
    horizons = {"benchmark_latent_mse": prediction_frames}
    rollout_horizons = _rollout_horizons(protocol, prediction_frames)
    for name, horizon in zip(("rollout", "two_block", "three_block"), rollout_horizons, strict=True):
        if horizon:
            for history in ("generated", "real"):
                horizons[f"benchmark_{name}_{history}_mse"] = horizon

    if metric in horizons or (protocol.get("counterfactual", False) and metric == "benchmark_counterfactual_latent_mse"):
        return {"weights": weights, "metric": metric}
    base, _, frame = metric.rpartition("_h")
    limit = horizons.get(base, 0)
    if limit and frame.isascii() and frame.isdecimal() and len(frame) <= len(str(limit)):
        index = int(frame)
        if 0 < index <= limit and frame == str(index):
            return {"weights": weights, "metric": metric}
    raise ValueError(f"benchmark.selection_metric {metric!r} is not a target MSE available in the benchmark protocol.")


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
    upgrade_protocol: bool = False,
) -> QualityBenchmark | None:
    """Build the fixed benchmark and optionally normalize a legacy protocol."""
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
    version = BENCHMARK_DATA_IDENTITY_VERSION
    if protocol is not None:
        required = {"version", "case_ids", "noise_seeds", "context_frames", "prediction_frames", "sampling_steps",
                    "batch_size", "seed", "rollout_horizon"}
        if (not isinstance(protocol, dict) or type(protocol.get("version")) is not int or
                not 1 <= protocol["version"] <= BENCHMARK_PROTOCOL_VERSION):
            raise ValueError("Unsupported benchmark protocol version.")
        version = protocol["version"]
        if version >= 2:
            required.update(("guidance_mode", "guidance_scale"))
        if version >= BENCHMARK_DATA_IDENTITY_VERSION:
            required.add("data_identity")
        if missing := required - protocol.keys():
            raise ValueError(f"Benchmark protocol is missing fields {', '.join(sorted(missing))}.")

    guidance_options = options if version >= 2 else {}
    guidance_mode = guidance_options.get("guidance_mode", "conditional")
    if guidance_mode not in ("conditional", "cfg", "distilled"):
        raise ValueError("benchmark.guidance_mode must be 'conditional', 'cfg', or 'distilled'.")
    guidance_scale = validate_guidance_scale(
        guidance_options.get("guidance_scale", DEFAULT_CFG_GUIDANCE_SCALE if guidance_mode == "cfg" else 1.0),
        "benchmark.guidance_scale",
    )
    if guidance_mode == "conditional" and guidance_scale != 1.0:
        raise ValueError("benchmark.guidance_scale must be 1 in conditional mode.")

    context_frames = _read_int(options, "context_frames", 4)
    prediction_frames = _read_int(options, "prediction_frames", 8)
    if context_frames + prediction_frames > model_cfg.num_frames:
        raise ValueError("benchmark.context_frames + benchmark.prediction_frames must fit model.num_frames.")
    rollout_horizon, two_block_horizon, three_block_horizon = _rollout_horizons(options, prediction_frames)
    if version == BENCHMARK_PROTOCOL_VERSION and not three_block_horizon:
        raise ValueError("Benchmark protocol version 4 requires three_block_rollout: true.")
    if (two_block_horizon or three_block_horizon) and version < BENCHMARK_DATA_IDENTITY_VERSION and not upgrade_protocol:
        raise ValueError("Growing-prefix rollout requires benchmark protocol version 3.")
    for blocks, horizon in ((2, two_block_horizon), (3, three_block_horizon)):
        if horizon and context_frames + horizon > model_cfg.num_frames:
            raise ValueError(f"benchmark.context_frames + {blocks} * benchmark.prediction_frames must fit model.num_frames.")
    seed = _read_int(options, "seed", 2026, minimum=0)
    counterfactual = options.get("counterfactual", False)
    if not isinstance(counterfactual, bool):
        raise ValueError("benchmark.counterfactual must be a boolean.")
    if counterfactual:
        if version < BENCHMARK_DATA_IDENTITY_VERSION and not upgrade_protocol:
            raise ValueError("Counterfactual evaluation requires benchmark protocol version 3.")
        if not isinstance(dataset, CachedVideoActionDataset) or not dataset.is_synthetic:
            raise ValueError("benchmark.counterfactual currently requires synthetic blob data.")
        if prediction_frames < 2 or model_cfg.spatial_size < 2:
            raise ValueError("Counterfactual evaluation requires at least two forecast frames and a spatial size of two.")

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

    case_versions = _case_versions(dataset, clip_indices)
    data_identity = None
    if version >= BENCHMARK_DATA_IDENTITY_VERSION or upgrade_protocol:
        frames = context_frames + max(prediction_frames, rollout_horizon, two_block_horizon, three_block_horizon)
        data_identity = benchmark_data_identity(dataset, clip_indices, frames)
        if protocol is not None and version >= BENCHMARK_DATA_IDENTITY_VERSION and protocol["data_identity"] != data_identity:
            raise ValueError(
                "Benchmark data does not match the saved protocol. "
                "Use the original cache or matching synthetic generator settings."
            )
        if protocol is None or upgrade_protocol:
            version = BENCHMARK_PROTOCOL_VERSION if three_block_horizon else BENCHMARK_DATA_IDENTITY_VERSION

    return QualityBenchmark(
        dataset=dataset,
        clip_indices=tuple(clip_indices),
        case_versions=case_versions,
        case_ids=tuple(case_ids),
        noise_seeds=tuple(noise_seeds),
        every=_read_int(config, "every", 100),
        context_frames=context_frames,
        prediction_frames=prediction_frames,
        sampling_steps=_read_int(options, "sampling_steps", 8),
        batch_size=_read_int(options, "batch_size", min(batch_size, 2)),
        seed=seed,
        rollout_horizon=rollout_horizon,
        guidance_mode=guidance_mode,
        guidance_scale=guidance_scale,
        protocol_version=version,
        data_identity=data_identity,
        counterfactual=counterfactual,
        two_block_rollout=bool(two_block_horizon),
        three_block_rollout=bool(three_block_horizon),
    )

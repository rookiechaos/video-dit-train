"""Training-time protocol, checkpoint selection and benchmark reports."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
from uuid import uuid4

import torch

from src.benchmark import (
    BENCHMARK_DATA_IDENTITY_VERSION, BENCHMARK_PROTOCOL_VERSION, BenchmarkResult, QualityBenchmark,
    benchmark_required_horizon, build_quality_benchmark, resolve_benchmark_selection,
)
from src.benchmark_results import benchmark_record, benchmark_runtime, result_sha256, verify_training_report
from src.core.hashing import weights_sha256
from src.core.serialization import write_json
from src.data import build_benchmark_dataset
from src.distillation import validate_checkpoint_guidance, validate_distillation_resume, validate_weight_tensors
from src.ema import EMAModel
from src.inference.guidance import DEFAULT_CFG_GUIDANCE_SCALE, validate_guidance_branches, validate_guidance_scale
from src.models.dit import DiTConfig
from src.data.pusht_provenance import checkpoint_run_dir
from src.runtime import RuntimeContext
from src.teacher_evidence import require_observed_branches


def _model_settings(config: DiTConfig) -> tuple[str, tuple[str, int, int] | None]:
    if config.spatial_attention == "dense":
        return config.quantization, None
    tiles_per_side = config.spatial_size // config.patch_size // config.vsa_tile_size
    budget = (config.vsa_backend, config.vsa_tile_size, config.vsa_top_k or tiles_per_side**2)
    return config.quantization, budget


def _saved_protocol(record: dict) -> dict | None:
    protocol = record.get("protocol")
    if (protocol and protocol.get("version") == BENCHMARK_DATA_IDENTITY_VERSION
            and protocol.get("three_block_rollout") is True):
        return {**protocol, "version": BENCHMARK_PROTOCOL_VERSION}
    return protocol


def _verify_best_report(path: Path, checkpoint: dict, best: dict) -> None:
    """Discard a stale best if the checkpoint no longer reproduces its original sidecar."""
    record = checkpoint["benchmark"]
    saved = json.loads(path.with_suffix(".benchmark.json").read_bytes())
    weights, selection, _ = verify_training_report(saved, checkpoint)
    policy = selection or resolve_benchmark_selection({}, record["protocol"])
    if (record.get("diagnostic_reason") or saved["step"] != best["step"] or weights != best.get("weights", "model")
            or policy["metric"] != best["metric"] or saved["metrics"][best["metric"]] != best["value"]):
        raise ValueError("The saved benchmark report disagrees with the best checkpoint.")


@dataclass
class TrainingBenchmark:
    benchmark: QualityBenchmark
    selection: dict[str, str]
    runtime: dict
    best: dict | None = None
    diagnostic_reason: str | None = None

    @property
    def branch_scale(self) -> float:
        return self.benchmark.guidance_scale if self.benchmark.guidance_mode == "cfg" else 1.0

    def restore_best(
        self, previous: dict, resume: Path, out_dir: Path, model_cfg: DiTConfig, saved_model: dict, resume_step: int,
    ) -> None:
        """Carry scores across a restart only for the same protocol, weights and compression."""
        protocol = _saved_protocol(previous)
        best = previous.get("best")
        if not best or self.benchmark.protocol != protocol or not 1 <= best["step"] <= resume_step:
            return
        if "runtime" in previous and previous["runtime"] != self.runtime:
            return
        previous_selection = previous.get("selection") or resolve_benchmark_selection({}, protocol)
        if (best.get("weights", "model") != self.selection["weights"]
                or best.get("metric") != self.selection["metric"] or best.get("split") != "val"):
            return
        settings = _model_settings(model_cfg)
        if self.selection != previous_selection or settings != _model_settings(DiTConfig.from_mapping(saved_model)):
            return

        resume = resume.resolve()
        path = resume.parent / best["checkpoint"]
        if best.get("sha256") and not path.is_file():
            # Pinned snapshots stay in the original run when a rollback archives the tail.
            path = checkpoint_run_dir(resume) / best["checkpoint"]
        if not path.is_file():
            return
        if path.resolve() == resume and best["step"] != resume_step:
            return
        try:
            # Even a dense checkpoint may reference a best from an earlier sparse or QAT stage.
            candidate = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            report = candidate.get("benchmark") or {}
            recorded = report.get("best") or {}
            if (_model_settings(DiTConfig.from_mapping(candidate["config"]["model"])) != settings
                    or ("runtime" in report and report["runtime"] != self.runtime)
                    or _saved_protocol(report) != protocol or candidate.get("step") != best["step"]
                    or any(recorded.get(key) != best.get(key) for key in ("score_id", "step", "value", "metric", "split"))
                    or recorded.get("weights", "model") != best.get("weights", "model")):
                return
            _verify_best_report(path, candidate, best)
            validate_distillation_resume(candidate, None)
            validate_checkpoint_guidance(
                candidate, model_cfg, self.branch_scale, "Inherited best", weights_key=self.selection["weights"],
            )
            validate_weight_tensors(candidate[self.selection["weights"]], context="Inherited best")
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, EOFError, UnpicklingError) as exc:
            if best.get("sha256"):
                raise ValueError(f"Inherited best checkpoint has changed: {path}.") from exc
            return
        self.best = {**best, "checkpoint": os.path.relpath(path.resolve(), out_dir.resolve()), "weights": self.selection["weights"]}

    def evaluate(self, model: torch.nn.Module, ema: EMAModel, rt: RuntimeContext, *, evidence: dict) -> BenchmarkResult:
        weights = self.selection["weights"]
        scale = self.branch_scale
        selected = ema.ema_model if weights == "ema" else model
        self.diagnostic_reason = None
        try:
            if weights == "ema" and (dropout := ema.inherited_dropout()) is not None:
                validate_guidance_branches(dropout, scale, "Inherited EMA benchmark")
            require_observed_branches(evidence, weights, conditional=scale != 0, null=scale != 1)
            if rt.dist_strategy != "fsdp":
                unwrapped = selected.module if hasattr(selected, "module") else selected
                validate_weight_tensors(unwrapped.state_dict(), context=f"Benchmark {weights}")
        except ValueError as exc:
            # Early scores can still be replayed, but cannot win checkpoint selection.
            self.diagnostic_reason = str(exc)
            if rt.is_main:
                print(f"[Benchmark] Diagnostic only. {exc}")
        return self.benchmark.evaluate_cases(selected, rt)

    def checkpoint_state(self, path: Path, step: int, result: BenchmarkResult | None) -> dict:
        """Include the current score before saving the weights that earned it."""
        if result is not None and self.diagnostic_reason is None:
            metric = self.selection["metric"]
            score = result.metrics[metric]
            # A finite short-horizon score cannot rescue a failed rollout elsewhere in the report.
            if all(math.isfinite(value) for value in result.metrics.values()) and (
                self.best is None or score < self.best["value"]
            ):
                # A rollback can reuse a filename, step and even a tied score with different weights.
                self.best = {
                    "checkpoint": path.name, "step": step, "split": "val", "metric": metric,
                    "value": score, "score_id": uuid4().hex, "weights": self.selection["weights"],
                }
        state = {"protocol": self.benchmark.protocol, "best": self.best, "runtime": self.runtime, "selection": self.selection}
        if result is not None and self.diagnostic_reason:
            state["diagnostic_reason"] = self.diagnostic_reason
        # A save without an evaluation must never adopt a sidecar from another run.
        state["result_sha256"] = result_sha256(result.metrics, result.cases) if result is not None else None
        return state

    def write_reports(
        self, path: Path, step: int, result: BenchmarkResult | None, rt: RuntimeContext, quantization: str,
        *, cache_provenance: dict | None = None,
    ) -> None:
        if result is not None:
            # Read only the selected CPU tensors from the saved full checkpoint, including on FSDP and TPU.
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            digest = weights_sha256(saved[self.selection["weights"]])
            del saved
            record = benchmark_record(
                path, step, self.benchmark, result, rt, quantization=quantization,
                weights=self.selection["weights"], weight_digest=digest, selection=self.selection,
            )
            if self.diagnostic_reason:
                record["diagnostic_reason"] = self.diagnostic_reason
            if "synthetic" not in (self.benchmark.data_identity or {}):
                source = cache_provenance or {}
                record["training_split_verified"] = source.get("verified", False)
                if digest := source.get("current_manifest_sha256"):
                    record["cache_manifest_sha256"] = digest
            write_json(path.with_suffix(".benchmark.json"), record)
        write_json(path.parent / "best_benchmark.json", self.best)


def _resolve_sampler(
    options: dict, replay: dict | None, inference_steps: int | None, baked_guidance: float | None,
) -> tuple[dict, dict | None]:
    if baked_guidance is not None or inference_steps is not None:
        mode = "distilled" if baked_guidance is not None else "conditional"
        scale = baked_guidance if baked_guidance is not None else 1.0
        requested = validate_guidance_scale(options.get("guidance_scale", scale), "benchmark.guidance_scale")
        if options.get("guidance_mode", mode) != mode or requested != scale:
            raise ValueError(f"The student benchmark uses guidance_mode={mode} at scale {scale:g}.")
        settings = {"guidance_mode": mode, "guidance_scale": scale}
        if inference_steps is not None:
            settings["sampling_steps"] = inference_steps
        options = {**options, **settings}
        if replay is not None and any(replay.get(key) != value for key, value in settings.items()):
            replay = {**replay, "version": max(2, replay["version"]), **settings}
    elif options.get("guidance_mode") == "distilled":
        raise ValueError("Training-time distilled benchmark mode requires active CFG distillation.")
    elif replay is not None and replay.get("guidance_mode") == "distilled":
        mode = options.get("guidance_mode", "conditional")
        replay = {
            **replay, "version": max(2, replay["version"]), "guidance_mode": mode,
            "guidance_scale": options.get("guidance_scale", DEFAULT_CFG_GUIDANCE_SCALE if mode == "cfg" else 1.0),
        }
    return options, replay


def build_training_benchmark(
    cfg: dict, model_cfg: DiTConfig, batch_size: int, rt: RuntimeContext, ema: EMAModel, *,
    replay: dict | None, three_block_training: bool, use_dmd: bool,
    inference_steps: int | None, baked_guidance: float | None, effective_dropout: float,
) -> TrainingBenchmark | None:
    options = cfg.get("benchmark")
    if options is None:
        return None
    if not isinstance(options, dict):
        raise ValueError("benchmark must be a YAML mapping.")
    if not isinstance(options.get("enabled", False), bool):
        raise ValueError("benchmark.enabled must be a boolean.")
    if not options.get("enabled"):
        return None
    if three_block_training:
        options = {"three_block_rollout": True, **options}
    if replay is not None and any(
        flag in options and options[flag] is not replay.get(flag, False)
        for flag in ("two_block_rollout", "three_block_rollout")
    ):
        # A change of history policy starts a new protocol and checkpoint selection.
        replay = None
    if use_dmd and replay is None:
        options = {"two_block_rollout": True, **options}
    if replay is not None and "counterfactual" in options:
        replay = {**replay, "counterfactual": options["counterfactual"]}
    options, replay = _resolve_sampler(options, replay, inference_steps, baked_guidance)
    forecast = replay if replay is not None else options
    dataset = build_benchmark_dataset(
        cfg, model_cfg, "val", benchmark_required_horizon(forecast), forecast.get("context_frames", 4),
    )
    benchmark = build_quality_benchmark(options, dataset, model_cfg, batch_size, protocol=replay, upgrade_protocol=True)
    assert benchmark is not None
    validate_guidance_branches(
        effective_dropout, benchmark.guidance_scale if benchmark.guidance_mode == "cfg" else 1.0,
        "Training benchmark",
    )
    selection = resolve_benchmark_selection(options, benchmark.protocol)
    if selection["weights"] == "ema" and (
        rt.world_size != 1 or rt.dist_strategy == "fsdp" or ema.ema_model is None
    ):
        raise ValueError("Training-time EMA benchmark selection requires one device with an on-device EMA.")
    runtime = {**benchmark_runtime(rt), "dist_strategy": rt.dist_strategy}
    return TrainingBenchmark(benchmark, selection, runtime)

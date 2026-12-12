import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.benchmark import (
    BENCHMARK_DATA_IDENTITY_VERSION,
    BENCHMARK_PROTOCOL_VERSION,
    BENCHMARK_WEIGHTS,
    benchmark_required_horizon,
    benchmark_selection_weights,
    build_quality_benchmark,
    resolve_benchmark_selection,
)
from src.benchmark_results import benchmark_record, verify_result_binding, weights_sha256, write_json
from src.data import build_benchmark_dataset
from src.distillation import (
    distilled_guidance_scale, distilled_sampling_steps, validate_checkpoint_guidance, validate_distillation_resume,
)
from src.guidance import DEFAULT_CFG_GUIDANCE_SCALE, validate_guidance_scale
from src.model import CausalVideoDiT, CausalVideoDiTBlock, DiTConfig
from src.pusht_provenance import benchmark_split_metadata
from src.quantization import QUANTIZATION_MODES
from src.runtime import ULYSSES_QKV_PACK_BACKENDS, cleanup_runtime, launch_tpu, setup_runtime, wrap_model


_FORECAST_FIELDS = ("context_frames", "prediction_frames", "sampling_steps", "rollout_horizon", "batch_size", "seed")


def check_replay(expected, actual, *, rtol: float, atol: float, field: str) -> None:
    if expected is None or actual is None:
        raise ValueError(f"Replay comparison requires a finite result at {field}.")
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key, value in expected.items():
            check_replay(value, actual[key], rtol=rtol, atol=atol, field=f"{field}.{key}")
        return
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (value, replayed) in enumerate(zip(expected, actual)):
            check_replay(value, replayed, rtol=rtol, atol=atol, field=f"{field}[{index}]")
        return
    if type(expected) is float and type(actual) is float:
        if math.isfinite(expected) and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
            return
    elif type(expected) is type(actual) and expected == actual:
        return
    raise ValueError(f"Replay mismatch at {field}. Saved={expected!r}, replayed={actual!r}.")


def _require_finite_scores(value, field: str) -> None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"Benchmark produced a nonfinite score at {field}.")
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_scores(item, f"{field}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_finite_scores(item, f"{field}[{index}]")


def _resolve_guidance(
    benchmark_cfg: dict,
    student_scale: float | None,
    mode_override: str | None,
    scale_override: float | None,
) -> tuple[str, float]:
    if student_scale is not None:
        if mode_override not in (None, "distilled"):
            raise ValueError("A CFG-distilled checkpoint requires guidance mode 'distilled'.")
        if scale_override is not None and scale_override != student_scale:
            raise ValueError(f"This student was distilled at guidance scale {student_scale}.")
        return "distilled", student_scale

    configured_mode = benchmark_cfg.get("guidance_mode", "conditional")
    mode = mode_override
    if mode is None:
        mode = "cfg" if scale_override is not None else configured_mode
    if mode == "distilled":
        raise ValueError("Guidance mode 'distilled' requires a CFG-distilled checkpoint.")

    scale = scale_override
    if scale is None:
        default_scale = DEFAULT_CFG_GUIDANCE_SCALE if mode == "cfg" else 1.0
        scale = benchmark_cfg.get("guidance_scale", default_scale) if mode == configured_mode else default_scale
    scale = validate_guidance_scale(scale, "benchmark.guidance_scale")
    return mode, scale


def _read_report_protocol(path: Path, flag: str, split: str) -> tuple[dict, str | None]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("protocol"), dict):
        raise ValueError(f"{flag} requires a benchmark report with a protocol.")
    if report.get("split") != split:
        raise ValueError(f"{flag} requires a report for the {split!r} split.")
    protocol = report["protocol"]
    version = protocol.get("version")
    if (type(version) is not int or not BENCHMARK_DATA_IDENTITY_VERSION <= version <= BENCHMARK_PROTOCOL_VERSION
            or not isinstance(protocol.get("data_identity"), dict)):
        raise ValueError(f"{flag} requires a supported report with data identity. Re-evaluate the reference checkpoint without --check.")
    if version == BENCHMARK_PROTOCOL_VERSION and protocol.get("three_block_rollout") is not True:
        raise ValueError("Benchmark protocol version 4 requires three_block_rollout: true.")
    return protocol, report.get("cache_manifest_sha256")


def _test_seed(seed: int) -> int:
    if type(seed) is not int or seed < 0:
        raise ValueError("The validation seed must be a nonnegative integer.")
    # The CPU generator uses the low 32 bits. Reserve a different range for test noise.
    return (seed + (1 << 31)) % (1 << 64)


def _test_settings_from_validation(protocol: dict) -> dict:
    fields = (*_FORECAST_FIELDS, "guidance_mode", "guidance_scale")
    if missing := set(fields) - protocol.keys():
        raise ValueError(f"Validation protocol is missing settings {', '.join(sorted(missing))}.")
    case_ids = protocol.get("case_ids")
    if not isinstance(case_ids, list) or len(case_ids) < 2:
        raise ValueError("Validation protocol must contain at least two cases.")
    return {
        **{name: protocol[name] for name in fields},
        **{name: protocol.get(name, False) for name in ("counterfactual", "two_block_rollout", "three_block_rollout")},
        "num_samples": len(case_ids),
        "seed": _test_seed(protocol["seed"]),
    }


def _replay_weight_source(report: dict, benchmark_state: dict, protocol: dict) -> tuple[str, dict | None]:
    weights = report["weights"]
    if weights not in BENCHMARK_WEIGHTS:
        raise ValueError("The saved benchmark report has an invalid weight source.")
    selection = benchmark_state.get("selection")
    if selection != report.get("selection"):
        raise ValueError("The saved benchmark report and checkpoint disagree on selection settings.")
    if selection is None and weights != "model":
        raise ValueError("The default training benchmark uses model weights.")
    if selection is not None:
        if not isinstance(selection, dict):
            raise ValueError("The checkpoint has invalid benchmark selection settings.")
        resolved = resolve_benchmark_selection({
            "selection_weights": selection.get("weights"),
            "selection_metric": selection.get("metric"),
        }, protocol)
        if selection != resolved or weights != resolved["weights"]:
            raise ValueError("The saved benchmark report has inconsistent selection settings and weights.")
    return weights, selection


def _verify_training_report(saved: dict, state: dict, weight_digest: str) -> None:
    """Verify saved inputs exactly while still allowing cross-backend numerical replay."""
    benchmark = state["benchmark"]
    for field, value in (
        ("schema_version", 1), ("step", state["step"]), ("split", "val"), ("protocol", benchmark["protocol"]),
    ):
        check_replay(saved[field], value, rtol=0, atol=0, field=field)
    if "runtime" in benchmark:
        # Compare the training metadata to the checkpoint, not the replay machine.
        for field, value in benchmark["runtime"].items():
            if field != "dist_strategy":
                check_replay(saved["runtime"][field], value, rtol=0, atol=0, field=f"runtime.{field}")
    verify_result_binding(saved, state, weight_digest)


def _eval_tpu_worker(_index: int, argv: tuple[str, ...]) -> None:
    main(argv, tpu_worker=True)


def main(argv=None, *, tpu_worker: bool = False) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Video DiT checkpoint on a fixed benchmark split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--weights", choices=BENCHMARK_WEIGHTS,
                        help="Override configured benchmark weights outside replay (default: model)")
    parser.add_argument("--quantization", choices=QUANTIZATION_MODES,
                        help="Override the checkpoint's fake quantization mode")
    parser.add_argument("--guidance-mode", choices=("conditional", "cfg", "distilled"))
    parser.add_argument("--guidance-scale", type=float, help="Override the CFG scale for a teacher checkpoint")
    parser.add_argument("--sampling-steps", type=int, help="Override the number of Euler steps per forecast block")
    parser.add_argument("--rollout-horizon", type=int, help="Set the rollout length for a new held-out test protocol")
    parser.add_argument("--two-block-rollout", action=argparse.BooleanOptionalAction,
                        help="Score a growing two-block prefix in a new held-out test protocol")
    parser.add_argument("--three-block-rollout", action=argparse.BooleanOptionalAction,
                        help="Score a growing three-block prefix in a new held-out test protocol")
    parser.add_argument("--counterfactual", action=argparse.BooleanOptionalAction, help="Score synthetic action branches with separate ground truth")
    parser.add_argument("--kv-cache", action="store_true", help="Cache clean history during each dense Euler window")
    parser.add_argument("--sequence-parallel", choices=("none", "ring", "ulysses"), help="Override the checkpoint's temporal attention backend")
    parser.add_argument("--sequence-parallel-size", type=int, help="Override the checkpoint's sequence group size")
    parser.add_argument("--ulysses-qkv-pack", choices=ULYSSES_QKV_PACK_BACKENDS,
                        help="Override the local packing kernel used by Ulysses")
    parser.add_argument("--device", choices=("auto", "xla"), default="auto", help="Use TPU explicitly or select the local accelerator")
    parser.add_argument("--processes", choices=("1", "all"), help="Number of TPU workers for --device xla")
    protocol_sources = parser.add_mutually_exclusive_group()
    protocol_sources.add_argument("--protocol-from", type=Path, help="Reuse cases and forecast settings from a report on this split")
    protocol_sources.add_argument("--test-settings-from", type=Path, help="Use validation forecast settings with new test cases")
    parser.add_argument("--timing", action="store_true", help="Warm up once, then measure synchronized forecast latency")
    parser.add_argument("--data-dir", help="Location of the latent cache if it moved since training")
    parser.add_argument("--allow-unverified-splits", action="store_true",
                        help="Allow missing PushT training evidence and mark the report unverified")
    parser.add_argument("--output", type=Path, help="Path for the replay report. Defaults to JSON on stdout.")
    parser.add_argument("--check", action="store_true", help="Verify against the saved training benchmark report")
    parser.add_argument("--rtol", type=float, default=1e-4, help="Relative replay tolerance")
    parser.add_argument("--atol", type=float, default=1e-6, help="Absolute replay tolerance")
    argv = tuple(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)

    if args.check and args.split != "val":
        parser.error("--check requires --split val.")
    if args.check and args.quantization is not None:
        parser.error("--check uses the saved quantization mode. Omit --quantization.")
    if args.check and args.ulysses_qkv_pack is not None:
        parser.error("--check uses the saved Ulysses packing backend. Omit --ulysses-qkv-pack.")
    if args.check and (args.guidance_mode is not None or args.guidance_scale is not None):
        parser.error("--check uses the saved guidance settings. Omit guidance overrides.")
    if args.sampling_steps is not None:
        if args.sampling_steps < 1:
            parser.error("--sampling-steps must be a positive integer.")
        if args.check:
            parser.error("--check uses the saved sampling steps. Omit --sampling-steps.")
    if args.check and args.protocol_from is not None:
        parser.error("--check uses the checkpoint's protocol. Omit --protocol-from.")
    if args.counterfactual is not None and (args.check or args.protocol_from is not None):
        parser.error("The selected replay protocol fixes counterfactual evaluation. Omit the counterfactual override.")
    if args.rollout_horizon is not None:
        if args.rollout_horizon < 0:
            parser.error("--rollout-horizon must be nonnegative.")
        if args.split != "test" or args.protocol_from is not None:
            parser.error("--rollout-horizon requires a new test protocol. Use --split test without --protocol-from.")
    growing_overrides = {
        "two_block_rollout": args.two_block_rollout,
        "three_block_rollout": args.three_block_rollout,
    }
    for name, override in growing_overrides.items():
        if override is not None and (args.split != "test" or args.protocol_from is not None):
            parser.error(f"--{name.replace('_', '-')} requires a new test protocol. Use --split test without --protocol-from.")
    if args.test_settings_from is not None:
        if args.split != "test":
            parser.error("--test-settings-from requires --split test.")
        if any(override is not None for override in (
            args.guidance_mode, args.guidance_scale, args.sampling_steps, args.counterfactual, *growing_overrides.values(),
        )):
            parser.error("--test-settings-from fixes forecast settings. Use --rollout-horizon to change the sliding horizon.")
    if any(not math.isfinite(value) or value < 0 for value in (args.rtol, args.atol)):
        parser.error("Replay tolerances must be finite and nonnegative.")

    checkpoint_path = args.checkpoint.resolve()
    report_path = checkpoint_path.with_suffix(".benchmark.json")
    protected = {checkpoint_path, report_path, checkpoint_path.parent / "best_benchmark.json"}
    if args.protocol_from is not None:
        protected.add(args.protocol_from)
    if args.test_settings_from is not None:
        protected.add(args.test_settings_from)
    if args.output is not None and args.output.resolve() in {path.resolve() for path in protected}:
        parser.error("--output must differ from the checkpoint and input reports.")
    if args.check and not report_path.is_file():
        parser.error(f"No training benchmark report found at {report_path}.")
    if args.processes is not None and args.device != "xla":
        parser.error("--processes requires --device xla.")
    if args.device == "xla" and not tpu_worker:
        try:
            launch_tpu(_eval_tpu_worker, (argv,), args.processes or "1")
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return

    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        validate_distillation_resume(state, None)
        cfg = dict(state["config"])
        if args.data_dir is not None:
            cfg["data"] = {**cfg["data"], "data_dir": args.data_dir}

        model_options = cfg["model"]
        if args.quantization is not None:
            model_options = {**model_options, "quantization": args.quantization}
        model_cfg = DiTConfig.from_mapping(model_options)
        benchmark_cfg = {**(cfg.get("benchmark") or {}), "enabled": True}
        benchmark_state = state.get("benchmark") or {}
        saved_protocol = benchmark_state.get("protocol")
        selection = None
        if args.check:
            if saved_protocol is None:
                raise ValueError(f"Checkpoint {checkpoint_path} does not contain a replay protocol.")
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or not isinstance(saved.get("runtime", {}), dict):
                raise ValueError("Expected a saved training benchmark report.")
            weight_source, selection = _replay_weight_source(saved, benchmark_state, saved_protocol)
            if args.weights is not None and args.weights != weight_source:
                raise ValueError(f"--check uses the saved {weight_source!r} weight source.")
            check_replay(
                saved.get("runtime", {}).get("quantization", "none"), model_cfg.quantization,
                rtol=args.rtol, atol=args.atol, field="runtime.quantization",
            )
        else:
            weight_source = args.weights or benchmark_selection_weights(benchmark_cfg)
        weights = state.get(weight_source)
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"Checkpoint {checkpoint_path} has no {weight_source!r} weights.")
        weight_digest = weights_sha256(weights)
        if args.check:
            _verify_training_report(saved, state, weight_digest)
        if saved_protocol is not None:
            benchmark_cfg.update({field: saved_protocol[field] for field in _FORECAST_FIELDS if field in saved_protocol})
            benchmark_cfg["guidance_mode"] = saved_protocol.get("guidance_mode", "conditional")
            benchmark_cfg["guidance_scale"] = saved_protocol.get("guidance_scale", 1.0)
            benchmark_cfg["counterfactual"] = saved_protocol.get("counterfactual", False)
            benchmark_cfg.update({name: saved_protocol.get(name, False) for name in growing_overrides})
            if args.split == "test":
                benchmark_cfg["num_samples"] = len(saved_protocol["case_ids"])
        elif (student_steps := distilled_sampling_steps(cfg)) is not None:
            benchmark_cfg["sampling_steps"] = student_steps
        guidance_mode, guidance_scale = args.guidance_mode, args.guidance_scale
        reference_manifest = saved.get("cache_manifest_sha256") if args.check else None
        if args.test_settings_from is not None:
            reference, reference_manifest = _read_report_protocol(args.test_settings_from, "--test-settings-from", "val")
            benchmark_cfg.update(_test_settings_from_validation(reference))
            guidance_mode, guidance_scale = benchmark_cfg["guidance_mode"], benchmark_cfg["guidance_scale"]
        elif args.split == "test" and args.protocol_from is None:
            benchmark_cfg["seed"] = _test_seed(benchmark_cfg.get("seed", 2026))
        if args.rollout_horizon is not None:
            benchmark_cfg["rollout_horizon"] = args.rollout_horizon
        benchmark_cfg.update({name: override for name, override in growing_overrides.items() if override is not None})
        protocol = saved_protocol if args.split == "val" else None
        if args.protocol_from is not None:
            reference, reference_manifest = _read_report_protocol(args.protocol_from, "--protocol-from", args.split)
            protocol = {**reference, "sampling_steps": benchmark_cfg.get("sampling_steps", 8)}
        mode, scale = _resolve_guidance(
            benchmark_cfg, distilled_guidance_scale(cfg), guidance_mode, guidance_scale
        )
        if not args.check:
            validate_checkpoint_guidance(
                state, model_cfg, scale if mode == "cfg" else 1.0, "Benchmark evaluation", weights_key=weight_source,
            )
        benchmark_cfg.update(guidance_mode=mode, guidance_scale=scale)
        if protocol is not None and (
            mode != protocol.get("guidance_mode", "conditional") or scale != protocol.get("guidance_scale", 1.0)
        ):
            if args.check:
                raise ValueError("The saved guidance protocol does not match the checkpoint's distillation mode.")
            protocol = {
                **protocol, "version": max(2, protocol["version"]),
                "guidance_mode": mode, "guidance_scale": scale,
            }
        if args.sampling_steps is not None:
            benchmark_cfg["sampling_steps"] = args.sampling_steps
            if protocol is not None:
                protocol = {**protocol, "sampling_steps": args.sampling_steps}
        if args.counterfactual is not None:
            benchmark_cfg["counterfactual"] = args.counterfactual
            if protocol is not None:
                protocol = {**protocol, "counterfactual": args.counterfactual}
        options = protocol if protocol is not None else benchmark_cfg

        dataset = build_benchmark_dataset(
            cfg, model_cfg, args.split, benchmark_required_horizon(options), options.get("context_frames", 4)
        )
        split_metadata = benchmark_split_metadata(
            checkpoint_path, state, cfg["data"].get("data_dir", ""), dataset,
            allow_unverified=args.allow_unverified_splits or (args.check and not saved.get("training_split_verified")),
        )
        if reference_manifest is not None and reference_manifest != split_metadata.get("cache_manifest_sha256"):
            raise ValueError("The reference report belongs to a different evaluation cache manifest.")
        if args.check and saved.get("training_split_verified") and not split_metadata.get("training_split_verified"):
            raise ValueError("A verified training benchmark requires verified split evidence on replay.")
        benchmark = build_quality_benchmark(
            benchmark_cfg, dataset, model_cfg, cfg["train"]["batch_size"],
            protocol=protocol, upgrade_protocol=not args.check,
        )
        assert benchmark is not None

        train_cfg = cfg["train"]
        use_xla = args.device == "xla"
        sequence_backend = args.sequence_parallel or ("none" if use_xla else train_cfg.get("sequence_parallel", "none"))
        sequence_size = args.sequence_parallel_size
        if sequence_size is None:
            sequence_size = 1 if use_xla or args.sequence_parallel == "none" else train_cfg.get("sequence_parallel_size", 1)
        configured_pack = train_cfg.get("ulysses_qkv_pack", "torch") if sequence_backend == "ulysses" else "torch"
        qkv_pack = args.ulysses_qkv_pack or configured_pack
        if args.check:
            check_replay(
                saved.get("runtime", {}).get("ulysses_qkv_pack", "torch"), qkv_pack,
                rtol=args.rtol, atol=args.atol, field="runtime.ulysses_qkv_pack",
            )
        strategy = train_cfg.get("dist_strategy", "ddp")
        if use_xla:
            strategy = "xla"
        elif strategy == "xla":
            strategy = "ddp"
        elif int(os.environ.get("WORLD_SIZE", "1")) > 1 and (
            strategy == "none" or (strategy == "fsdp" and not torch.cuda.is_available())
        ):
            # Full weights can use DDP if the training strategy cannot run on this worker group.
            strategy = "ddp"
        rt = setup_runtime(
            prefer_fp16=not use_xla and bool(train_cfg.get("prefer_fp16", False)),
            dist_strategy=strategy,
            sequence_parallel=sequence_backend,
            sequence_parallel_size=sequence_size,
            ulysses_qkv_pack=qkv_pack,
            accelerator="tpu" if use_xla else "auto",
        )
        try:
            raw_model = CausalVideoDiT(model_cfg)
            raw_model.load_state_dict(weights)
            raw_model.set_sequence_parallel(rt)
            model = wrap_model(raw_model, rt, block_cls=CausalVideoDiTBlock)
            if args.timing:
                benchmark.evaluate_cases(model, rt, kv_cache=args.kv_cache)
            result = benchmark.evaluate_cases(model, rt, measure_time=args.timing, kv_cache=args.kv_cache)
        finally:
            cleanup_runtime(rt)

        if not rt.is_main:
            return
        report = benchmark_record(
            checkpoint_path, state["step"], benchmark, result, rt, weights=weight_source, split=args.split,
            weight_digest=weight_digest, quantization=model_cfg.quantization, selection=selection,
        )
        report.update(split_metadata)
        _require_finite_scores(report["metrics"], "metrics")
        _require_finite_scores(report["cases"], "cases")
        if args.kv_cache:
            report["runtime"]["kv_cache"] = True
        if result.timing is not None:
            report["timing"] = result.timing
        if args.check:
            for field in ("metrics", "cases"):
                check_replay(saved[field], report[field], rtol=args.rtol, atol=args.atol, field=field)
            print(f"Replay verified against {report_path}.", file=sys.stderr)

        if args.output is None:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            write_json(args.output, report)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

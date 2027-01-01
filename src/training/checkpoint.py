"""Validation, checkpoint construction and sidecar publication at a completed step."""

from dataclasses import dataclass

from src.checkpoint import save_checkpoint
from src.core.serialization import write_json
from src.evaluation.flow_loss import evaluate_val_loss
from src.logger import format_training_progress
from src.training.setup import TrainingSession
from src.training_resume import capture_exact_training


@dataclass(frozen=True)
class StepEvents:
    log: bool
    validate: bool
    benchmark: bool
    save: bool

    @classmethod
    def for_step(cls, run: TrainingSession, *, first: bool) -> "StepEvents":
        step = run.state.step + 1
        settings = run.cfg["train"]
        last = step == settings["max_steps"]
        benchmark = run.evaluation.benchmark if run.evaluation is not None else None
        evaluate = benchmark is not None and (last or step % benchmark.every == 0)
        return cls(
            log=first or step % settings.get("log_every", 10) == 0,
            validate=last or step % settings.get("val_every", 50) == 0,
            benchmark=evaluate,
            save=last or evaluate or step % settings.get("save_every", 500) == 0,
        )


def _publish(run, events, evidence, benchmark_result, probe_report):
    state, plan, rt = run.state, run.plan, run.rt
    step, evaluation, probes = state.step, run.evaluation, run.probes
    if state.device_schedule is not None and not events.log:
        state.device_schedule.sync_host()
    checkpoint_path = run.out_dir / f"ckpt_{step:06d}.pt"
    if plan.distillation is not None and checkpoint_path.resolve() == plan.distillation.checkpoint:
        raise ValueError("Student checkpoint would overwrite the teacher. Choose a different train.output_dir.")
    benchmark_state = None
    if evaluation is not None:
        benchmark_state = evaluation.checkpoint_state(checkpoint_path, step, benchmark_result)
    dmd_state = plan.dmd.state_dict() if plan.dmd is not None else None
    exact_checkpoint = None
    if state.exact_identity is not None:
        exact_checkpoint = capture_exact_training(
            rt, state.exact_generators, identity=state.exact_identity, schedule_steps=state.schedule_steps,
            consumed_batches=state.consumed_batches,
        )
    save_checkpoint(
        checkpoint_path, state.model, state.ema, state.optimizer, state.scheduler, rt, step, run.cfg,
        benchmark=benchmark_state, dmd=dmd_state, exact_training=exact_checkpoint,
        workbench_sha256=probes.report_digest(probe_report) if probe_report else None,
        cache_provenance=run.cache_provenance, effective_action_dropout=plan.effective_dropout,
        validation=run.validation_protocol, **evidence,
        distillation_identity=plan.distillation.identity if plan.distillation is not None else None, run_id=state.run_id,
    )
    if rt.is_main:
        if evaluation is not None:
            evaluation.write_reports(
                checkpoint_path, step, benchmark_result, rt, state.raw_model.cfg.quantization,
                cache_provenance=run.cache_provenance,
            )
        if probe_report is not None:
            write_json(checkpoint_path.with_suffix(".workbench.json"), probe_report)
            print(f"[Workbench] {probes.render_training_report(run.out_dir, verify_weights=False)}")
        print(f"[Checkpoint] Saved step {step} -> {checkpoint_path}")


def evaluate_and_save(run: TrainingSession, events: StepEvents, metrics: dict) -> None:
    state, plan, rt = run.state, run.plan, run.rt
    step, model, ema = state.step, state.model, state.ema
    benchmark_result = probe_report = evidence = None
    run_probes = events.save and run.workbench is not None
    if events.save:
        evidence = state.branches.snapshot(plan.inference_steps, plan.baked_guidance)
    if events.validate or events.benchmark or run_probes:
        with plan.compression.benchmark(step, state.raw_model, ema.ema_model):
            if events.validate:
                val_loss, val_ema_loss = evaluate_val_loss(
                    model, ema, run.inputs.val_loader, rt, **plan.validation_options,
                )
                metrics["val_loss"] = round(val_loss, 6)
                if val_ema_loss is not None:
                    metrics["val_ema_loss"] = round(val_ema_loss, 6)
            if events.benchmark:
                benchmark_result = run.evaluation.evaluate(model, ema, rt, evidence=evidence)
                metrics.update(benchmark_result.metrics)
            if run_probes:
                probe_report = run.workbench.evaluate(
                    ema.ema_model, step, state.run_id, inherited_dropout=ema.inherited_dropout(),
                )
                if run.cfg["data"].get("data_dir"):
                    # Match the offline evaluator's field order for byte-identical recovery.
                    manifest_sha = (run.cache_provenance or {}).get("current_manifest_sha256")
                    if manifest_sha is not None:
                        probe_report["cache_manifest_sha256"] = manifest_sha
                    probe_report["training_split_verified"] = (run.cache_provenance or {}).get("verified", False)
                metrics.update(probe_report["metrics"])

    if metrics:
        run.logger.log(step, metrics)
        if rt.is_main:
            print(format_training_progress(step, run.cfg["train"]["max_steps"], metrics))
    if events.save:
        _publish(run, events, evidence, benchmark_result, probe_report)

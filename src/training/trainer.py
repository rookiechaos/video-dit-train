"""Public training API. Callers own the runtime, the trainer owns run-local resources."""

import time
from contextlib import ExitStack
from copy import deepcopy

from src.compression_schedule import apply_compression
from src.core.config import validate_training_recipe
from src.core.runtime import (
    RuntimeContext,
    device_batches,
    dispatch_xla_step,
    sync_device,
)
from src.core.serialization import write_json
from src.history_training import generated_history_enabled
from src.training.batch import compute_gradients, infinite_batches
from src.training.checkpoint import StepEvents, evaluate_and_save
from src.training.metrics import BatchLayout, summarize
from src.training.optimizer import optimizer_attempt
from src.training.setup import TrainingSession, prepare_training
from src.training.state import TrainingOptionError, TrainingOptions, TrainingState
from src.xla_profile import XLAProfile


def _activate_stage(run: TrainingSession, *, first: bool) -> None:
    state, plan = run.state, run.plan
    step = state.step + 1
    history = plan.generated_history
    if history is not None and not first and not state.history_verified and history.probability_at(step) > 0:
        state.history_verified = history.verify_ema(state.ema, state.branches, plan.inference_steps, plan.baked_guidance)
    stage = plan.compression.at(step)
    if stage != state.active_compression:
        apply_compression(state.raw_model, stage)
        apply_compression(state.ema.ema_model, stage)
        if plan.dmd is not None:
            apply_compression(plan.dmd.objective.fake_model, stage)
        state.active_compression = stage


def _profile(run: TrainingSession, options: TrainingOptions) -> XLAProfile | None:
    if options.profile_steps is None:
        return None

    def count_updates() -> int:
        schedule = run.state.device_schedule
        return int(schedule.updates.item()) if schedule is not None else run.state.scheduler.last_epoch

    return XLAProfile(options.profile_warmup, options.profile_steps, run.rt, count_updates)


def _finish_profile(run, profile, layout, events, options):
    profile.end_step(synchronize=events.validate or events.save)
    report = profile.report(tokens_per_update=layout.tokens)
    if report is None:
        return profile
    if run.rt.is_main:
        report.update({
            "step_first": run.state.step - options.profile_steps + 1,
            "step_last": run.state.step,
            "gradient_check": run.cfg["train"].get("xla_gradient_check", "host"),
            "batch_size": run.plan.batch_size, "grad_accum": run.plan.grad_accum,
            "effective_batch_size": layout.clips,
        })
        write_json(run.out_dir / "xla_profile.json", report)
        print(f"[XLA Profile] Saved {run.out_dir / 'xla_profile.json'}")
    return None


class Trainer:
    """One validated recipe and one invocation of fit, optionally restored from a checkpoint."""

    def __init__(self, cfg: dict, rt: RuntimeContext, *, options: TrainingOptions | None = None):
        self.cfg = deepcopy(cfg)
        self.rt = rt
        self.options = options or TrainingOptions()
        self.state: TrainingState | None = None
        if "post_training" in self.cfg and not (self.options.resume or self.options.init_from):
            raise TrainingOptionError("post_training must come from a checkpoint.")
        self.cfg.pop("post_training", None)
        validate_training_recipe(self.cfg)
        settings = self.cfg["train"]
        if settings.get("device") != "xla" and settings.get("xla_gradient_check") == "device":
            raise TrainingOptionError("Device gradient checks require a TPU config.")
        if self.options.profile_steps and rt.device_type != "xla":
            raise TrainingOptionError("XLA profiling requires a TPU runtime.")
        if rt.device_type == "xla" and generated_history_enabled(settings):
            raise TrainingOptionError("TPU training does not support EMA generated history.")

    def fit(self) -> TrainingState:
        if self.state is not None:
            raise RuntimeError("A Trainer can only be run once. Use a new Trainer to resume.")
        with ExitStack() as resources:
            run = prepare_training(self.cfg, self.rt, self.options, resources)
            self.state = run.state
            self._train(run)
        return self.state

    def _train(self, run: TrainingSession) -> None:
        state, plan, rt = run.state, run.plan, run.rt
        layout = BatchLayout.for_session(run)
        profile = _profile(run, self.options)
        batches = infinite_batches(
            device_batches(run.inputs.train_loader, rt, batches_per_execution=plan.grad_accum),
            run.inputs.train_sampler, consumed_batches=state.consumed_batches,
        )
        state.model.train()
        start = state.step
        while state.step < run.cfg["train"]["max_steps"]:
            first = state.step == start
            _activate_stage(run, first=first)
            events = StepEvents.for_step(run, first=first)
            if profile is not None:
                profile.begin_step()
            measure = rt.device_type != "xla" or events.log
            if measure:
                sync_device(rt)
                started = time.perf_counter()
            totals = compute_gradients(state, plan, rt, batches, log=events.log)
            # Both counterfactual branches have their own supervised flow targets.
            update = optimizer_attempt(
                state, rt, global_batch_clips=layout.clips,
                supervised_clips=plan.local_batch_clips + 2 * totals.num_paired * plan.batch_size,
                profile=profile,
            )
            state.advance(plan.grad_accum)
            if measure:
                sync_device(rt)
                dt = time.perf_counter() - started
            else:
                dispatch_xla_step(rt)
            metrics = summarize(run, layout, totals, update, dt) if events.log else {}
            if profile is not None:
                profile = _finish_profile(run, profile, layout, events, self.options)
            evaluate_and_save(run, events, metrics)

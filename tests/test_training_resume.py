from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.distillation import distilled_sampling_steps, load_velocity_distillation
from src.logger import MetricLogger
from src.model import DiTConfig
from src.runtime import NoOpScaler, RuntimeContext, optimizer_step
from train import main


def _cpu_runtime() -> RuntimeContext:
    return RuntimeContext(
        device=torch.device("cpu"), device_type="cpu", dtype=torch.float32, scaler=NoOpScaler(),
        is_dist=False, dist_strategy="none", rank=0, local_rank=0, world_size=1,
    )


def _tiny_config(output_dir: Path) -> dict:
    return {
        "model": {
            "in_channels": 1, "action_dim": 2, "spatial_size": 4, "patch_size": 2, "num_frames": 4,
            "hidden_dim": 16, "depth": 1, "num_heads": 2, "action_dropout": 0.0,
        },
        "data": {"synthetic_samples": 4},
        "train": {
            "batch_size": 2, "max_steps": 1, "warmup_steps": 0, "val_batches": 1, "lr": 0.001,
            "output_dir": str(output_dir),
        },
        "benchmark": {
            "enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2, "sampling_steps": 1,
        },
    }


class TrainingResumeTest(TestCase):
    def test_validation_frequency_preserves_training_and_logs_the_applied_rate(self):
        with TemporaryDirectory() as directory, patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
            root = Path(directory)
            recipe = root / "train.yaml"
            states, losses = [], []
            for every in (1, 3):
                run = root / str(every)
                cfg = _tiny_config(run)
                cfg["benchmark"]["enabled"] = False
                cfg["train"].update(max_steps=5, seed=23, val_every=every, log_every=1, warmup_steps=3)
                recipe.write_text(yaml.safe_dump(cfg))
                applied = []

                def step(optimizer, runtime):
                    applied.append(optimizer.param_groups[0]["lr"])
                    optimizer_step(optimizer, runtime)

                with patch("src.training.optimizer.optimizer_step", side_effect=step), torch.random.fork_rng(devices=[]):
                    # The mocked CPU runtime normally seeds the training stream on startup.
                    torch.default_generator.manual_seed(cfg["train"]["seed"])
                    main(["--config", str(recipe)])
                records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["lr"] for r in records], applied)
                self.assertAlmostEqual(applied[0], 0.001 / 3)
                self.assertLess(applied[-1], applied[-2])
                states.append(torch.load(run / "ckpt_000005.pt", map_location="cpu", weights_only=True))
                losses.append([r["train_loss"] for r in records])
            self.assertEqual(*losses)
            for field in ("model", "ema"):
                torch.testing.assert_close(states[0][field], states[1][field], rtol=0, atol=0)
            first, second = (state["optimizer"] for state in states)
            self.assertEqual(first["param_groups"], second["param_groups"])
            torch.testing.assert_close(first["state"], second["state"], rtol=0, atol=0)

    def test_empty_fork_is_rejected_before_creating_run_artifacts_and_can_retry(self):
        with TemporaryDirectory() as directory, patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
            root = Path(directory)
            recipe, source, fork = root / "train.yaml", root / "source", root / "fork"
            config = _tiny_config(source)
            recipe.write_text(yaml.safe_dump(config))
            args = ["--config", str(recipe)]
            main(args)
            args.extend(["--resume", str(source / "ckpt_000001.pt")])
            config["train"]["output_dir"] = str(fork)
            for steps in (0, 1):
                config["train"]["max_steps"] = steps
                recipe.write_text(yaml.safe_dump(config))
                with self.assertRaisesRegex(ValueError, "max_steps"):
                    main(args)
                self.assertFalse(fork.exists())
            config["train"]["max_steps"] = 2
            recipe.write_text(yaml.safe_dump(config))
            main(args)
            self.assertTrue((fork / "ckpt_000002.pt").is_file())

    def test_foreign_checkpoint_cannot_roll_back_an_existing_run(self):
        with TemporaryDirectory() as directory, patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
            root = Path(directory)
            recipe, run, other = root / "train.yaml", root / "run", root / "other"
            args = ["--config", str(recipe)]
            for output in (other, run):
                config = _tiny_config(output)
                config["train"].update(max_steps=2, save_every=1, log_every=1)
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(args)
            foreign = run / "copied.pt"
            foreign.write_bytes((other / "ckpt_000001.pt").read_bytes())
            before = {p.name: p.read_bytes() for p in run.iterdir()}
            with self.assertRaisesRegex(ValueError, "does not match the training run"):
                main([*args, "--resume", str(foreign)])
            self.assertEqual(before, {p.name: p.read_bytes() for p in run.iterdir()})
            config["train"]["output_dir"] = str(root / "fork")
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            main([*args, "--resume", str(foreign)])
            ids = {json.loads((d / "training_run.json").read_text())["run_id"] for d in (run, other, root / "fork")}
            self.assertEqual(len(ids), 3)

    def test_best_selection_rejects_reused_filenames_and_changed_execution_precision(self):
        with TemporaryDirectory() as directory, patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
            root = Path(directory)
            recipe, run = root / "train.yaml", root / "run"
            config = _tiny_config(run)
            config["train"].update(lr=1e-12, max_steps=2)
            config["benchmark"]["every"] = 1
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            args = ["--config", str(recipe)]
            main(args)
            first, second = run / "ckpt_000001.pt", run / "ckpt_000002.pt"
            original = first.read_bytes()
            for change in ("identity", "candidate_precision", "renamed", "precision"):
                with self.subTest(change=change):
                    first.write_bytes(original)
                    target = first if change in ("identity", "candidate_precision") else second
                    state = torch.load(target, weights_only=True)
                    if change == "identity":
                        state["benchmark"]["best"]["score_id"] = "another_run"
                    elif change == "renamed":
                        target = first
                    else:
                        state["benchmark"]["runtime"]["dtype"] = "torch.float16"
                    torch.save(state, target)
                    destination = run if change == "renamed" else root / change
                    config["train"].update(max_steps=3, output_dir=str(destination))
                    recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                    main([*args, "--resume", str(first if change == "renamed" else second)])
                    best = json.loads((destination / "best_benchmark.json").read_text())
                    self.assertEqual(best["step"], 3)

    def test_recipe_cannot_grant_a_four_step_sampler_to_untrained_or_baseline_weights(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            root = Path(directory)
            recipe = root / "train.yaml"
            config = _tiny_config(root / "baseline")
            config["model"]["num_frames"] = 6
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            args = ["--config", str(recipe)]
            with patch("train.setup_runtime", return_value=_cpu_runtime()):
                main(args)
                baseline = root / "baseline" / "ckpt_000001.pt"
                config["post_training"] = {"sampling_steps": 4, "guidance_scale": 3.0}
                config["train"].update(output_dir=str(root / "new"), max_steps=2, self_rollout_prob=1.0,
                                       rollout_context_frames=4, df_sampler_match_prob=1.0)
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                with self.assertRaises(SystemExit):
                    main(args)
                for flag in ("--init-from", "--resume"):
                    with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "four-step checkpoint"):
                        main([*args, flag, str(baseline)])
                self.assertFalse((root / "new").exists())

    def test_conditional_euler_weights_can_roll_out_but_cannot_teach_cfg(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            recipe = root / "train.yaml"
            config = _tiny_config(root / "baseline")
            config["model"].update(num_frames=6, action_dropout=0.9)
            model_cfg = DiTConfig.from_mapping(config["model"])
            runtime = _cpu_runtime()

            def train(name, *args):
                config["train"]["output_dir"] = str(root / name)
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                with patch("train.setup_runtime", return_value=runtime):
                    main(["--config", str(recipe), *args])
                return root / name / f"ckpt_{config['train']['max_steps']:06d}.pt"

            # The two-clip fixture needs a successful update on both guidance branches.
            with patch("src.objectives.flow_matching.sample_action_drop_mask", return_value=torch.tensor([True, False]).view(2, 1, 1)):
                baseline = train("baseline")
            self.assertEqual(torch.load(baseline, weights_only=True)["effective_action_dropout"], 0.9)
            cfg_teacher = {"mode": "cfg", "teacher_checkpoint": str(baseline)}
            self.assertIsNotNone(load_velocity_distillation(cfg_teacher, model_cfg, runtime))
            config["distillation"] = {
                "mode": "euler", "teacher_checkpoint": str(baseline),
                "teacher_sampling_steps": 8, "init_from_teacher": False,
            }
            student = train("student")
            saved = torch.load(student, weights_only=True)
            self.assertEqual(saved.pop("effective_action_dropout"), 0.0)
            legacy = root / "legacy.pt"
            torch.save(saved, legacy)
            for path in (student, legacy):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "action_dropout"):
                    load_velocity_distillation({"mode": "cfg", "teacher_checkpoint": str(path)}, model_cfg, runtime)

            del config["distillation"]
            config["train"].update(self_rollout_prob=1.0, rollout_context_frames=4, df_sampler_match_prob=1.0)
            for flag in ("--init-from", "--resume"):
                config["train"]["max_steps"] = 2 if flag == "--resume" else 1
                result = torch.load(train(flag, flag, str(student)), weights_only=True)
                self.assertEqual(distilled_sampling_steps(result["config"]), 4)
                self.assertEqual(result["benchmark"]["protocol"]["sampling_steps"], 4)

    def test_resuming_retires_future_metrics_and_a_partial_tail(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"step": 1}\n{"step": 2}\n{"step": 3}\n{"step":', encoding="utf-8")
            logger = MetricLogger(path.parent, _cpu_runtime(), resume_step=1)
            try:
                logger.log(2, {"train_loss": 0.5})
            finally:
                logger.close()
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records, [{"step": 1}, {"step": 2, "train_loss": 0.5}])

    def test_in_place_resume_leaves_only_the_active_checkpoints_at_top_level(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            config = _tiny_config(output)
            config["train"].update(max_steps=3, save_every=1, log_every=1)
            config["benchmark"]["every"] = 1
            recipe = root / "train.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
                former_weights = (output / "ckpt_000003.pt").read_bytes()
                former_report = (output / "ckpt_000003.benchmark.json").read_bytes()
                config["train"]["max_steps"] = 2
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe), "--resume", str(output / "ckpt_000001.pt")])
            self.assertEqual(sorted(path.name for path in output.glob("ckpt_*.pt")), ["ckpt_000001.pt", "ckpt_000002.pt"])
            archived, = (output / "archived_checkpoints").rglob("ckpt_000003.pt")
            self.assertEqual(archived.read_bytes(), former_weights)
            self.assertEqual(archived.with_suffix(".benchmark.json").read_bytes(), former_report)
            current_best = json.loads((output / "best_benchmark.json").read_text(encoding="utf-8"))
            self.assertLessEqual(current_best["step"], 2)

    def test_new_and_forked_training_leave_existing_run_artifacts_intact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            output.mkdir()
            config = _tiny_config(output)
            recipe = output / "config.yaml"
            manifest = output / "run_manifest.json"
            manifest.write_text('{"schema_version": 1}\n', encoding="utf-8")
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            arguments = ["--config", str(recipe)]
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(arguments)
                original = {path.name: path.read_bytes() for path in output.iterdir()}
                fork_source = root / "fork_source.pt"
                fork_source.write_bytes(original["ckpt_000001.pt"])
                for extra in ([], ["--init-from", str(fork_source)], ["--resume", str(fork_source)]):
                    with self.subTest(extra=extra):
                        with self.assertRaisesRegex(ValueError, "Choose a fresh train.output_dir"):
                            main(arguments + extra)
                        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, original)

    def test_training_failure_releases_log_and_runtime_before_retry(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            output = Path(directory) / "run"
            recipe = output.with_suffix(".yaml")
            recipe.write_text(yaml.safe_dump(_tiny_config(output)), encoding="utf-8")
            runtime = _cpu_runtime()
            events = []
            original_close = MetricLogger.close

            def close(logger):
                original_close(logger)
                self.assertTrue(logger.file.closed)
                events.append("log")

            with (
                patch("train.setup_runtime", return_value=runtime),
                patch("train.cleanup_runtime", side_effect=lambda _: events.append("runtime")),
                patch.object(MetricLogger, "close", close),
                patch("src.training.batch.compute_loss", side_effect=RuntimeError("interrupted forward")),
                self.assertRaisesRegex(RuntimeError, "interrupted forward"),
            ):
                main(["--config", str(recipe)])
            self.assertEqual(events, ["log", "runtime"])
            self.assertFalse(list(output.glob("ckpt_*")))

    def test_new_log_writer_cannot_append_to_another_run(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            writer = MetricLogger(output, _cpu_runtime(), new_run=True)
            try:
                with self.assertRaises(FileExistsError):
                    MetricLogger(output, _cpu_runtime(), new_run=True)
            finally:
                writer.close()

    def test_counterfactual_forward_tokens_are_separate_from_data_throughput(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            config = _tiny_config(output)
            config["train"].update(grad_accum=2, counterfactual_pair_prob=1.0)
            config["benchmark"]["enabled"] = False
            recipe = root / "train.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
            metrics = json.loads((output / "metrics.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(metrics["data_tokens"], 64)
        self.assertEqual(metrics["counterfactual_forward_tokens"], 128)
        self.assertEqual(metrics["student_training_forward_tokens"], 192)
        self.assertEqual(metrics["tokens_per_sec"], metrics["data_tokens_per_sec"])

    def test_sparse_resume_selects_within_the_new_tile_budget(self):
        self._assert_best_is_reset({"spatial_attention": "vsa", "vsa_tile_size": 1}, {"vsa_top_k": 1})

    def test_quantization_change_starts_new_best_selection(self):
        self._assert_best_is_reset({}, {"quantization": "w8a8"})

    def test_legacy_three_block_protocol_upgrade_retains_comparable_best(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output_alias = root / "alias"
            output_alias.symlink_to(root, target_is_directory=True)
            output = root / "original"
            config = _tiny_config(output)
            config["model"]["num_frames"] = 8
            config["train"]["lr"] = 1e-12  # Keep float32 scores tied while completing a positive-LR update.
            config["benchmark"].update(three_block_rollout=True, every=1)
            recipe = root / "train.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
                checkpoint = output / "ckpt_000001.pt"
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                state["benchmark"]["protocol"]["version"] = 3
                torch.save(state, checkpoint)
                sidecar = checkpoint.with_suffix(".benchmark.json")
                report = json.loads(sidecar.read_bytes())
                report["protocol"]["version"] = 3
                sidecar.write_text(json.dumps(report))

                config["train"].update(max_steps=2, output_dir=str(output_alias / "resumed"))
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe), "--resume", str(checkpoint)])
            resumed = torch.load(root / "resumed" / "ckpt_000002.pt", map_location="cpu", weights_only=True)
            self.assertEqual(resumed["benchmark"]["protocol"]["version"], 4)
            inherited = resumed["benchmark"]["best"]
            snapshot = root / "resumed" / inherited["checkpoint"]
            self.assertTrue(snapshot.is_relative_to(root / "resumed" / "inherited_best"))
            self.assertEqual(snapshot.read_bytes(), checkpoint.read_bytes())
            self.assertEqual(inherited["sha256"], hashlib.sha256(snapshot.read_bytes()).hexdigest())

    def test_forked_best_survives_rollback_and_source_filename_reuse(self):
        with TemporaryDirectory() as directory, patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
            root = Path(directory).resolve()
            source, fork = root / "source", root / "fork"
            config = _tiny_config(source)
            config["train"].update(lr=1e-12, save_every=1)
            config["benchmark"]["every"] = 2

            def train(out, steps, resume=None):
                config["train"].update(output_dir=str(out), max_steps=steps)
                recipe = root / "train.yaml"
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe)] + (["--resume", str(resume)] if resume else []))

            train(source, 2)
            original = source / "ckpt_000002.pt"
            weights = original.read_bytes()
            report = original.with_suffix(".benchmark.json").read_bytes()
            train(fork, 3, original)
            best = json.loads((fork / "best_benchmark.json").read_bytes())
            pinned = (fork / best["checkpoint"]).resolve()
            self.assertEqual(best["step"], 2)
            self.assertTrue(pinned.is_relative_to(fork / "inherited_best"))
            self.assertEqual(best["sha256"], hashlib.sha256(weights).hexdigest())

            config["benchmark"]["every"] = 3
            train(source, 3, source / "ckpt_000001.pt")
            self.assertNotEqual(original.read_bytes(), weights)
            self.assertFalse(original.with_suffix(".benchmark.json").exists())
            self.assertEqual(pinned.read_bytes(), weights)
            self.assertEqual(pinned.with_suffix(".benchmark.json").read_bytes(), report)
            train(fork, 4, fork / "ckpt_000003.pt")
            self.assertEqual(json.loads((fork / "best_benchmark.json").read_bytes()), best)
            pinned.write_bytes(weights + b"changed")
            with self.assertRaisesRegex(ValueError, "best checkpoint has changed"):
                train(fork, 5, fork / "ckpt_000003.pt")
            self.assertTrue((fork / "ckpt_000004.pt").is_file())

    def _assert_best_is_reset(self, original_options: dict, resumed_options: dict):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = root / "train.yaml"
            config = _tiny_config(root / "original")
            config["model"].update(original_options)
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
                checkpoint = root / "original" / "ckpt_000001.pt"
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                state["benchmark"]["best"]["value"] = 0.0
                torch.save(state, checkpoint)

                config["model"].update(resumed_options)
                config["train"].update(max_steps=2, output_dir=str(root / "resumed"))
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe), "--resume", str(checkpoint)])
            best = json.loads((root / "resumed" / "best_benchmark.json").read_text(encoding="utf-8"))

        self.assertEqual(best["checkpoint"], "ckpt_000002.pt")
        self.assertGreater(best["value"], 0.0)

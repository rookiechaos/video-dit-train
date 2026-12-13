from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.eval_benchmark import main as evaluate
from src.distillation import inherited_sampler, load_velocity_distillation, supports_cfg_teacher
from src.dmd import build_dmd
from src.model import CausalVideoDiT, DiTConfig
from src.research.common import load_model
from src.runtime import NoOpScaler, RuntimeContext
from train import main


class DistillationProvenanceTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.config = {
            "model": {"num_frames": 6, "in_channels": 1, "spatial_size": 4, "action_dim": 2,
                      "depth": 1, "hidden_dim": 16, "num_heads": 2, "action_dropout": 0.25},
            "data": {"synthetic_samples": 4},
            "train": {"batch_size": 2, "max_steps": 1, "lr": 0.001, "val_batches": 1},
            "benchmark": {"enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2,
                          "sampling_steps": 1},
        }

    def train(self, name, steps, *args, masks=None):
        recipe = self.root / "train.yaml"
        self.config["train"].update(max_steps=steps, output_dir=str(self.root / name))
        recipe.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        def balanced_mask(actions, dropout):
            # Exercise both branches deterministically even in a two-clip smoke run.
            return torch.tensor([dropout > 0, dropout == 1], device=actions.device).view(2, 1, 1)

        with (
            redirect_stdout(StringIO()), patch("train.setup_runtime", return_value=self.runtime),
            patch("src.training_loss.sample_action_drop_mask", side_effect=balanced_mask if masks is None else masks),
        ):
            main(["--config", str(recipe), *args])
        return self.root / name / f"ckpt_{steps:06d}.pt"

    def test_legacy_exact_resume_preserves_metadata_unless_superseded_by_euler(self):
        metadata = {"sampling_steps": None, "guidance_scale": None}
        self.assertIsNone(inherited_sampler({}))
        self.assertEqual(inherited_sampler({"post_training": metadata}), metadata)
        euler = {"mode": "euler", "teacher_checkpoint": "teacher.pt", "teacher_sampling_steps": 8}
        saved = {"post_training": metadata, "distillation": euler}
        self.assertEqual(inherited_sampler(saved), {"sampling_steps": 4, "guidance_scale": None})

    def test_legacy_euler_cannot_claim_an_update_contradicted_by_its_training_state(self):
        teacher = self.train("base", 1)
        self.config["distillation"] = {"mode": "euler", "teacher_checkpoint": str(teacher)}
        with patch("train.torch.nn.utils.clip_grad_norm_", return_value=float("nan")):
            skipped = self.train("skipped", 1)
        self.config["train"]["lr"] = 0.0
        frozen = self.train("frozen", 1)
        self.config["train"].update(lr=0.001, ema_update_every=3)
        pending = self.train("pending", 1)
        self.config["distillation"] = {"mode": "dmd", "teacher_checkpoint": str(teacher)}
        cfg = DiTConfig.from_mapping(self.config["model"])
        for path in (skipped, frozen, pending):
            state = torch.load(path, weights_only=True)
            for field in ("sampler_evidence", "action_branch_counts", "distillation_identity"):
                del state[field]
            torch.save(state, path)
            next_stage = {"mode": "euler", "teacher_checkpoint": path, "teacher_sampling_steps": 4}
            if path == pending:
                with self.assertRaisesRegex(ValueError, "EMA has never been updated"):
                    load_velocity_distillation(next_stage, cfg, self.runtime)
                self.assertIsNotNone(load_velocity_distillation({**next_stage, "teacher_weights": "model"}, cfg, self.runtime))
                del state["ema_updates"], state["ema_initialization"]
                torch.save(state, path)
                with self.assertRaisesRegex(ValueError, "EMA has never been updated"):
                    load_velocity_distillation(next_stage, cfg, self.runtime)
            else:
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "no successful updates"):
                    self.train("dmd", 1, "--init-from", str(path))
                with self.assertRaisesRegex(ValueError, "no successful updates"):
                    load_velocity_distillation({**next_stage, "teacher_weights": "model"}, cfg, self.runtime)
        self.assertFalse((self.root / "dmd").exists())

    def test_corrupt_evidence_cannot_confer_sampler_or_branch_eligibility(self):
        teacher = self.train("base", 1)
        self.config["distillation"] = {"mode": "euler", "teacher_checkpoint": str(teacher)}
        student = self.train("student", 1)
        cfg = DiTConfig.from_mapping(self.config["model"])
        changed = self.root / "changed.pt"
        for field, message in (
            ("distillation_identity", "distillation identity"),
            ("action_branch_counts", "EMA coverage"),
            ("sampler_evidence", "exceed conditional"),
            ("ema_updates", "EMA update history"),
        ):
            with self.subTest(field=field):
                state = torch.load(student, weights_only=True)
                if field == "distillation_identity":
                    del state[field]
                elif field == "action_branch_counts":
                    state[field]["ema"]["null"] += 1
                elif field == "sampler_evidence":
                    state[field]["model_updates"] = 3
                else:
                    state[field] = state["step"] + 1
                torch.save(state, changed)
                with self.assertRaisesRegex(ValueError, message):
                    load_velocity_distillation(
                        {"mode": "euler", "teacher_checkpoint": changed, "teacher_sampling_steps": 4}, cfg, self.runtime,
                    )

    def test_cfg_eligibility_rejects_cold_missing_and_invalid_ema_weights(self):
        teacher = self.train("teacher", 1)
        state = torch.load(teacher, weights_only=True)
        cfg = DiTConfig.from_mapping(self.config["model"])
        self.assertTrue(supports_cfg_teacher(state, cfg))
        ema = state["ema"]
        head = ema["unpatch.weight"]
        for invalid in (
            {"ema": {}}, {"ema_updates": 0, "ema_initialization": "random"},
            {"ema": {**ema, "unpatch.weight": torch.zeros_like(head)}},
            {"ema": {**ema, "unpatch.weight": head.long()}},
            {"ema": {**ema, "unpatch.weight": torch.full_like(head, float("nan"))}},
            {"ema": {**ema, "unpatch.weight": torch.full_like(head, 1e200, dtype=torch.float64)}},
        ):
            candidate = {**state, **invalid}
            self.assertFalse(supports_cfg_teacher(candidate, cfg))
            self.assertTrue(supports_cfg_teacher(candidate, cfg, "model"))

    def test_never_updated_ema_cannot_teach_but_trained_inherited_weights_can(self):
        self.config["train"]["ema_update_every"] = 3
        self.config["benchmark"]["selection_weights"] = "ema"
        early = self.train("teacher", 1)
        model_cfg = DiTConfig.from_mapping(self.config["model"])
        student = CausalVideoDiT(model_cfg)
        options = {"teacher_checkpoint": early}
        state = torch.load(early, weights_only=True)
        self.assertEqual((state["ema_updates"], state["ema_initialization"]), (0, "random"))
        self.assertIsNone(state["benchmark"]["best"])
        self.assertIn("diagnostic_reason", state["benchmark"])
        self.assertTrue(state["model"]["unpatch.weight"].count_nonzero())
        for mode in ("velocity", "cfg", "euler", "dmd"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "EMA.*never been updated"):
                if mode == "dmd":
                    build_dmd({**options, "mode": mode}, student, self.runtime, guidance_scale=None)
                else:
                    load_velocity_distillation({**options, "mode": mode}, model_cfg, self.runtime)
        self.assertIsNotNone(load_velocity_distillation({**options, "teacher_weights": "model"}, model_cfg, self.runtime))
        legacy = self.root / "legacy.pt"
        torch.save({k: v for k, v in state.items() if k not in ("ema_updates", "ema_initialization")}, legacy)
        with self.assertRaisesRegex(ValueError, "never been updated"):
            load_velocity_distillation({"teacher_checkpoint": legacy}, model_cfg, self.runtime)

        cold = self.train("cold", 1, "--init-from", str(early))
        with self.assertRaisesRegex(ValueError, "never been updated"):
            load_velocity_distillation({"teacher_checkpoint": cold}, model_cfg, self.runtime)
        ready = self.train("teacher", 3, "--resume", str(early))
        resumed = self.train("teacher", 4, "--resume", str(ready))
        self.assertEqual(torch.load(resumed, weights_only=True)["ema_updates"], 1)
        warm = self.train("warm", 1, "--init-from", str(resumed))
        inherited = torch.load(warm, weights_only=True)
        self.assertEqual((inherited["ema_updates"], inherited["ema_initialization"]), (0, "ema"))
        self.assertIsNotNone(load_velocity_distillation({"teacher_checkpoint": warm}, model_cfg, self.runtime))

    def test_unchanged_ema_retains_its_own_action_branches_until_the_next_update(self):
        self.config["model"]["action_dropout"] = 0.0
        parent = self.train("original", 1)
        original = torch.load(parent, weights_only=True)["ema"]
        self.config["model"]["action_dropout"] = 0.3
        self.config["train"]["ema_update_every"] = 3
        cfg = DiTConfig.from_mapping(self.config["model"])
        for flag, steps in (("--init-from", 1), ("--resume", 2)):
            with self.subTest(flag=flag):
                child = self.train(flag, steps, flag, str(parent))
                state = torch.load(child, weights_only=True)
                torch.testing.assert_close(state["ema"], original, rtol=0, atol=0)
                self.assertEqual(state["ema_effective_action_dropout"], 0.0)
                self.assertEqual(state["effective_action_dropout"], 0.3)
                options = {"teacher_checkpoint": child, "mode": "cfg"}
                with self.assertRaisesRegex(ValueError, "null-action"):
                    load_velocity_distillation(options, cfg, self.runtime)
                self.assertIsNotNone(load_velocity_distillation({**options, "teacher_weights": "model"}, cfg, self.runtime))
                updated = self.train(flag, 3, "--resume", str(child))
                self.assertIsNotNone(load_velocity_distillation({**options, "teacher_checkpoint": updated}, cfg, self.runtime))

    def test_skipped_update_on_ema_boundary_does_not_qualify_a_teacher(self):
        self.config["train"]["ema_update_every"] = 2
        with patch("train.torch.nn.utils.clip_grad_norm_", side_effect=[1.0, float("nan")]):
            path = self.train("teacher", 2)
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["scheduler"]["last_epoch"], 1)
        self.assertEqual(state["ema_updates"], 0)
        with self.assertRaisesRegex(ValueError, "never been updated"):
            load_velocity_distillation({"teacher_checkpoint": path}, DiTConfig.from_mapping(self.config["model"]), self.runtime)

    def test_skips_and_zero_lr_do_not_turn_an_initializer_into_a_teacher(self):
        cfg = DiTConfig.from_mapping(self.config["model"])
        with patch("train.torch.nn.utils.clip_grad_norm_", return_value=float("nan")):
            skipped = self.train("skipped", 2)
        self.config["train"]["lr"] = 0.0
        frozen = self.train("frozen", 1)
        for path in (skipped, frozen):
            state = torch.load(path, weights_only=True)
            for key in ("model", "ema"):
                self.assertEqual(state["action_branch_counts"][key], {"conditional": 0, "null": 0})
            for mode in ("velocity", "cfg", "euler", "dmd"):
                options = {"mode": mode, "teacher_checkpoint": path, "teacher_weights": "model"}
                with self.subTest(path=path, mode=mode), self.assertRaisesRegex(ValueError, "no successful updates"):
                    if mode == "dmd":
                        build_dmd(options, CausalVideoDiT(cfg), self.runtime, guidance_scale=None)
                    else:
                        load_velocity_distillation(options, cfg, self.runtime)
        # A weight-only export has no counters and can still have a constant output head.
        state["model"]["unpatch.bias"].fill_(0.7)
        torch.save({"config": state["config"], "ema": state["model"]}, frozen)
        with self.assertRaisesRegex(ValueError, "zero output projection"):
            load_velocity_distillation({"teacher_checkpoint": frozen}, cfg, self.runtime)

    def test_branch_counts_follow_actual_successful_clips_and_ema_lag(self):
        cfg = DiTConfig.from_mapping(self.config["model"])
        self.config["train"].update(grad_accum=2, ema_update_every=2, save_every=1)
        keep = torch.zeros(2, 1, 1, dtype=torch.bool)
        drop = ~keep
        masks = [drop, drop, keep, keep, keep, drop, keep, keep]
        with patch("train.torch.nn.utils.clip_grad_norm_", side_effect=[float("nan"), 1.0, 1.0, 1.0]):
            last = self.train("coverage", 4, masks=masks)
        second, third = [last.with_name(f"ckpt_{step:06d}.pt") for step in (2, 3)]
        counts = torch.load(third, weights_only=True)["action_branch_counts"]
        self.assertEqual(counts["model"], {"conditional": 6, "null": 2})
        self.assertEqual(counts["ema"], {"conditional": 4, "null": 0})
        for path in (second, third):
            options = {"teacher_checkpoint": path, "mode": "cfg"}
            with self.assertRaisesRegex(ValueError, "no null-action clips"):
                load_velocity_distillation(options, cfg, self.runtime)
            with self.assertRaisesRegex(ValueError, "no null-action clips"):
                build_dmd({**options, "mode": "dmd"}, CausalVideoDiT(cfg), self.runtime, guidance_scale=2.0)
            self.assertIsNotNone(load_velocity_distillation({**options, "guidance_scale": 1.0}, cfg, self.runtime))
        self.assertIsNotNone(load_velocity_distillation({**options, "teacher_weights": "model"}, cfg, self.runtime))
        self.assertIsNotNone(load_velocity_distillation({**options, "teacher_checkpoint": last}, cfg, self.runtime))
        inherited = self.train("new", 1, "--init-from", str(third), masks=[keep, keep])
        inherited_counts = torch.load(inherited, weights_only=True)["action_branch_counts"]
        self.assertEqual(inherited_counts["model"], {"conditional": 10, "null": 2})
        self.assertEqual(inherited_counts["ema"], counts["ema"])

    def test_null_only_observations_and_corrupt_counts_cannot_claim_conditional_training(self):
        cfg = DiTConfig.from_mapping(self.config["model"])
        path = self.train("null", 1, masks=[torch.ones(2, 1, 1, dtype=torch.bool)])
        options = {"mode": "cfg", "teacher_checkpoint": path}
        with self.assertRaisesRegex(ValueError, "no conditional clips"):
            load_velocity_distillation(options, cfg, self.runtime)
        self.assertIsNotNone(load_velocity_distillation({**options, "guidance_scale": 0.0}, cfg, self.runtime))
        state = torch.load(path, weights_only=True)
        for value in (True, -1, 0.5, None):
            state["action_branch_counts"]["ema"]["conditional"] = value
            torch.save(state, path)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "action_branch_counts"):
                load_velocity_distillation(options, cfg, self.runtime)

    def test_new_sampler_cannot_claim_training_from_a_previous_sampler(self):
        baseline = self.train("flow", 1)
        cfg = DiTConfig.from_mapping(self.config["model"])
        self.config["distillation"] = {"mode": "cfg", "teacher_checkpoint": str(baseline)}
        self.config["train"]["ema_update_every"] = 3
        child = self.train("cfg", 2, "--resume", str(baseline))
        student = {"mode": "euler", "teacher_checkpoint": child}
        with self.assertRaisesRegex(ValueError, "no successful updates"):
            load_velocity_distillation(student, cfg, self.runtime)
        self.assertIsNotNone(load_velocity_distillation({**student, "teacher_weights": "model"}, cfg, self.runtime))

    def test_unearned_euler_sampler_cannot_be_inherited_or_enter_dmd(self):
        teacher = self.train("teacher", 1)
        euler = {"mode": "euler", "teacher_checkpoint": str(teacher), "teacher_sampling_steps": 8}
        self.config["distillation"] = euler
        with patch("train.torch.nn.utils.clip_grad_norm_", return_value=float("nan")):
            skipped = self.train("skipped", 1)
        self.config["train"]["lr"] = 0.0
        frozen = self.train("frozen", 1)
        self.config["train"]["lr"] = 0.001
        for path in (skipped, frozen):
            state = torch.load(path, weights_only=True)
            self.assertIsNone(state["benchmark"]["best"])
            self.assertEqual(state["sampler_evidence"], {
                "sampling_steps": 4, "guidance_scale": None, "legacy": False,
                "model_updates": 0, "ema_updates": 0,
            })
            # Even nonzero action coverage cannot substitute for a qualifying distillation step.
            state["action_branch_counts"] = torch.load(teacher, weights_only=True)["action_branch_counts"]
            torch.save(state, path)
            self.config["distillation"] = {"mode": "dmd", "teacher_checkpoint": str(teacher)}
            with self.assertRaisesRegex(ValueError, "no successful updates.*distilled sampler"):
                self.train("dmd", 1, "--init-from", str(path))
            del self.config["distillation"]
            for flag in ("--init-from", "--resume"):
                with self.assertRaisesRegex(ValueError, "no successful updates.*distilled sampler"):
                    self.train("ordinary", 2, flag, str(path))

        self.config["distillation"] = euler
        resumed = self.train("recovered", 2, "--resume", str(skipped))
        self.assertEqual(torch.load(resumed, weights_only=True)["sampler_evidence"]["model_updates"], 1)
        self.config["distillation"] = {"mode": "dmd", "teacher_checkpoint": str(teacher)}
        generator = self.train("dmd", 1, "--init-from", str(resumed))
        self.assertEqual(torch.load(generator, weights_only=True)["sampler_evidence"]["model_updates"], 1)

    def test_euler_ema_cannot_claim_sampler_until_updated(self):
        teacher = self.train("teacher", 1)
        self.config["distillation"] = {"mode": "euler", "teacher_checkpoint": str(teacher)}
        self.config["train"]["ema_update_every"] = 3
        self.config["benchmark"]["selection_weights"] = "ema"
        early = self.train("early", 1)
        state = torch.load(early, weights_only=True)
        torch.testing.assert_close(state["ema"], torch.load(teacher, weights_only=True)["ema"], rtol=0, atol=0)
        self.assertIsNone(state["benchmark"]["best"])
        self.assertIn("distilled sampler", state["benchmark"]["diagnostic_reason"])
        self.assertEqual(state["sampler_evidence"]["model_updates"], 1)
        self.assertEqual(state["sampler_evidence"]["ema_updates"], 0)
        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            redirect_stdout(StringIO()), redirect_stderr(StringIO()),
        ):
            evaluate(["--checkpoint", str(early), "--check"])
            evaluate(["--checkpoint", str(early), "--weights", "model"])
            with self.assertRaises(SystemExit):
                evaluate(["--checkpoint", str(early), "--weights", "ema"])
        ready = self.train("ready", 3, "--resume", str(early))
        state = torch.load(ready, weights_only=True)
        self.assertEqual(state["benchmark"]["best"]["step"], 3)
        self.assertEqual(state["sampler_evidence"]["ema_updates"], 3)
        # Post-training copies the existing qualification only once EMA sees the trained model.
        del self.config["distillation"]
        child = self.train("child", 1, "--init-from", str(early))
        self.assertIsNone(torch.load(child, weights_only=True)["benchmark"]["best"])
        synced = self.train("child", 3, "--resume", str(child))
        policy = torch.load(synced, weights_only=True)["sampler_evidence"]
        self.assertEqual((policy["model_updates"], policy["ema_updates"]), (1, 1))

    def test_cfg_history_and_fresh_scores_require_observed_branches(self):
        self.config["benchmark"].update(guidance_mode="cfg", guidance_scale=3.0, selection_weights="ema")
        keep = torch.zeros(2, 1, 1, dtype=torch.bool)
        path = self.train("no_null", 1, masks=[keep])
        state = torch.load(path, weights_only=True)
        self.assertIsNone(state["benchmark"]["best"])
        self.assertIn("no null-action clips", state["benchmark"]["diagnostic_reason"])
        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            redirect_stdout(StringIO()), redirect_stderr(StringIO()),
        ):
            evaluate(["--checkpoint", str(path), "--check"])
            evaluate(["--checkpoint", str(path), "--guidance-scale", "1"])
            for key in ("model", "ema"):
                with self.assertRaises(SystemExit):
                    evaluate(["--checkpoint", str(path), "--weights", key])
        ready = self.train("ready", 2, "--resume", str(path), masks=[~keep])
        self.assertEqual(torch.load(ready, weights_only=True)["benchmark"]["best"]["step"], 2)
        self.config["train"].update(df_sampler_match_prob=1.0, generated_history_prob=1.0)
        with self.assertRaisesRegex(ValueError, "updated EMA"):
            self.train("cold_history", 1)
        with self.assertRaisesRegex(ValueError, "no null-action clips"):
            self.train("bad_history", 1, "--init-from", str(path))
        self.assertFalse((self.root / "cold_history").exists())
        self.assertFalse((self.root / "bad_history").exists())
        self.train("good_history", 1, "--init-from", str(ready))

    def test_single_branch_guidance_for_training_and_offline_evaluation(self):
        self.config["model"]["action_dropout"] = 1.0
        with self.assertRaisesRegex(ValueError, "conditional branch"):
            self.train("wrong_branch", 1)
        self.config["benchmark"].update(guidance_mode="cfg", guidance_scale=0.0)
        path = self.train("unconditional", 2)
        args = ["--checkpoint", str(path)]
        with patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime), redirect_stderr(StringIO()):
            output = StringIO()
            with redirect_stdout(output):
                evaluate([*args, "--guidance-scale", "0"])
            self.assertEqual(json.loads(output.getvalue())["metrics"]["benchmark_action_gap"], 0.0)
            for override in (["--guidance-mode", "conditional"], ["--guidance-scale", "1"], ["--guidance-scale", "2"]):
                with self.subTest(override=override), self.assertRaises(SystemExit), redirect_stdout(StringIO()):
                    evaluate([*args, *override])
        cfg = DiTConfig.from_mapping(self.config["model"])
        options = {"teacher_checkpoint": path}
        self.assertIsNotNone(load_velocity_distillation({**options, "mode": "cfg", "guidance_scale": 0.0}, cfg, self.runtime))
        self.assertIsNotNone(build_dmd({**options, "mode": "dmd"}, CausalVideoDiT(cfg), self.runtime, guidance_scale=0.0))
        with self.assertRaisesRegex(ValueError, "dropped every action"):
            load_velocity_distillation({**options, "mode": "cfg", "guidance_scale": 1.0}, cfg, self.runtime)
        self.config["model"]["action_dropout"] = 0.0
        self.config["benchmark"]["guidance_scale"] = 1.0
        path = self.train("conditional", 1)
        self.assertIsNotNone(load_velocity_distillation(
            {"teacher_checkpoint": path, "mode": "cfg", "guidance_scale": 1.0}, cfg, self.runtime,
        ))

    def test_active_cfg_beats_stale_sampler_metadata_on_both_load_paths(self):
        teacher = self.train("teacher", 1)
        self.config["distillation"] = {"mode": "cfg", "teacher_checkpoint": str(teacher), "guidance_scale": 2.5}
        student = self.train("student", 2, "--resume", str(teacher))
        state = torch.load(student, weights_only=True)
        # Older training YAML could carry unrelated four-step metadata through CFG training.
        state["config"]["post_training"] = {"sampling_steps": 4, "guidance_scale": 7.0}
        torch.save(state, student)
        expected = {"sampling_steps": None, "guidance_scale": 2.5}
        self.assertEqual(inherited_sampler(state["config"]), expected)
        del self.config["distillation"]
        for flag in ("--init-from", "--resume"):
            with self.subTest(flag=flag):
                output = self.train(flag, 3 if flag == "--resume" else 1, flag, str(student))
                saved = torch.load(output, weights_only=True)
                self.assertEqual(saved["config"]["post_training"], expected)
                self.assertEqual(saved["benchmark"]["protocol"]["sampling_steps"], 1)

    def test_effective_dropout_protects_all_cfg_consumers_and_preserves_legacy_replay(self):
        self.config["benchmark"].update(guidance_mode="cfg", guidance_scale=2.0)
        self.config["model"]["action_dropout"] = 0.0
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            self.train("conditional", 1)
        self.assertFalse((self.root / "conditional").exists())
        self.config["model"]["action_dropout"] = 0.25
        checkpoint = self.train("teacher", 1)
        state = torch.load(checkpoint, weights_only=True)
        state["effective_action_dropout"] = 0.0
        torch.save(state, checkpoint)
        model_cfg = DiTConfig.from_mapping(state["config"]["model"])
        teacher = {"teacher_checkpoint": str(checkpoint)}
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            load_velocity_distillation({**teacher, "mode": "cfg"}, model_cfg, self.runtime)
        with self.assertRaisesRegex(ValueError, "null-action"):
            load_model(checkpoint, require_cfg=True)
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            build_dmd({**teacher, "mode": "dmd"}, CausalVideoDiT(model_cfg), self.runtime, guidance_scale=2.0)
        args = ["--checkpoint", str(checkpoint)]
        stderr = StringIO()
        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            redirect_stdout(StringIO()), redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit):
                evaluate(args)
            self.assertIn("action dropout", stderr.getvalue())
            evaluate([*args, "--guidance-scale", "1"])
            evaluate([*args, "--check"])

    def test_resume_pins_teacher_content_weights_and_sampler_across_relocation(self):
        teacher = self.train("teacher", 1)
        original = teacher.read_bytes()
        replacement = torch.load(teacher, weights_only=True)
        replacement["ema"]["unpatch.bias"].add_(1)
        for mode in ("velocity", "cfg", "euler"):
            with self.subTest(mode=mode):
                recipe = {"mode": mode, "teacher_checkpoint": str(teacher)}
                self.config["distillation"] = recipe
                student = self.train(mode, 1)
                saved = torch.load(student, weights_only=True)
                identity = saved["distillation_identity"]
                self.assertEqual(identity["teacher_sha256"], hashlib.sha256(original).hexdigest())
                self.assertEqual(identity["teacher_weights"], "ema")
                self.assertEqual(identity["mode"], mode)
                metrics = student.parent / "metrics.jsonl"
                before = metrics.read_bytes()
                torch.save(replacement, teacher)
                with self.assertRaisesRegex(ValueError, "same teacher"):
                    self.train(mode, 2, "--resume", str(student))
                self.assertEqual(metrics.read_bytes(), before)
                teacher.write_bytes(original)
                changes = [{"teacher_weights": "model"}]
                if mode == "cfg":
                    changes.append({"guidance_scale": 2.5})
                if mode == "euler":
                    changes.append({"teacher_sampling_steps": 4})
                for change in changes:
                    self.config["distillation"] = {**recipe, **change}
                    with self.assertRaisesRegex(ValueError, "same teacher"):
                        self.train(mode, 2, "--resume", str(student))

                teacher = teacher.rename(self.root / f"{mode}_relocated.pt")
                self.config["distillation"] = {**recipe, "teacher_checkpoint": str(teacher)}
                resumed = self.train(mode, 2, "--resume", str(student))
                self.assertEqual(torch.load(resumed, weights_only=True)["distillation_identity"], identity)

    def test_inconsistent_euler_metadata_cannot_relabel_a_student_or_its_teacher_role(self):
        path = self.train("teacher", 1)
        self.config["distillation"] = {"mode": "euler", "teacher_checkpoint": str(path), "teacher_sampling_steps": 8}
        student = self.train("student", 1)
        state = torch.load(student, weights_only=True)
        state["config"]["distillation"]["teacher_sampling_steps"] = 4
        torch.save(state, student)
        del self.config["distillation"]
        for flag in ("--resume", "--init-from"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "distillation identity"):
                self.train("fork", 2, flag, str(student))
        with self.assertRaisesRegex(ValueError, "distillation identity"):
            load_model(student)
        error = StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            evaluate(["--checkpoint", str(student)])
        self.assertIn("distillation identity", error.getvalue())
        with self.assertRaisesRegex(ValueError, "distillation identity"):
            load_velocity_distillation(
                {"mode": "euler", "teacher_checkpoint": student, "teacher_sampling_steps": 2},
                DiTConfig.from_mapping(self.config["model"]), self.runtime,
            )

    def test_teacher_requires_trained_finite_weights_and_the_requested_action_branches(self):
        path = self.train("teacher", 1)
        state = torch.load(path, weights_only=True)
        config = DiTConfig.from_mapping(state["config"]["model"])
        student = CausalVideoDiT(config)

        def load(mode, *, student_cfg=config):
            teacher = {"mode": mode, "teacher_checkpoint": path}
            if mode == "dmd":
                return build_dmd(teacher, student, self.runtime, guidance_scale=None)
            return load_velocity_distillation(teacher, student_cfg, self.runtime)

        invalid_weights = {**state["ema"], "unpatch.bias": torch.full_like(state["ema"]["unpatch.bias"], float("nan"))}
        incompatible = {**state["ema"], "unpatch.bias": state["ema"]["unpatch.bias"].long()}
        for invalid, message in (
            ({"step": 0}, "positive training step"),
            ({"effective_action_dropout": 1.0}, "dropped every action"),
            ({"ema": invalid_weights}, "Nonfinite"),
            ({"ema": incompatible}, "floating-point"),
        ):
            torch.save({**state, **invalid}, path)
            for mode in ("velocity", "cfg", "euler", "dmd"):
                with self.subTest(mode=mode, message=message), self.assertRaisesRegex(ValueError, message):
                    load(mode)

        torch.save({**state, "effective_action_dropout": 0.0}, path)
        with self.assertRaisesRegex(ValueError, "student model.action_dropout to 0"):
            load("velocity")
        self.assertIsNotNone(load("velocity", student_cfg=replace(config, action_dropout=0.0)))
        self.assertIsNotNone(load("euler"))
        with patch("src.distillation.torch.load", wraps=torch.load) as reads:
            self.assertIsNotNone(load("dmd"))
            self.assertEqual(reads.call_count, 1)
        for policy in ({"guidance_scale": 2.5}, {"sampling_steps": 4}):
            relabeled = {**state, "config": {**state["config"], "post_training": policy}}
            torch.save(relabeled, path)
            with self.assertRaisesRegex(ValueError, "sampler_evidence"):
                load("velocity", student_cfg=replace(config, action_dropout=0.0))
            del relabeled["sampler_evidence"]
            torch.save(relabeled, path)
            with self.assertRaisesRegex(ValueError, "standard flow teacher"):
                load("velocity", student_cfg=replace(config, action_dropout=0.0))

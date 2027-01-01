from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
import yaml

from scripts.eval_benchmark import main as evaluate
from src.runtime import NoOpScaler, RuntimeContext
from src.training_resume import exact_schedule_steps, optimization_state_sha256
from train import compute_loss, main


_REPLAY_FIELDS = (
    "model", "ema", "ema_updates", "ema_initialization", "action_branch_counts", "sampler_evidence",
    "optimizer", "scheduler", "exact_training",
)


def _cpu_runtime(*, seed, **_options) -> RuntimeContext:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return RuntimeContext(
        device=torch.device("cpu"), device_type="cpu", dtype=torch.float32, scaler=NoOpScaler(),
        is_dist=False, dist_strategy="none", rank=0, local_rank=0, world_size=1,
    )


class ExactTrainingResumeTest(TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.recipe = self.root / "train.yaml"
        self.config = {
            "model": {
                "in_channels": 1, "action_dim": 2, "spatial_size": 4, "patch_size": 2, "num_frames": 4,
                "hidden_dim": 16, "depth": 1, "num_heads": 2, "action_dropout": 0.25,
            },
            "data": {"synthetic_samples": 10},
            "train": {
                "resume_mode": "exact", "batch_size": 2, "grad_accum": 2, "max_steps": 4, "warmup_steps": 1,
                "val_batches": 1, "val_every": 1, "save_every": 1, "log_every": 1, "lr": 0.001, "seed": 23,
                "output_dir": str(self.root / "uninterrupted"),
            },
            "benchmark": {
                "enabled": True, "every": 1, "num_samples": 2, "context_frames": 2,
                "prediction_frames": 2, "sampling_steps": 2, "rollout_horizon": 4,
            },
        }

    def run_training(self, *, resume: Path | None = None) -> None:
        self.recipe.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        args = ["--config", str(self.recipe)]
        if resume is not None:
            args.extend(["--resume", str(resume)])
        with patch("train.setup_runtime", side_effect=_cpu_runtime), redirect_stdout(StringIO()):
            main(args)

    def read_checkpoint(self, run: Path, step: int) -> dict:
        return torch.load(run / f"ckpt_{step:06d}.pt", map_location="cpu", weights_only=True)

    def assert_state_equal(self, actual, expected) -> None:
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                self.assert_state_equal(actual[key], value)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(type(actual), type(expected))
            for actual_value, expected_value in zip(actual, expected, strict=True):
                self.assert_state_equal(actual_value, expected_value)
        else:
            self.assertEqual(actual, expected)

    def test_mid_epoch_fork_matches_training_and_preserves_schedule_when_extended(self):
        self.config["train"].update(
            df_sampler_match_prob=1.0,
            generated_history_prob_schedule=[{"step": 1, "probability": 0.0}, {"step": 3, "probability": 1.0}],
        )
        uninterrupted, fork = self.root / "uninterrupted", self.root / "fork"
        samples = []

        def record_training_samples(model, latent, actions, *args, **kwargs):
            if model.training and torch.is_grad_enabled():
                samples.append(actions.detach().clone())
            return compute_loss(model, latent, actions, *args, **kwargs)

        with patch("src.training.batch.compute_loss", side_effect=record_training_samples):
            self.run_training()
            self.assertEqual(len(samples), 8)
            expected_samples = torch.stack(samples[4:])
            samples.clear()

            self.config["train"].update(output_dir=str(fork), max_steps=5)
            self.run_training(resume=uninterrupted / "ckpt_000002.pt")
            self.assertEqual(len(samples), 6)
            torch.testing.assert_close(torch.stack(samples[:4]), expected_samples, rtol=0, atol=0)

        # The fork begins before the fifth and final microbatch of the first epoch.
        for step in (3, 4):
            with self.subTest(step=step):
                expected = self.read_checkpoint(uninterrupted, step)
                actual = self.read_checkpoint(fork, step)
                for key in _REPLAY_FIELDS:
                    self.assert_state_equal(actual[key], expected[key])
                filename = f"ckpt_{step:06d}.benchmark.json"
                actual_report = json.loads((fork / filename).read_text(encoding="utf-8"))
                expected_report = json.loads((uninterrupted / filename).read_text(encoding="utf-8"))
                self.assertEqual(actual_report, expected_report)
        extended = self.read_checkpoint(fork, 5)
        self.assertEqual(extended["exact_training"]["schedule_steps"], 4)
        original_final_lr = self.read_checkpoint(uninterrupted, 4)["scheduler"]["_last_lr"]
        self.assertEqual(extended["scheduler"]["_last_lr"], original_final_lr)

    def test_exact_fork_preserves_scheduled_compression_stratification_and_ema_replay(self):
        self.config["model"].update(spatial_attention="vsa", vsa_tile_size=1, vsa_top_k=1, quantization="w8a8")
        self.config["train"].update(
            max_steps=3, df_sampler_match_prob=1.0, euler_step_sampling="stratified",
            ema_half_life_clips=8, ema_update_every=2, qat_start_step=2,
            vsa_top_k_schedule=[{"step": 1, "top_k": None}, {"step": 3, "top_k": 1}],
        )
        self.config["benchmark"].update(selection_weights="ema", selection_metric="benchmark_rollout_generated_mse")
        original, fork = self.root / "uninterrupted", self.root / "fork"
        self.run_training()
        self.config["train"]["output_dir"] = str(fork)
        self.run_training(resume=original / "ckpt_000001.pt")
        records = [json.loads(line) for line in (fork / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["train_vsa_top_k"] for row in records], [4, 1])
        for row in records:
            step = row["step"]
            self.assertEqual(row["train_quantization"], "w8a8")
            self.assertEqual(row["euler_step_counts"], [2, 2])
            expected, actual = self.read_checkpoint(original, step), self.read_checkpoint(fork, step)
            for key in (*_REPLAY_FIELDS, "ema_schedule"):
                self.assert_state_equal(actual[key], expected[key])
            self.assertEqual(actual["benchmark"]["selection"]["weights"], "ema")
            with (
                patch("scripts.eval_benchmark.setup_runtime", return_value=_cpu_runtime(seed=23)),
                redirect_stdout(StringIO()), redirect_stderr(StringIO()),
            ):
                evaluate(["--checkpoint", str(fork / f"ckpt_{step:06d}.pt"), "--check", "--atol", "0", "--rtol", "0"])

    def test_exact_resume_rejects_a_legacy_checkpoint(self):
        self.config["train"].pop("resume_mode")
        self.config["train"]["max_steps"] = 1
        self.run_training()
        checkpoint = self.root / "uninterrupted" / "ckpt_000001.pt"
        self.config["train"].update(resume_mode="exact", output_dir=str(self.root / "fork"), max_steps=2)
        with self.assertRaisesRegex(ValueError, "Exact resume requires a checkpoint created with train.resume_mode: exact"):
            self.run_training(resume=checkpoint)

    def test_exact_resume_rejects_changed_training_settings(self):
        self.config["train"]["max_steps"] = 2
        self.run_training()
        checkpoint = self.root / "uninterrupted" / "ckpt_000001.pt"
        self.config["train"].update(lr=0.01, output_dir=str(self.root / "fork"))
        with self.assertRaisesRegex(ValueError, "Exact resume needs the original training settings"):
            self.run_training(resume=checkpoint)

    def test_exact_resume_rejects_changed_runtime_and_blob_trajectories_without_a_benchmark(self):
        self.config["train"]["max_steps"] = 2
        self.config["benchmark"]["enabled"] = False
        self.run_training()
        checkpoint = self.root / "uninterrupted" / "ckpt_000001.pt"
        fork = self.root / "fork"
        self.config["train"]["output_dir"] = str(fork)
        with patch("src.data._SYNTHETIC_TRAIN_SEED_START", 1001), self.assertRaisesRegex(ValueError, "synthetic"):
            self.run_training(resume=checkpoint)
        with (
            patch("src.training_resume.torch.get_num_threads", return_value=torch.get_num_threads() + 1),
            self.assertRaisesRegex(ValueError, "runtime settings"),
        ):
            self.run_training(resume=checkpoint)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        with self.assertRaisesRegex(ValueError, "runtime settings"):
            self.run_training(resume=checkpoint)
        self.assertFalse(fork.exists())

    def test_exact_resume_requires_complete_teacher_ema_and_fp16_state(self):
        self.config["train"].update(max_steps=2, ema_half_life_clips=8, ema_update_every=2)
        self.run_training()
        fork = self.root / "fork"
        self.config["train"]["output_dir"] = str(fork)
        for field, message in (
            ("ema", "EMA weights"), ("ema_schedule", "EMA schedule"), ("scaler", "gradient scaler"),
            ("action_branch_counts", "action_branch_counts"), ("ema_updates", "ema_updates"),
            ("ema_initialization", "ema_initialization"), ("sampler_evidence", "sampler_evidence"),
        ):
            with self.subTest(field=field):
                saved = self.read_checkpoint(self.root / "uninterrupted", 1)
                if field == "scaler":
                    saved["exact_training"]["identity"].update(device="cuda", dtype="torch.float16")
                del saved[field]
                checkpoint = self.root / f"without_{field}.pt"
                torch.save(saved, checkpoint)
                with self.assertRaisesRegex(ValueError, message):
                    self.run_training(resume=checkpoint)
                self.assertFalse(fork.exists())

    def test_exact_resume_rejects_partial_optimizer_and_scheduler_before_writing(self):
        self.config["train"]["max_steps"] = 3
        self.run_training()
        original, fork = self.root / "uninterrupted", self.root / "fork"
        self.config["train"]["output_dir"] = str(fork)
        checkpoint = self.root / "damaged.pt"
        for field in ("parameter", "exp_avg_sq", "step", "counter", "last_epoch", "optimization_sha256"):
            with self.subTest(field=field):
                saved = self.read_checkpoint(original, 2)
                group = saved["optimizer"]["param_groups"][0]
                key = group["params"][group["param_names"].index("unpatch.weight")]
                entries = saved["optimizer"]["state"]
                if field == "parameter":
                    del entries[key]
                elif field == "counter":
                    entries[key]["step"].add_(1)
                elif field == "last_epoch":
                    del saved["scheduler"][field]
                elif field == "optimization_sha256":
                    del saved["exact_training"][field]
                else:
                    del entries[key][field]
                torch.save(saved, checkpoint)
                with self.assertRaisesRegex(ValueError, "optimizer and scheduler"):
                    self.run_training(resume=checkpoint)
                self.assertFalse(fork.exists())

    def test_exact_resume_accepts_skipped_updates_and_binds_the_dmd_optimizer(self):
        self.config["train"]["max_steps"] = 2
        self.config["benchmark"]["enabled"] = False
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"))):
            self.run_training()
        original, fork = self.root / "uninterrupted", self.root / "fork"
        self.assertFalse(self.read_checkpoint(original, 1)["optimizer"]["state"])
        self.config["train"]["output_dir"] = str(fork)
        self.run_training(resume=original / "ckpt_000001.pt")
        resumed = self.read_checkpoint(fork, 2)
        self.assertEqual(resumed["scheduler"]["last_epoch"], 1)
        # A fake-score update can succeed while the corresponding student step is skipped.
        saved = self.read_checkpoint(original, 1)
        saved["dmd"] = {"optimizer": resumed["optimizer"]}
        saved["exact_training"]["optimization_sha256"] = optimization_state_sha256(saved)
        self.assertEqual(exact_schedule_steps(saved, 4), 2)
        saved["dmd"]["optimizer"]["state"].popitem()
        with self.assertRaisesRegex(ValueError, "optimizer and scheduler"):
            exact_schedule_steps(saved, 4)

    def test_v2_exact_resume_checks_required_fields_and_upgrades(self):
        self.config["train"]["max_steps"] = 2
        self.run_training()
        original, fork = self.root / "uninterrupted", self.root / "fork"
        saved = self.read_checkpoint(original, 1)
        del saved["exact_training"]["optimization_sha256"], saved["sampler_evidence"]
        saved["exact_training"]["version"] = 2
        legacy = self.root / "legacy.pt"
        torch.save(saved, legacy)
        self.config["train"]["output_dir"] = str(fork)
        self.run_training(resume=legacy)
        actual, expected = self.read_checkpoint(fork, 2), self.read_checkpoint(original, 2)
        for field in ("model", "ema", "optimizer", "scheduler", "exact_training", "action_branch_counts"):
            self.assert_state_equal(actual[field], expected[field])
        for field in ("optimizer", "scheduler"):
            with self.subTest(field=field):
                damaged = torch.load(legacy, map_location="cpu", weights_only=True)
                if field == "optimizer":
                    damaged["optimizer"]["state"].popitem()
                else:
                    del damaged["scheduler"]["last_epoch"]
                with self.assertRaisesRegex(ValueError, "optimizer and scheduler"):
                    exact_schedule_steps(damaged, 4)

    def test_legacy_exact_identity_is_checked_and_upgraded(self):
        self.config["train"]["max_steps"] = 2
        self.run_training()
        original, fork = self.root / "uninterrupted", self.root / "fork"
        saved = self.read_checkpoint(original, 1)
        exact = saved["exact_training"]
        del exact["identity"]["runtime"], exact["identity"]["synthetic"]
        legacy = self.root / "legacy.pt"
        self.config["train"]["output_dir"] = str(fork)
        torch.save(saved, legacy)
        with self.assertRaisesRegex(ValueError, "runtime settings"):
            self.run_training(resume=legacy)
        exact["version"] = 1
        del exact["optimization_sha256"]
        del saved["ema_updates"], saved["ema_initialization"], saved["action_branch_counts"], saved["sampler_evidence"]
        torch.save(saved, legacy)
        self.run_training(resume=legacy)
        actual, expected = self.read_checkpoint(fork, 2), self.read_checkpoint(original, 2)
        self.assertEqual(actual["exact_training"]["version"], 3)
        for field in ("model", "ema", "optimizer", "scheduler", "exact_training"):
            self.assert_state_equal(actual[field], expected[field])

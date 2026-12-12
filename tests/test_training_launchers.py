import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import yaml

from scripts.compare_self_rollout import _build_config
from scripts.pusht_baseline import ROOT, _train
from src.checkpoint import archive_resume_tail
from src.history_training import generated_history_enabled


class SelfRolloutComparisonConfigTest(TestCase):
    def test_inherited_history_schedule_does_not_change_the_comparison_arms(self):
        train = {
            "generated_history_prob_schedule": [{"step": 1, "probability": 1.0}],
            "generated_history_frames": 2,
            "self_rollout_frames": 2,
            "self_rollout_blocks": 3,
            "seed": 42,
        }
        source = {
            "model": {"num_frames": 16},
            "data": {"synthetic_samples": 8},
            "train": train,
        }
        with TemporaryDirectory() as directory:
            recipe = Path(directory) / "template.yaml"
            recipe.write_text(yaml.safe_dump(source), encoding="utf-8")
            for template in (None, recipe):
                with self.subTest(template=template):
                    args = argparse.Namespace(config=template, steps=1, num_samples=2, rollout_horizon=4)
                    configured = _build_config(source, args)["train"]
                    self.assertFalse(generated_history_enabled(configured))
                    self.assertTrue(generated_history_enabled({**configured, "generated_history_prob": 1.0}))
                    self.assertFalse(generated_history_enabled({**configured, "self_rollout_prob": 1.0}))
                    self.assertIn("generated_history_prob_schedule", train)


class PushTBaselineResumeTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.run_dir = self.root / "baseline"
        self.run_dir.mkdir()
        self.cache_info = {"cache_sha256": "original-fingerprint"}
        self.manifest = self.run_dir / "run_manifest.json"
        self.manifest_text = json.dumps({"cache": self.cache_info})
        self.manifest.write_text(self.manifest_text, encoding="utf-8")
        self.recipe = self.root / "config.yaml"
        self.recipe.write_text("train: {}\n", encoding="utf-8")
        self.checkpoint = self.run_dir / "ckpt_000001.pt"
        self.checkpoint.touch()
        self.probe = self.enterContext(patch("scripts.pusht_baseline._probe_cuda", return_value={}))
        self.launch = self.enterContext(patch("scripts.pusht_baseline.subprocess.run"))
        self.enterContext(patch("scripts.pusht_baseline._git", return_value=None))
        self.enterContext(patch("scripts.pusht_baseline.distributions", return_value=()))

    def _archived_checkpoint(self) -> Path:
        later = self.run_dir / "ckpt_000003.pt"
        later.touch()
        archive, _ = archive_resume_tail(
            self.run_dir, self.checkpoint, start_step=1, max_steps=2, best_benchmark=None,
        )
        return archive / later.name

    def _train_from(self, checkpoint, output, cache_info=None):
        _train(
            {"train": {"output_dir": str(output)}}, self.recipe,
            self.cache_info if cache_info is None else cache_info, checkpoint,
        )

    def _assert_launch(self, checkpoint):
        self.launch.assert_called_once_with(
            [sys.executable, "train.py", "--config", str(self.recipe), "--resume", str(checkpoint)],
            cwd=ROOT, check=True,
        )

    def test_existing_baseline_resumes_in_place_without_rewriting_manifest(self):
        self._train_from(self.checkpoint, self.run_dir)
        self._assert_launch(self.checkpoint)
        self.assertEqual(self.manifest.read_text(encoding="utf-8"), self.manifest_text)

    def test_archived_checkpoint_uses_original_cache_identity_and_forks(self):
        archived = self._archived_checkpoint()
        fork = self.root / "fork"
        self._train_from(archived, fork)
        self._assert_launch(archived)
        manifest = json.loads((fork / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["cache"], self.cache_info)
        self.assertEqual(manifest["resume_checkpoint"], str(archived))
        self.assertTrue(archived.is_file())

    def test_archived_checkpoint_rejects_mismatched_cache(self):
        archived = self._archived_checkpoint()
        fork = self.root / "fork"
        with self.assertRaisesRegex(ValueError, "different PushT cache"):
            self._train_from(archived, fork, cache_info={"cache_sha256": "changed"})
        self.probe.assert_not_called()
        self.launch.assert_not_called()
        self.assertFalse(fork.exists())

    def test_archived_checkpoint_cannot_overwrite_active_or_archived_run(self):
        archived = self._archived_checkpoint()
        for output in (self.run_dir, archived.parent):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "fresh train.output_dir"):
                self._train_from(archived, output)
        self.probe.assert_not_called()
        self.launch.assert_not_called()

    def test_unrecognized_archive_does_not_inherit_an_ancestor_manifest(self):
        pending = self.run_dir / "archived_checkpoints" / ".after_000001_pending"
        pending.mkdir(parents=True)
        checkpoint = pending / "ckpt_000003.pt"
        checkpoint.touch()
        with self.assertRaises(FileNotFoundError):
            self._train_from(checkpoint, self.root / "fork")
        self.probe.assert_not_called()
        self.launch.assert_not_called()

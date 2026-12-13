from argparse import Namespace
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from scripts.compare_self_rollout import _compare
from scripts.eval_benchmark import main as evaluate
from scripts.eval_pusht import _run as select
from src.checkpoint_snapshot import snapshot_checkpoint
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from train import main as train


class CheckpointSnapshotTest(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.source = self.root / "ckpt_000001.pt"
        self.output = self.root / "reports"
        self.config = {
            "model": {"in_channels": 1, "spatial_size": 4, "patch_size": 2, "num_frames": 12,
                      "hidden_dim": 16, "depth": 1, "num_heads": 2, "action_dim": 2},
            "train": {"batch_size": 2, "lr": 0.001, "val_batches": 1},
            "data": {"synthetic_samples": 4},
            "benchmark": {"enabled": True, "num_samples": 2, "context_frames": 4,
                          "prediction_frames": 4, "sampling_steps": 4, "rollout_horizon": 4},
        }
        self.runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)

    def save(self, *, step=1, bias=0.0):
        with torch.random.fork_rng(devices=[]):
            weights = CausalVideoDiT(DiTConfig.from_mapping(self.config["model"])).state_dict()
        weights["unpatch.bias"].fill_(bias)
        torch.save({"model": weights, "ema": weights, "config": self.config, "step": step}, self.source)
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def test_replaced_checkpoint_cannot_inherit_a_preflight_result(self):
        self.save()
        expected = self.source.stat()
        self.source.rename(self.root / "old.pt")
        self.save(bias=2.0)
        target = self.root / "snapshot"
        target.mkdir()
        with self.assertRaisesRegex(ValueError, "changed after preflight"):
            snapshot_checkpoint(self.source, target, expected=expected)

    def test_pusht_test_and_video_use_the_validated_snapshot_and_legacy_manifest(self):
        cache = self.root / "cache"
        self.config["data"] = {"data_dir": str(cache)}
        manifest = {
            "schema_version": 1, "splits": {}, "action_normalization": {"fit_split": "train"},
            "vae": {"repo_id": "test", "revision": "a" * 40, "scaling_factor": 1.0},
        }
        for i, split in enumerate(("train", "val", "test")):
            entries = [{"episode_index": 2 * i + j, "frames": 8, "first_frame_index": 0, "last_frame_index": 7}
                       for j in range(2)]
            manifest["splits"][split] = {"episodes": entries, "episode_count": 2}
            if split != "train":
                folder = cache / "episodes" / split
                folder.mkdir(parents=True)
                for episode in entries:
                    index = episode["episode_index"]
                    torch.save({"latent": torch.full((1, 8, 4, 4), float(index)), "action": torch.zeros(8, 2),
                                "episode_index": index, "frame_index": torch.arange(8)}, folder / f"episode_{index:06d}.pt")
        raw = json.dumps(manifest).encode()
        (cache / "cache_manifest.json").write_bytes(raw)
        legacy = self.root / "run_manifest.json"
        legacy.write_text(json.dumps({"cache": {"cache_manifest_sha256": hashlib.sha256(raw).hexdigest()}}))
        digest = self.save()

        def run(command, *, check):
            evaluate(command[2:])
            if command[command.index("--split") + 1] == "val":
                self.source.rename(self.root / "old.pt")
                self.save(step=23, bias=9.0)
                legacy.unlink()

        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            patch("scripts.eval_pusht.subprocess.run", side_effect=run),
            patch("scripts.eval_pusht._export_videos", return_value=[]) as export,
            redirect_stdout(StringIO()),
        ):
            select(Namespace(output_dir=self.output, checkpoint=[self.source], data_dir=cache, weights=None,
                             selection_metric=None, rollout_horizon=None, allow_unverified_splits=False,
                             num_videos=1, decode_batch_size=1))
        selected = json.loads((self.output / "selection.json").read_bytes())["selected"]
        self.assertEqual(selected["checkpoint"], str(self.source))
        self.assertEqual(selected["checkpoint_sha256"], digest)
        for name in (selected["report"], "test.json"):
            report = json.loads((self.output / name).read_bytes())
            self.assertEqual(report["step"], 1)
            self.assertEqual(report["checkpoint_sha256"], digest)
            self.assertTrue(report["training_split_verified"])
        self.assertEqual(export.call_args.args[0]["step"], 1)

    def test_comparison_rejects_an_untrained_ema_before_starting_any_arm(self):
        self.config["post_training"] = {"sampling_steps": 4}
        self.save()
        state = torch.load(self.source, weights_only=True)
        state["action_branch_counts"] = {
            "model": {"conditional": 4, "null": 0}, "ema": {"conditional": 0, "null": 0},
        }
        torch.save(state, self.source)
        with patch("scripts.compare_self_rollout._run") as launch, self.assertRaisesRegex(ValueError, "ema.*no successful"):
            _compare(Namespace(output_dir=self.output, checkpoint=self.source, config=None, num_samples=2,
                               steps=1, rollout_horizon=4, allow_unverified_splits=False))
        launch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_coverage_alone_cannot_qualify_a_zero_projection_for_comparison(self):
        self.config["post_training"] = {"sampling_steps": 4}
        self.save()
        state = torch.load(self.source, weights_only=True)
        state["action_branch_counts"] = {key: {"conditional": 4, "null": 0} for key in ("model", "ema")}
        torch.save(state, self.source)
        with patch("scripts.compare_self_rollout._run") as launch, self.assertRaisesRegex(ValueError, "zero output"):
            _compare(Namespace(output_dir=self.output, checkpoint=self.source, config=None, num_samples=2,
                               steps=1, rollout_horizon=4, allow_unverified_splits=False))
        launch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_comparison_reuses_original_bytes_after_same_step_in_place_rewrite(self):
        self.config["post_training"] = {"sampling_steps": 4}
        digest = self.save()
        inputs = []

        def run(script, *args):
            if script.name == "train.py":
                path = Path(args[args.index("--init-from") + 1])
                inputs.append(hashlib.sha256(path.read_bytes()).hexdigest())
                train(list(args))
                if len(inputs) == 1:
                    self.assertNotEqual(self.save(bias=1.0), digest)
            else:
                evaluate(args)
            return 0.1

        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            patch("train.setup_runtime", return_value=self.runtime),
            patch("scripts.compare_self_rollout._run", side_effect=run),
            redirect_stdout(StringIO()),
        ):
            summary = _compare(Namespace(output_dir=self.output, checkpoint=self.source, config=None, num_samples=2,
                                         steps=1, rollout_horizon=4, allow_unverified_splits=False))
        self.assertEqual(inputs, [digest] * 3)
        report = json.loads(summary.read_bytes())
        self.assertEqual(report["source_checkpoint"], str(self.source))
        self.assertEqual(report["source_sha256"], digest)
        self.assertEqual(report["loader_seed"], report["training_seed"])
        for arm in report["results"].values():
            test_report = json.loads((self.output / arm["test_report"]).read_bytes())
            self.assertEqual(arm["weights_sha256"], test_report["weights_sha256"])

    def test_comparison_rejects_a_changed_training_clip_even_with_an_unchanged_test_protocol(self):
        self.config["post_training"] = {"sampling_steps": 4}
        cache = self.root / "cache"
        self.config["data"] = {"data_dir": str(cache)}
        for split, offset in (("train", 0), ("val", 2), ("test", 4)):
            directory = cache / split
            directory.mkdir(parents=True)
            episodes = cache / "episodes" / split
            episodes.mkdir(parents=True)
            for i in range(2):
                sample = {"latent": torch.full((1, 12, 4, 4), float(offset + i)), "action": torch.zeros(12, 2)}
                torch.save(sample, directory / f"clip_{i}.pt")
                if split != "train":
                    torch.save(sample, episodes / f"episode_{i}.pt")
        self.save()

        def run(script, *args):
            if script.name == "train.py":
                train(list(args))
            else:
                evaluate(args)
                torch.save({"latent": torch.full((1, 12, 4, 4), -1.0), "action": torch.ones(12, 2)},
                           cache / "train" / "clip_0.pt")
            return 0.1

        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            patch("train.setup_runtime", return_value=self.runtime),
            patch("scripts.compare_self_rollout._run", side_effect=run), redirect_stdout(StringIO()),
            self.assertRaisesRegex(ValueError, "training clips changed"),
        ):
            _compare(Namespace(output_dir=self.output, checkpoint=self.source, config=None, num_samples=2,
                               steps=1, rollout_horizon=4, allow_unverified_splits=False))
        self.assertFalse((self.output / "summary.json").exists())

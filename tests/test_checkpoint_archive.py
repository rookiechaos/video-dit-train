import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.checkpoint import archive_resume_tail


class CheckpointArchiveTest(unittest.TestCase):
    def setUp(self):
        staging = TemporaryDirectory()
        self.addCleanup(staging.cleanup)
        self.run = Path(staging.name).resolve()
        self.resume = self.make_checkpoint(2)
        self.best_path = self.run / "best_benchmark.json"
        self.restored_best = {"checkpoint": self.resume.name, "step": 2, "value": 0.4}

    def make_checkpoint(self, step):
        checkpoint = self.run / f"ckpt_{step:06d}.pt"
        checkpoint.write_bytes(f"weights-{step}".encode())
        checkpoint.with_suffix(".benchmark.json").write_text(json.dumps({"step": step}), encoding="utf-8")
        return checkpoint

    def rollback(self, *, out_dir=None, max_steps=3, best=None):
        return archive_resume_tail(
            self.run if out_dir is None else out_dir, self.resume,
            start_step=2, max_steps=max_steps, best_benchmark=best,
        )

    def test_archives_only_the_abandoned_tail_and_restores_active_best(self):
        self.make_checkpoint(1)
        future = self.make_checkpoint(5)
        future_report = future.with_suffix(".benchmark.json")
        orphan = self.run / "ckpt_000004.benchmark.json"
        orphan.write_text("{}", encoding="utf-8")
        old_best = {"checkpoint": future.name, "step": 5, "value": 0.2}
        self.best_path.write_text(json.dumps(old_best), encoding="utf-8")

        archive, best = self.rollback(best=self.restored_best)

        self.assertEqual(archive.parent, self.run / "archived_checkpoints")
        self.assertEqual(sorted(path.name for path in self.run.glob("ckpt_*.pt")), ["ckpt_000001.pt", "ckpt_000002.pt"])
        self.assertTrue(self.resume.with_suffix(".benchmark.json").is_file())
        self.assertEqual((archive / future.name).read_bytes(), b"weights-5")
        self.assertEqual(json.loads((archive / future_report.name).read_text()), {"step": 5})
        self.assertTrue((archive / orphan.name).is_file())
        self.assertFalse(future_report.exists())
        self.assertFalse(orphan.exists())
        self.assertEqual(json.loads((archive / self.best_path.name).read_text()), old_best)
        self.assertEqual(json.loads(self.best_path.read_text()), self.restored_best)
        self.assertEqual(best, self.restored_best)

    def test_fork_or_no_remaining_steps_leaves_current_files(self):
        future = self.make_checkpoint(3)
        self.best_path.write_text('{"step": 3}', encoding="utf-8")
        other_dir = self.run / "another_run"
        other_dir.mkdir()
        other_checkpoint = other_dir / future.name
        other_checkpoint.write_bytes(b"different run")

        self.assertEqual(self.rollback(max_steps=2, best=self.restored_best), (None, self.restored_best))
        self.assertEqual(self.rollback(out_dir=other_dir, best=self.restored_best), (None, self.restored_best))
        self.assertTrue(future.is_file())
        self.assertTrue(future.with_suffix(".benchmark.json").is_file())
        self.assertEqual(other_checkpoint.read_bytes(), b"different run")
        self.assertEqual(self.best_path.read_text(), '{"step": 3}')
        self.assertFalse((self.run / "archived_checkpoints").exists())

    def test_retry_rejoins_an_archived_checkpoint_and_its_sidecar(self):
        future = self.make_checkpoint(3)
        sidecar = future.with_suffix(".benchmark.json")
        rename = Path.rename

        def fail_report(path, target):
            if path == sidecar:
                raise OSError("interrupted sidecar move")
            return rename(path, target)

        with patch.object(Path, "rename", fail_report), self.assertRaisesRegex(OSError, "interrupted sidecar move"):
            self.rollback(best=self.restored_best)
        self.assertFalse(future.exists())
        self.assertTrue(sidecar.is_file())

        archive, best = self.rollback(best=self.restored_best)

        self.assertEqual((archive / future.name).read_bytes(), b"weights-3")
        self.assertEqual(json.loads((archive / sidecar.name).read_text()), {"step": 3})
        self.assertFalse(sidecar.exists())
        self.assertEqual(list(archive.parent.iterdir()), [archive])
        self.assertEqual(best, self.restored_best)

    def test_retry_restores_best_after_archive_was_finalized(self):
        self.make_checkpoint(3)
        with patch("src.checkpoint.write_json", side_effect=OSError("interrupted summary update")):
            with self.assertRaisesRegex(OSError, "interrupted summary update"):
                self.rollback(best=self.restored_best)
        self.assertFalse(self.best_path.exists())

        self.assertEqual(self.rollback(best=self.restored_best), (None, self.restored_best))
        self.assertEqual(json.loads(self.best_path.read_text()), self.restored_best)

    def test_abandoned_checkpoint_cannot_remain_the_active_best(self):
        future = self.make_checkpoint(3)
        stale_best = {"checkpoint": future.name, "step": 3, "value": 0.1}
        self.best_path.write_text(json.dumps(stale_best), encoding="utf-8")

        archive, best = self.rollback(best=stale_best)

        self.assertIsNone(best)
        self.assertFalse(self.best_path.exists())
        self.assertEqual(json.loads((archive / self.best_path.name).read_text()), stale_best)


if __name__ == "__main__":
    unittest.main()

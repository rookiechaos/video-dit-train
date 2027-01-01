"""Protect exact validation on the local launcher's fast path and the full training path."""

from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.train_video import _bound_cache, main
from test_video_ema_selection import VideoEMAFixture


class VideoValidationResumeTest(VideoEMAFixture, TestCase):
    def test_completed_and_extended_runs_enforce_recorded_protocol_and_accept_legacy(self):
        self.enterContext(patch("scripts.train_video.find_spec", return_value=None))
        main(["all", "--resume", *self.args, *self.ema])
        checkpoint = self.root / "dit/ckpt_000002.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        protocol = state["validation"]
        self.assertTrue(protocol["unconditional"])
        self.assertTrue(protocol["shared_clip_time"])
        self.assertEqual(protocol["count"], 2)

        config = self.root / "config.yaml"
        cfg = yaml.safe_load(config.read_text())
        args = ["dit", "--resume", *self.args, *self.ema]
        for steps in (2, 3):
            cfg["train"]["max_steps"] = steps
            config.write_text(yaml.safe_dump(cfg))
            torch.save({**state, "validation": {**protocol, "cases_sha256": "0" * 64}}, checkpoint)
            with self.assertRaises(SystemExit):
                main(args)
            self.assertIn("DiT validation protocol", self.err.getvalue())
            self.err.seek(0)
            self.err.truncate()
            self.assertFalse((self.root / "dit/ckpt_000003.pt").exists())
            torch.save({key: value for key, value in state.items() if key != "validation"}, checkpoint)
            main(args)
        extended = torch.load(self.root / "dit/ckpt_000003.pt", map_location="cpu", weights_only=True)
        self.assertEqual(protocol, extended["validation"])

    def test_pre_checkpoint_cache_binding_rejects_duplicate_yaml_keys(self):
        path = self.root / "dit.yaml"
        path.write_text("data:\n  latent_sha256: first\n  latent_sha256: second\n  video_vae: {}\n")
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            _bound_cache(self.root)

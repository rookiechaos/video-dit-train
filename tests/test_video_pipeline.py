from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
import yaml

from scripts.train_video import main
from src.local_video import write_video
from src.runtime import NoOpScaler, RuntimeContext
from src.training_loss import compute_loss
from src.video_cache import RGBClips, read_latent_manifest


class VideoFlowTest(TestCase):
    def test_each_clip_shares_a_flow_time_independently(self):
        video = torch.zeros(3, 2, 4, 8, 8)
        actions = torch.zeros(3, 4, 1)
        times = []

        def predict(x, t, actions):
            times.append(t)
            return torch.zeros_like(x)

        compute_loss(predict, video, actions, torch.float32, 0, 0,
                     generator=torch.Generator().manual_seed(2), shared_clip_time=True)
        t, = times
        self.assertEqual(t.shape, (3, 4))
        self.assertTrue((t == t[:, :1]).all())
        self.assertEqual(t[:, 0].unique().numel(), 3)
        with self.assertRaisesRegex(ValueError, "shared clip time"):
            compute_loss(predict, video, actions, torch.float32, 0.5, 0.1, shared_clip_time=True)


class ScratchVideoFixture:
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.run = self.root / "source", self.root / "run"
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        for name in ("scripts.train_video.setup_runtime", "train.setup_runtime"):
            self.enterContext(patch(name, return_value=self.rt))
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/local_video.yaml").read_text())
        self.cfg["video"].update(size=32, frames=4, fps=8, max_clips=2)
        self.cfg["vae"].update(channels=8, latent_channels=2, max_steps=2, val_every=1)
        self.cfg["dit"].update(hidden_dim=16, depth=1, num_heads=2)
        self.cfg["train"].update(batch_size=2, warmup_steps=1, max_steps=2, log_every=1, save_every=1, val_every=1)
        self.config = self.root / "config.yaml"
        self.config.write_text(yaml.safe_dump(self.cfg))
        self.args = ["--config", str(self.config), "--run-dir", str(self.run)]
        self.prep = ["--videos", str(self.source)]
        for i in range(5):
            frames = torch.full((3, 8, 32, 48), -0.9 + i * 0.3)
            frames[i % 3, 4:, 4:18] = 1
            write_video(self.source / f"{i}.mp4", frames, fps=8)
        (self.source / "copy.mp4").write_bytes((self.source / "1.mp4").read_bytes())


@skipUnless(find_spec("av"), "Local video integration requires PyAV.")
class ScratchVideoTest(ScratchVideoFixture, TestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("scripts.train_video.find_spec", return_value=None))

    def test_spatial_output_training_and_resume(self):
        self.cfg["dit"]["output_spatial_conv"] = True
        self.config.write_text(yaml.safe_dump(self.cfg))
        main(["all", *self.args, *self.prep])
        checkpoint = self.run / "dit/ckpt_000002.pt"
        state = torch.load(checkpoint, weights_only=True)
        self.assertIs(state["config"]["model"]["output_spatial_conv"], True)
        for key in ("model", "ema"):
            kernel = state[key]["output_spatial_conv.weight"]
            self.assertEqual(kernel.shape, (2, 2, 3, 3))
            self.assertGreater(kernel.abs().sum().item(), 0)
        self.cfg["train"]["max_steps"] = 3
        self.config.write_text(yaml.safe_dump(self.cfg))
        main(["dit", "--resume", *self.args])
        self.assertTrue((checkpoint.parent / "ckpt_000003.pt").is_file())
        del self.cfg["dit"]["output_spatial_conv"]
        self.config.write_text(yaml.safe_dump(self.cfg))
        with self.assertRaises(SystemExit):
            main(["dit", "--resume", *self.args])
        self.assertIn("original VAE, latents and recipe", self.err.getvalue())

    def test_constant_vae_can_resume_into_a_cosine_tail_and_encode(self):
        main(["prepare", *self.args, *self.prep])
        main(["vae", *self.args])
        schedule = {"type": "cosine", "start_step": 2, "end_step": 4, "min_lr": 0.00002}
        self.cfg["vae"].update(max_steps=4, lr_schedule=schedule)
        self.config.write_text(yaml.safe_dump(self.cfg))
        main(["vae", "--resume", *self.args])
        latest = torch.load(self.run / "vae/latest.pt", weights_only=True)
        self.assertEqual(latest["step"], 4)
        self.assertEqual(latest["optimizer"]["param_groups"][0]["lr"], schedule["min_lr"])
        self.assertEqual(latest["best"]["settings"]["lr_schedule"], schedule)
        main(["encode", *self.args])
        self.assertTrue((self.run / "latents/cache_manifest.json").is_file())

    def test_two_stages_with_verified_vae(self):
        main(["all", *self.args, *self.prep])
        raw = json.loads((self.run / "rgb/manifest.json").read_bytes())
        self.assertEqual([len(raw["splits"][s]) for s in ("train", "val", "test")], [3, 1, 1])
        cache = self.run / "latents"
        manifest = read_latent_manifest(cache)
        self.assertEqual(manifest["splits"]["train"]["clip_count"], 6)
        z = torch.stack([torch.load(p, weights_only=True)["latent"] for p in (cache / "train").glob("clip_*.pt")])
        self.assertEqual(z.shape, (6, 2, 2, 4, 4))
        self.assertLess(z.float().mean((0, 2, 3, 4)).abs().max(), 0.001)
        self.assertLess((z.float().std((0, 2, 3, 4), unbiased=False) - 1).abs().max(), 0.001)

        checkpoint = self.run / "dit/ckpt_000002.pt"
        vae = self.run / "vae/best.pt"
        state = torch.load(checkpoint, weights_only=True)
        self.assertNotIn("output_spatial_conv", state["config"]["model"])
        self.assertTrue(state["cache_provenance"]["verified"])
        self.assertEqual(state["action_branch_counts"]["ema"], {"conditional": 0, "null": 4})
        self.assertEqual(state["config"]["data"]["video_vae"], manifest["video_vae"])
        self.assertTrue(list(vae.parent.glob("reconstruction_*.mp4")))
        main(["all", "--resume", *self.args, *self.prep])
        self.cfg["train"]["max_steps"] = 3
        self.config.write_text(yaml.safe_dump(self.cfg))
        main(["dit", "--resume", *self.args])
        self.assertTrue((checkpoint.parent / "ckpt_000003.pt").exists())
    def test_fourfold_compression_is_bound_to_latents_and_decoder(self):
        self.cfg["vae"]["spatial_compression"] = 4
        self.config.write_text(yaml.safe_dump(self.cfg))
        main(["all", *self.args, *self.prep])
        checkpoint = self.run / "dit/ckpt_000002.pt"
        config = torch.load(checkpoint, weights_only=True)["config"]
        self.assertEqual(config["data"]["video_vae"]["spatial_compression"], 4)
        self.assertEqual(config["model"]["spatial_size"], 8)
        legacy = read_latent_manifest(self.run / "latents")
        legacy["video_vae"].pop("spatial_compression")
        with patch("scripts.train_video.read_latent_manifest", return_value=legacy), self.assertRaises(SystemExit):
            main(["dit", "--resume", *self.args])
        self.assertIn("Latents belong to a different VAE", self.err.getvalue())

    def test_stage_boundaries_reject_changed_clips_and_normalization(self):
        main(["prepare", *self.args, *self.prep])
        main(["vae", *self.args])
        main(["encode", *self.args])
        directory = self.run / "latents"
        path = directory / "cache_manifest.json"
        original = path.read_bytes()
        manifest = json.loads(original)
        manifest["video_vae"]["mean"][0] += 1
        path.write_text(json.dumps(manifest))
        with self.assertRaises(SystemExit):
            main(["dit", *self.args])
        self.assertIn("Latent cache changed", self.err.getvalue())
        self.assertFalse((self.run / "dit").exists())
        path.write_bytes(original)
        (directory / "train/clip_000000.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Latent cache changed"):
            read_latent_manifest(directory)
        raw = self.run / "rgb"
        data = RGBClips(raw, "val", json.loads((raw / "manifest.json").read_bytes()))
        torch.save(data[0].bitwise_not(), raw / "val/clip_000000.pt")
        with self.assertRaisesRegex(ValueError, "Cached RGB data changed"):
            data[0]

    def test_resume_after_interruption_before_first_dit_checkpoint(self):
        def interrupt(args):
            dit = self.run / "dit"
            dit.mkdir()
            (dit / "metrics.jsonl").write_text("interrupted")
            raise KeyboardInterrupt

        with patch("scripts.train_video.train_dit", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            main(["all", *self.args, *self.prep])
        # Even before a first checkpoint the existing DiT recipe pins the raw decoder.
        (self.run / "latents").rename(self.root / "evicted")
        with patch("scripts.train_video.fit_vae") as train_vae:
            main(["all", "--resume", *self.args])
            train_vae.assert_not_called()
        prior, = self.run.glob("interrupted_dit_*/metrics.jsonl")
        self.assertEqual(prior.read_text(), "interrupted")
        self.assertTrue((self.run / "dit/ckpt_000002.pt").is_file())

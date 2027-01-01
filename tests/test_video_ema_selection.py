"""Verify VAE EMA selection throughout the local pipeline without a video codec or GPU."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.train_video import main
from src.benchmark_results import weights_sha256
from src.runtime import NoOpScaler, RuntimeContext
from src.video_cache import file_sha256, read_latent_manifest
from src.vae_training import best_vae_path


class VideoEMAFixture:
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        for name in ("scripts.train_video", "train"):
            self.enterContext(patch(f"{name}.setup_runtime", return_value=self.rt))
        self.writer = self.enterContext(patch("scripts.train_video.write_video"))
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/local_video.yaml").read_text())
        cfg["video"].update(size=32, frames=4, fps=8, max_clips=2)
        cfg["vae"].update(channels=8, latent_channels=2, max_steps=2, val_every=1, ema_decays=[0.9, 0.99])
        cfg["dit"].update(hidden_dim=16, depth=1, num_heads=2)
        cfg["train"].update(batch_size=2, warmup_steps=1, max_steps=2, save_every=1, val_every=1)
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))
        self.args = ["--run-dir", str(self.root), "--config", str(config)]
        self.ema = ["--vae-ema", "0.99"]
        rng = torch.Generator().manual_seed(42)
        manifest = {"settings": cfg["video"], "splits": {}}
        for episode, split in enumerate(("train", "val", "test")):
            directory = self.root / "rgb" / split
            directory.mkdir(parents=True)
            hashes = []
            for index in range(2):
                clip = torch.randint(256, (3, 4, 32, 32), dtype=torch.uint8, generator=rng)
                hashes.append(hashlib.sha256(clip.numpy().tobytes()).hexdigest())
                torch.save(clip, directory / f"clip_{index:06d}.pt")
            manifest["splits"][split] = [{"episode_index": episode, "clips": hashes}]
        (self.root / "rgb/manifest.json").write_text(json.dumps(manifest))


class VideoEMASelectionTest(VideoEMAFixture, TestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("scripts.train_video.find_spec", return_value=None))

    def test_relocating_complete_run_preserves_exact_continuation(self):
        main(["all", "--resume", *self.args, *self.ema])
        moved = self.root / "moved"
        for name in ("rgb", "vae", "dit", "latents"):
            copytree(self.root / name, moved / name)
        config = self.root / "config.yaml"
        args = ["dit", "--resume", "--run-dir", str(moved), "--config", str(config), *self.ema]
        checkpoint = moved / "dit/ckpt_000002.pt"
        before = checkpoint.read_bytes()
        with patch("scripts.train_video.train_dit") as trainer:
            main(args)
            trainer.assert_not_called()
        self.assertEqual(checkpoint.read_bytes(), before)
        # Skipping a completed run must still check the original runtime and content.
        state = torch.load(checkpoint, weights_only=True)
        for key in ("inputs_sha256", "device"):
            original = state["exact_training"]["identity"][key]
            state["exact_training"]["identity"][key] = "changed"
            torch.save(state, checkpoint)
            with self.assertRaises(SystemExit):
                main(args)
            self.assertIn("numerical runtime", self.err.getvalue())
            state["exact_training"]["identity"][key] = original
        checkpoint.write_bytes(before)
        clip = moved / "latents/train/clip_000000.pt"
        data = clip.read_bytes()
        clip.write_bytes(data + b"modified")
        with self.assertRaises(SystemExit):
            main(args)
        self.assertIn("Latent cache changed", self.err.getvalue())
        clip.write_bytes(data)

        cfg = yaml.safe_load(config.read_bytes())
        cfg["train"]["max_steps"] = 4
        config.write_text(yaml.safe_dump(cfg))
        main(["dit", "--resume", *self.args, *self.ema])
        main(args)
        reference, relocated = (
            torch.load(run / "dit/ckpt_000004.pt", weights_only=True) for run in (self.root, moved)
        )
        for key in ("model", "ema"):
            torch.testing.assert_close(reference[key], relocated[key], atol=0, rtol=0)
        torch.testing.assert_close(reference["optimizer"]["state"], relocated["optimizer"]["state"], atol=0, rtol=0)
        self.assertEqual(reference["optimizer"]["param_groups"], relocated["optimizer"]["param_groups"])
        self.assertEqual(reference["scheduler"], relocated["scheduler"])
        for key in ("identity", "consumed_batches", "schedule_steps", "python_rng", "optimization_sha256"):
            self.assertEqual(reference["exact_training"][key], relocated["exact_training"][key])
        for key in ("torch_rng", "generators"):
            torch.testing.assert_close(reference["exact_training"][key], relocated["exact_training"][key], atol=0, rtol=0)
        self.assertEqual(relocated["config"]["data"]["data_dir"], str(moved / "latents"))

    def test_local_recipe_rejects_ignored_or_mistyped_settings_before_training(self):
        config = self.root / "config.yaml"
        original = yaml.safe_load(config.read_bytes())
        for section, key, value in (
            ("train", "temporal_delta_weigth", 1), ("train", "shared_clip_time", False),
            ("train", "lr", True), ("dit", "mlp_ratio", True), ("video", "seed", True),
        ):
            cfg = {**original, section: {**original[section], key: value}}
            config.write_text(yaml.safe_dump(cfg))
            with self.subTest(key=key), self.assertRaises(SystemExit):
                main(["all", "--resume", *self.args])
        self.assertFalse((self.root / "vae").exists())

    def test_selection_survives_encoding_and_dit_training(self):
        main(["all", "--resume", *self.args, *self.ema])
        vae = best_vae_path(self.root, 0.99)
        self.assertEqual(self.writer.call_args_list[0].args[0].parent, vae.parent)
        state = torch.load(vae, weights_only=True)
        manifest = read_latent_manifest(self.root / "latents")
        self.assertEqual(manifest["video_vae"]["vae_sha256"], weights_sha256(state["model"]))
        checkpoint = self.root / "dit/ckpt_000002.pt"
        config = torch.load(checkpoint, weights_only=True)["config"]
        self.assertEqual(config["data"]["video_vae"], manifest["video_vae"])
        self.assertEqual(manifest["video_vae"]["ema_decay"], 0.99)
        for other in ([], ["--vae-ema", "0.9"]):
            with self.assertRaises(SystemExit):
                main(["dit", "--resume", *self.args, *other])
        self.assertIn("Latents belong to a different VAE", self.err.getvalue())
        # A matching digest must not authorize a different or missing EMA label.
        metadata = dict(manifest["video_vae"])
        metadata.pop("ema_decay")
        cache = self.root / "latents"
        (cache / "cache_manifest.json").write_text(json.dumps({**manifest, "video_vae": metadata}))
        with self.assertRaisesRegex(ValueError, "Latent cache changed"):
            read_latent_manifest(cache)

    def test_raw_default_and_swapped_or_modified_ema_exports(self):
        main(["vae", *self.args])
        self.assertEqual(self.writer.call_args.args[0].parent, self.root / "vae")
        path = best_vae_path(self.root, 0.99)
        state = torch.load(path, weights_only=True)
        for other in (None, 0.9):
            path.write_bytes(best_vae_path(self.root, other).read_bytes())
            with self.assertRaises(SystemExit):
                main(["encode", *self.args, *self.ema])
        for altered in ({**state, "score": state["score"] + 0.1}, {**state, "ema_start_step": 1}):
            torch.save(altered, path)
            with self.assertRaises(SystemExit):
                main(["encode", *self.args, *self.ema])
        next(iter(state["model"].values())).add_(0.01)
        torch.save(state, path)
        with self.assertRaises(SystemExit):
            main(["encode", *self.args, *self.ema])
        self.assertFalse((self.root / "latents").exists())
        main(["vae", "--resume", *self.args, *self.ema])
        main(["encode", *self.args, *self.ema])

    def test_cache_eviction_cannot_unfreeze_an_existing_dit_decoder(self):
        main(["all", "--resume", *self.args, *self.ema])
        cache = self.root / "latents"
        original = read_latent_manifest(cache)
        cache.rename(self.root / "evicted")
        # The checkpoint is authoritative even if the generated YAML was lost.
        (self.root / "dit.yaml").rename(self.root / "old.yaml")
        files = {p: file_sha256(p) for p in (self.root / "vae").rglob("*.pt")}
        config = self.root / "config.yaml"
        contents = config.read_bytes()
        modified = yaml.safe_load(contents)
        modified["vae"]["max_steps"] = 10
        config.write_text(yaml.safe_dump(modified))
        with patch("scripts.train_video.fit_vae") as train_vae:
            for stage in ("vae", "all"):
                with self.subTest(stage=stage), self.assertRaises(SystemExit):
                    main([stage, "--resume", *self.args, *self.ema])
            self.assertFalse(cache.exists())
            self.assertEqual(files, {p: file_sha256(p) for p in files})
            config.write_bytes(contents)
            with self.assertRaises(SystemExit):
                main(["encode", *self.args, "--vae-ema", "0.9"])
            self.assertFalse(cache.exists())
            with patch("src.data.video_cache._latent_digest", return_value="0" * 64), self.assertRaises(SystemExit):
                main(["all", "--resume", *self.args, *self.ema])
            self.assertFalse(cache.exists())
            main(["all", "--resume", *self.args, *self.ema])
            self.assertEqual(read_latent_manifest(cache), original)
            extended = yaml.safe_load(contents)
            extended["train"]["max_steps"] = 3
            config.write_text(yaml.safe_dump(extended))
            main(["dit", "--resume", *self.args, *self.ema])
            self.assertTrue((self.root / "dit/ckpt_000003.pt").is_file())
            train_vae.assert_not_called()

    def test_invalid_selections_fail_before_training(self):
        for stage, decay in [("prepare", "0.99"), ("sample", "nan"), ("vae", "1"), ("vae", "0"), ("vae", "0.8")]:
            with self.subTest(stage=stage, decay=decay), self.assertRaises(SystemExit):
                main([stage, *self.args, "--vae-ema", decay])
        self.assertFalse((self.root / "vae").exists())

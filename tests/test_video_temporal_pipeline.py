"""Test both time grids with synthetic clips and tiny untrained CPU models."""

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

from scripts.eval_benchmark import main as evaluate
from scripts.train_video import main
from src.benchmark_results import weights_sha256
from src.data import build_benchmark_dataset
from src.distillation import load_velocity_distillation
from src.dmd import build_dmd
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from src.video_cache import (
    _latent_digest, encode_clips, file_sha256, read_latent_manifest, require_matching_video_space,
)
from src.video_vae import VideoVAE
from train import main as train


class TemporalVideoFixture:
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.enterContext(patch("scripts.train_video.setup_runtime", return_value=self.rt))
        self.trainer = self.enterContext(patch("scripts.train_video.train_dit"))

    def encode(self, factor):
        run = self.root / str(factor)
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/local_video.yaml").read_text())
        cfg["video"].update(size=32, frames=4, fps=8, max_clips=2)
        cfg["vae"].update(channels=4, latent_channels=2, max_steps=1)
        cfg["vae"].pop("temporal_compression", None)
        if factor is not None:
            cfg["vae"]["temporal_compression"] = factor
        cfg["dit"].update(hidden_dim=16, depth=1, num_heads=2)
        cfg["train"].update(batch_size=2, workbench={"enabled": False})
        rgb = run / "rgb"
        manifest = {"settings": cfg["video"], "splits": {}}
        for episode, split in enumerate(("train", "val", "test")):
            (rgb / split).mkdir(parents=True)
            hashes = []
            for i in range(2):
                x = torch.randint(256, (3, 4, 32, 32), dtype=torch.uint8)
                hashes.append(hashlib.sha256(x.numpy().tobytes()).hexdigest())
                torch.save(x, rgb / split / f"clip_{i:06d}.pt")
            manifest["splits"][split] = [{"episode_index": episode, "clips": hashes}]
        source = rgb / "manifest.json"
        source.write_text(json.dumps(manifest))
        vae = VideoVAE(channels=4, latent_channels=2, temporal_compression=factor or 2)
        best = dict(format="video-vae-v1", settings=cfg["vae"], step=1, score=0.1,
                    model=vae.state_dict(), source_sha256=file_sha256(source))
        (run / "vae").mkdir()
        torch.save(best, run / "vae/best.pt")
        torch.save(dict(best, best=best), run / "vae/latest.pt")
        (run / "config.yaml").write_text(yaml.safe_dump(cfg))
        args = ["--config", str(run / "config.yaml"), "--run-dir", str(run)]
        main(["encode", *args])
        return run, args


class VideoTemporalPipelineTest(TemporalVideoFixture, TestCase):
    def test_research_cache_can_leave_the_test_split_unread(self):
        run, _ = self.encode(1)
        rgb = run / "rgb"
        (rgb / "test").rename(run / "held-out")
        source = file_sha256(rgb / "manifest.json")
        vae = VideoVAE(channels=4, latent_channels=2, temporal_compression=1)
        cache = run / "research"
        result = encode_clips(
            rgb, cache, vae.requires_grad_(False).eval(), vae_sha256=weights_sha256(vae.state_dict()),
            source_sha256=source, batch_size=2, device=self.rt.device, include_test=False,
        )
        self.assertEqual(result, read_latent_manifest(cache))
        self.assertEqual(set(result["splits"]), {"train", "val"})
        self.assertFalse((cache / "test").exists())

    def test_cannot_label_the_cache_with_another_vaes_weights(self):
        run, _ = self.encode(1)
        wrong = read_latent_manifest(run / "latents")["video_vae"]["vae_sha256"]
        vae = VideoVAE(channels=4, latent_channels=2, temporal_compression=1).eval().requires_grad_(False)
        with patch.object(vae, "encode") as encode, self.assertRaisesRegex(ValueError, "vae_sha256"):
            encode_clips(
                run / "rgb", run / "wrong", vae, vae_sha256=wrong,
                source_sha256=file_sha256(run / "rgb/manifest.json"), batch_size=2, device=self.rt.device,
            )
        encode.assert_not_called()
        self.assertFalse((run / "wrong").exists())

    def test_resume_warm_start_and_teachers_must_match_the_student_latent_space(self):
        run, args = self.encode(1)
        main(["dit", *args])
        recipe = run / "dit.yaml"
        cfg = yaml.safe_load(recipe.read_text())
        cfg["train"].update(max_steps=2, warmup_steps=0, resume_mode="restart_stream",
                            workbench={"enabled": False}, shared_clip_time=False)
        cfg["model"]["action_dropout"] = 0.0
        recipe.write_text(yaml.safe_dump(cfg))
        self.enterContext(patch("train.setup_runtime", return_value=self.rt))
        train(["--config", str(recipe)])
        path = run / "dit/ckpt_000002.pt"
        parent_digest = file_sha256(path)
        v = VideoVAE(channels=4, latent_channels=2, temporal_compression=1).eval().requires_grad_(False)
        other = encode_clips(
            run / "rgb", run / "second", v, vae_sha256=weights_sha256(v.state_dict()),
            source_sha256=file_sha256(run / "rgb/manifest.json"), batch_size=2, device=self.rt.device,
        )
        original = cfg["data"]
        cfg["data"] = dict(original, data_dir=str(run / "second"), video_vae=other["video_vae"],
                           latent_sha256=other["latent_sha256"])
        cfg["train"].update(max_steps=3, output_dir=str(run / "fork"))
        teacher = {"teacher_checkpoint": str(path), "weight": 1.0}
        for mode in ("--resume", "--init-from", "velocity", "cfg", "euler"):
            with self.subTest(mode=mode):
                options = ["--config", str(recipe), "--allow-unverified-splits"]
                trial = dict(cfg)
                if mode.startswith("--"):
                    options.extend((mode, str(path)))
                else:
                    trial["distillation"] = dict(teacher, mode=mode)
                recipe.write_text(yaml.safe_dump(trial))
                with self.assertRaisesRegex(ValueError, "Video VAE latent space"):
                    train(options)
                self.assertFalse((run / "fork/training_run.json").exists())
        model = DiTConfig.from_mapping(cfg["model"])
        with self.assertRaisesRegex(ValueError, "Video VAE latent space"):
            build_dmd(dict(teacher, mode="dmd"), CausalVideoDiT(model), self.rt,
                      guidance_scale=1.0, student_data=cfg["data"])
        with self.assertRaisesRegex(ValueError, "Video VAE latent space"):
            load_velocity_distillation(teacher, model, self.rt)
        self.assertEqual(file_sha256(path), parent_digest)
        # The same encoder and normalization remain usable for all three entry points.
        cfg["data"] = original
        for mode in ("--resume", "--init-from", "velocity"):
            with self.subTest(compatible=mode):
                cfg["train"]["output_dir"] = str(run / mode)
                options = ["--config", str(recipe)]
                if mode == "velocity":
                    cfg["distillation"] = dict(teacher, mode=mode)
                else:
                    options.extend((mode, str(path)))
                recipe.write_text(yaml.safe_dump(cfg))
                train(options)
                self.assertTrue((run / mode / "ckpt_000003.pt").is_file())

    def test_matching_weights_alone_do_not_authorize_a_different_inverse_transform(self):
        run, args = self.encode(2)
        main(["dit", *args])
        cfg = yaml.safe_load((run / "dit.yaml").read_text())
        data = cfg["data"]
        meta = data["video_vae"]
        for name in ("mean", "std"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                changed = {**meta, name: [x + 0.25 for x in meta[name]]}
                require_matching_video_space(dict(data, video_vae=changed), cfg, source="Parent")
        with self.assertRaisesRegex(ValueError, "Video VAE latent space"):
            require_matching_video_space(data, {"data": {}}, source="Parent")
        # Compression defaults in a legacy checkpoint, and a relocated dataset.
        old = {k: v for k, v in meta.items() if k not in ("temporal_compression", "spatial_compression")}
        other = dict(data, video_vae=old, data_dir="/unmounted", latent_sha256="0" * 64)
        require_matching_video_space(data, dict(cfg, data=other), source="Parent")

    def test_disabled_benchmark_does_not_authorize_history_from_full_clip_encodings(self):
        for factor in (1, 2):
            run, args = self.encode(factor)
            main(["dit", *args])
            recipe = run / "dit.yaml"
            cfg = yaml.safe_load(recipe.read_text())
            cfg["benchmark"].update(enabled=False, context_frames=1, prediction_frames=1, sampling_steps=2)
            cfg["train"].update(shared_clip_time=False, workbench={"enabled": False})
            for settings in (
                {"df_sampler_match_prob": 1.0}, {"df_sampler_match_prob": 0.01}, {"df_ctx_aug_prob": 0.5},
                {"generated_history_prob": 0.1}, {"self_rollout_prob": 1.0},
                {"generated_history_prob_schedule": [{"step": 1, "probability": 0.0}, {"step": 3, "probability": 0.2}]},
            ):
                with self.subTest(factor=factor, settings=settings):
                    recipe.write_text(yaml.safe_dump({**cfg, "train": {**cfg["train"], **settings}}))
                    with patch("train.setup_runtime", return_value=self.rt), patch("src.training.setup.initialize_models") as init:
                        with self.assertRaisesRegex(ValueError, "future frames"):
                            train(["--config", str(recipe)])
                        init.assert_not_called()
            self.assertFalse((run / "dit/training_run.json").exists())

    def test_direct_training_checks_the_cache_without_requiring_workbench(self):
        run, args = self.encode(1)
        main(["dit", *args])
        recipe = run / "dit.yaml"
        cfg = yaml.safe_load(recipe.read_text())
        original = cfg["data"]
        alternate = run / "second"
        vae = VideoVAE(channels=4, latent_channels=2, temporal_compression=1).requires_grad_(False).eval()
        other = encode_clips(
            run / "rgb", alternate, vae, vae_sha256=weights_sha256(vae.state_dict()),
            source_sha256=file_sha256(run / "rgb/manifest.json"), batch_size=2, device=self.rt.device,
        )
        stale = {**original, "data_dir": str(alternate)}
        no_identity = {k: v for k, v in original.items() if k not in ("video_vae", "latent_sha256")}
        wrong_mean = {**original["video_vae"], "mean": [100.0, 100.0]}
        with patch("train.setup_runtime", return_value=self.rt), patch("src.training.setup.initialize_models") as initialize:
            for enabled in (False, True):
                cfg["train"]["workbench"]["enabled"] = enabled
                for case, data in (
                    ("directory", stale),
                    ("decoder", {**stale, "latent_sha256": other["latent_sha256"]}),
                    ("normalization", {**original, "video_vae": wrong_mean}),
                    ("missing", no_identity),
                ):
                    with self.subTest(workbench=enabled, case=case):
                        recipe.write_text(yaml.safe_dump({**cfg, "data": data}))
                        with self.assertRaisesRegex(ValueError, "recipe"):
                            train(["--config", str(recipe)])
            initialize.assert_not_called()
        self.assertFalse(list((run / "dit").glob("*.pt")))

    def test_matching_but_invalid_inverse_transform_is_rejected_before_training(self):
        run, args = self.encode(1)
        main(["dit", *args])
        recipe = run / "dit.yaml"
        cfg = yaml.safe_load(recipe.read_text())
        cfg["train"]["workbench"]["enabled"] = False
        cache = run / "latents"
        manifest = read_latent_manifest(cache)
        with patch("train.setup_runtime", return_value=self.rt), patch("src.training.setup.initialize_models") as initialize:
            for std in ([0.0, 1.0], [1.0], [1.0, True]):
                manifest["video_vae"]["std"] = std
                manifest["latent_sha256"] = _latent_digest(cache, manifest)
                (cache / "cache_manifest.json").write_text(json.dumps(manifest))
                cfg["data"].update(video_vae=manifest["video_vae"], latent_sha256=manifest["latent_sha256"])
                recipe.write_text(yaml.safe_dump(cfg))
                with self.subTest(std=std), self.assertRaisesRegex(ValueError, "normalization"):
                    train(["--config", str(recipe)])
            initialize.assert_not_called()

    def test_causal_forecast_rejects_full_clip_history_in_training_and_offline(self):
        run, args = self.encode(1)
        main(["dit", *args])
        recipe = run / "dit.yaml"
        cfg = yaml.safe_load(recipe.read_text())
        cfg["train"].update(max_steps=2, warmup_steps=1, workbench={"enabled": False})
        cfg["benchmark"].update(num_samples=1, context_frames=2, prediction_frames=2, sampling_steps=2)
        with patch("train.setup_runtime", return_value=self.rt):
            cfg["benchmark"]["enabled"] = True
            recipe.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "future frames"):
                train(["--config", str(recipe)])
            cfg["benchmark"]["enabled"] = False
            recipe.write_text(yaml.safe_dump(cfg))
            train(["--config", str(recipe)])
        checkpoint = run / "dit/ckpt_000002.pt"
        with self.assertRaises(SystemExit):
            evaluate(["--checkpoint", str(checkpoint), "--guidance-mode", "cfg", "--guidance-scale", "0",
                      "--sampling-steps", "2", "--weights", "ema", "--allow-unverified-splits"])
        self.assertIn("future frames", self.errors.getvalue())
        self.assertFalse(checkpoint.with_suffix(".benchmark.json").exists())
        # Relocating a cache or using a different checkpoint must not bypass the manifest check.
        for factor in (1, 2):
            cache = run / "latents" if factor == 1 else self.encode(2)[0] / "latents"
            with self.assertRaisesRegex(ValueError, "future frames"):
                build_benchmark_dataset(
                    {"data": {"data_dir": str(cache)}}, DiTConfig.from_mapping(cfg["model"]), "test", 8, 2,
                )

    def test_latents_and_dit_use_the_same_clip_duration(self):
        for factor in (1, 2):
            with self.subTest(factor=factor):
                run, args = self.encode(factor)
                main(["dit", *args])
                cfg = yaml.safe_load((run / "dit.yaml").read_text())
                model_cfg = DiTConfig.from_mapping(cfg["model"])
                steps = 4 // factor
                self.assertEqual(model_cfg.num_frames, steps)
                cache = run / "latents"
                manifest = read_latent_manifest(cache)
                self.assertEqual(manifest["video_vae"]["temporal_compression"], factor)
                self.assertEqual(manifest["preprocessing"], {"window_len": steps, "stride": steps})
                self.assertEqual(manifest["splits"]["val"]["episodes"][0]["frames"], 2 * steps)
                clip = torch.load(cache / "val/clip_000001.pt", weights_only=True)
                self.assertEqual(clip["latent"].shape, (2, steps, 4, 4))
                self.assertEqual(clip["action"].shape, (steps, 1))
                self.assertEqual(clip["frame_index"].tolist(), list(range(steps, 2 * steps)))

    def test_legacy_twofold_cache_and_checkpoint_omit_the_factor(self):
        run, args = self.encode(None)
        cache = run / "latents"
        manifest = read_latent_manifest(cache)
        manifest["video_vae"].pop("temporal_compression")
        manifest["video_vae"].pop("spatial_compression")
        manifest["latent_sha256"] = _latent_digest(cache, manifest)
        (cache / "cache_manifest.json").write_text(json.dumps(manifest))
        main(["dit", *args])
        cfg = yaml.safe_load((run / "dit.yaml").read_text())
        self.assertEqual(cfg["model"]["num_frames"], 2)
        cache.rename(run / "evicted")
        main(["encode", *args])
        self.assertEqual(read_latent_manifest(cache), manifest)

    def test_reject_inconsistent_cache_and_decoder_even_with_matching_weights(self):
        run, args = self.encode(1)
        main(["dit", *args])
        cache = run / "latents"
        manifest = read_latent_manifest(cache)
        manifest["video_vae"].pop("temporal_compression")
        manifest["latent_sha256"] = _latent_digest(cache, manifest)
        (cache / "cache_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "temporal compression"):
            read_latent_manifest(cache)
        manifest["preprocessing"].update(window_len=2, stride=2)
        manifest["latent_sha256"] = _latent_digest(cache, manifest)
        (cache / "cache_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(SystemExit):
            main(["dit", *args])
        self.assertIn("Latents belong to a different VAE", self.errors.getvalue())
        self.trainer.assert_called_once()

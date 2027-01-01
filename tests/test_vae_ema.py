"""CPU regressions for parallel VAE averages and constant-to-EMA forks."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from src.vae_training import fit_vae, load_vae, validate_vae_settings


class VideoVAEEMATest(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.options = {"device": torch.device("cpu"), "source_sha256": "b" * 64}
        self.settings = {
            "channels": 8, "latent_channels": 2, "batch_size": 2, "lr": 0.001,
            "kl_weight": 0.001, "temporal_weight": 0.2, "gradient_weight": 0.2,
            "val_every": 1, "val_batches": 2, "seed": 123, "max_steps": 3,
        }
        self.decays = [0.99, 0.999]
        clips = torch.randint(256, (8, 3, 4, 16, 16), generator=torch.Generator().manual_seed(42),
                              dtype=torch.uint8)
        self.train, self.val = clips[:5], clips[5:]

    def fit(self, name, *, resume=False, **settings):
        directory = self.root / name
        best = fit_vae(self.train, self.val, directory=directory, settings={**self.settings, **settings},
                       resume=resume, **self.options)
        self.assertEqual(best, directory / "best.pt")
        return torch.load(directory / "latest.pt", weights_only=True, map_location="cpu")

    def assert_record(self, record, expected):
        for key in ("step", "score", "settings", "ema_decay", "ema_start_step", "source_sha256"):
            self.assertEqual(record[key], expected[key])
        torch.testing.assert_close(record["model"], expected["model"], rtol=0, atol=0)

    def test_every_update_matches_online_trajectory_and_exports_are_scored(self):
        # Capture the initial parameters and every online update without EMA.
        trajectory = []
        step = torch.optim.AdamW.step

        def observe(optimizer):
            params = optimizer.param_groups[0]["params"]
            if not trajectory:
                trajectory.append([p.detach().double() for p in params])
            result = step(optimizer)
            trajectory.append([p.detach().double() for p in params])
            return result

        with patch.object(torch.optim.AdamW, "step", observe):
            plain = self.fit("plain", val_every=3)
        self.assertFalse(plain.get("ema"))
        averaged = self.fit("ema", val_every=3, ema_decays=self.decays)
        for key in ("model", "optimizer", "cpu_rng"):
            torch.testing.assert_close(averaged[key], plain[key], rtol=0, atol=0)
        self.assertEqual(averaged["score"], plain["score"])
        self.assertEqual(len(trajectory), 4)
        self.assertEqual(set(averaged["ema"]), {"ema_0.99", "ema_0.999"})
        for decay in self.decays:
            name = f"ema_{decay}"
            model, record = load_vae(self.root / "ema" / name / "latest.pt", **self.options)
            self.assert_record(record, averaged["ema"][name]["latest"])
            self.assertEqual((record["ema_start_step"], record["step"], record["ema_decay"]), (0, 3, decay))
            for param, (initial, *updates) in zip(model.parameters(), zip(*trajectory, strict=True), strict=True):
                expected = initial
                for weights in updates:
                    expected = decay * expected + (1 - decay) * weights
                torch.testing.assert_close(param, expected.float(), atol=2e-7, rtol=4e-7)
            x = self.val.float().div(127.5).sub(1)
            y = model(x, sample=False)[0]
            score = (x - y).abs().mean() + 0.2 * (x.diff(dim=2) - y.diff(dim=2)).abs().mean()
            self.assertAlmostEqual(record["score"], score.item(), places=5)

    def test_fork_uses_latest_online_weights_and_resume_keeps_earlier_ema_best(self):
        options = dict(ema_decays=self.decays, lr_schedule=dict(
            type="cosine", start_step=2, end_step=6, min_lr=0.0001,
        ))
        # Online step 1 wins the prefix. Each average has its own later winner.
        for name in ("full", "split"):
            with patch("src.vae_training._validate", side_effect=[(0.2, 0.1), (0.3, 0.1)]):
                prefix = self.fit(name, max_steps=2)
            self.assertEqual(prefix["best"]["step"], 1)
        # Each row follows the validation order (online, 0.99, 0.999).
        scores = [(v, 0.1) for row in ((0.3, 0.1, 0.4), (0.4, 0.3, 0.1),
                                       (0.5, 0.5, 0.5), (0.6, 0.6, 0.6)) for v in row]
        with patch("src.vae_training._validate", side_effect=scores * 2):
            full = self.fit("full", resume=True, max_steps=6, **options)
            first = self.fit("split", resume=True, max_steps=3, **options)
            self.fit("split", resume=True, max_steps=4, **options)
            split = self.fit("split", resume=True, max_steps=6, **options)
        for key in ("model", "optimizer", "cpu_rng"):
            torch.testing.assert_close(split[key], full[key], rtol=0, atol=0)
        self.assertEqual(split["best"]["step"], 1)
        for decay, winner in zip(self.decays, (3, 4), strict=True):
            name = f"ema_{decay}"
            for key, old in prefix["model"].items():
                expected = decay * old + (1 - decay) * first["model"][key]
                torch.testing.assert_close(first["ema"][name]["latest"]["model"][key], expected,
                                           rtol=4e-7, atol=2e-7)
            for which, step in (("best", winner), ("latest", 6)):
                _, exported = load_vae(self.root / "split" / name / f"{which}.pt", **self.options)
                self.assert_record(exported, split["ema"][name][which])
                self.assert_record(exported, full["ema"][name][which])
                self.assertEqual((exported["step"], exported["ema_start_step"]), (step, 2))
                self.assertEqual(exported["settings"], split["settings"])

    def test_reject_invalid_decay_lists_and_changes_after_activation(self):
        for invalid in (None, [], 0.99, (0.99,), [[0.99]], ["0.99"], [True], [0], [1], [-0.1], [1.1],
                        [float("nan")], [float("inf")], [0.99, 0.99]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_vae_settings({**self.settings, "ema_decays": invalid})
        self.fit("run", max_steps=1)
        with self.assertRaises(ValueError):
            self.fit("run", max_steps=1, resume=True, ema_decays=self.decays)
        self.fit("run", max_steps=2, resume=True, ema_decays=self.decays)
        for changes in ({}, {"ema_decays": [0.99]}, {"ema_decays": [0.99, 0.9]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.fit("run", resume=True, **changes)

    def test_resume_rejects_missing_or_mislabeled_averages(self):
        self.fit("run", max_steps=2, ema_decays=self.decays)
        path = self.root / "run/latest.pt"
        original = path.read_bytes()
        for case in ("missing", "wrong_decay", "nonfinite"):
            state = torch.load(path, weights_only=True, map_location="cpu")
            if case == "missing":
                del state["ema"]["ema_0.99"]
            elif case == "wrong_decay":
                state["ema"]["ema_0.99"]["latest"]["ema_decay"] = 0.999
            else:
                next(iter(state["ema"]["ema_0.99"]["best"]["model"].values())).fill_(float("nan"))
            torch.save(state, path)
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.fit("run", resume=True, ema_decays=self.decays)
            path.write_bytes(original)

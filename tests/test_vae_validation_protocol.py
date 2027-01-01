"""Regression tests for changing VAE validation from a prefix to spaced clips."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from scripts.train_video import _verify_vae_export
from src.vae_training import _validate, fit_vae, validate_vae_settings


class VAEValidationProtocolTest(TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.train = torch.full((5, 3, 4, 16, 16), 255, dtype=torch.uint8)
        self.val = torch.full((4, 3, 4, 16, 16), 127, dtype=torch.uint8)
        self.val[2:] = 255
        self.settings = {
            "channels": 8, "latent_channels": 2, "batch_size": 2, "ema_decays": [0.9, 0.99],
            "lr": 0.001, "kl_weight": 0.001, "temporal_weight": 0.1,
            "val_every": 1, "val_batches": 1, "seed": 17,
        }

    def fit(self, name="run", *, resume=False, steps=2):
        fit_vae(
            self.train, self.val, settings={**self.settings, "max_steps": steps},
            directory=self.root / name, source_sha256="a" * 64, device=torch.device("cpu"), resume=resume,
        )
        return torch.load(self.root / name / "latest.pt", weights_only=True)

    @staticmethod
    def tracks(state):
        return {"": {"best": state["best"], "latest": state}, **state["ema"]}

    def legacy_prefix_run(self, steps=2):
        # The old budget selected clips 0 and 1. Today the same budget selects 0 and 2.
        def prefix(model, val, settings, device):
            return _validate(model, val[:2], settings, device)

        with patch("src.vae_training._validate", side_effect=prefix):
            state = self.fit(steps=steps)
        for pair in self.tracks(state).values():
            for record in pair.values():
                record.pop("validation", None)
        torch.save(state, self.root / "run/latest.pt")
        return state

    def assert_matches_reference(self, resumed, reference):
        for key in ("optimizer", "cpu_rng"):
            torch.testing.assert_close(resumed[key], reference[key], atol=0, rtol=0)
        protocol = reference["validation"]
        self.assertEqual((protocol["split_size"], protocol["count"]), (4, 2))
        for name, pair in self.tracks(resumed).items():
            for which, record in pair.items():
                expected = self.tracks(reference)[name][which]
                exported = torch.load(self.root / "run" / name / f"{which}.pt", weights_only=True)
                for actual in (record, exported):
                    self.assertEqual(actual["validation"], protocol)
                    for key in ("step", "score", "settings"):
                        self.assertEqual(actual[key], expected[key])
                    torch.testing.assert_close(actual["model"], expected["model"], atol=0, rtol=0)
                    if which == "best":
                        self.assertNotIn("optimizer", actual)

    def test_completed_run_reranks_raw_and_ema_and_only_migrates_once(self):
        previous = self.legacy_prefix_run()
        reference = self.fit("reference")
        for name, pair in self.tracks(previous).items():
            self.assertEqual(pair["best"]["step"], 1)
            self.assertEqual(self.tracks(reference)[name]["best"]["step"], 2)
        self.assert_matches_reference(self.fit(resume=True), reference)
        with patch("src.vae_training._validate") as validate:
            self.assert_matches_reference(self.fit(resume=True), reference)
            validate.assert_not_called()

    def test_extension_compares_new_scores_only_against_rescored_history(self):
        self.legacy_prefix_run(steps=1)
        self.assert_matches_reference(self.fit(resume=True), self.fit("reference"))

    def test_mixed_protocol_or_incomplete_rescoring_cannot_publish(self):
        state = self.fit()
        state["ema"]["ema_0.9"]["best"].pop("validation")
        torch.save(state, self.root / "run/latest.pt")
        with patch("src.vae_training._save") as save:
            with self.assertRaisesRegex(ValueError, "validation protocol"):
                self.fit(resume=True)
            save.assert_not_called()

        self.fit("second")
        self.val = self.val[:3]
        with self.assertRaisesRegex(ValueError, "validation protocol"):
            self.fit("second", resume=True)

    def test_failed_migration_leaves_authoritative_checkpoint_and_exports_untouched(self):
        self.legacy_prefix_run()
        files = {p: p.read_bytes() for p in (self.root / "run").rglob("*.pt")}
        with patch("src.vae_training._validate", side_effect=[(0.5, 0), (0.4, 0), OSError("Missing clip")]):
            with self.assertRaisesRegex(OSError, "Missing clip"):
                self.fit(resume=True)
        self.assertEqual(files, {p: p.read_bytes() for p in files})

    def test_exports_require_consistent_identity_but_support_wholly_legacy_runs(self):
        state = self.fit()
        expected = validate_vae_settings(state["settings"])
        directory = self.root / "run"

        def verify(export):
            return _verify_vae_export(directory, export, expected, "a" * 64, export.get("ema_decay"))

        for name, pair in self.tracks(state).items():
            export = dict(pair["best"])
            digest = verify(export)
            export.pop("validation")
            with self.subTest(track=name), self.assertRaisesRegex(ValueError, "validation protocol"):
                verify(export)
            self.assertEqual(verify(pair["best"]), digest)
        state["ema"]["ema_0.9"]["latest"] = {**state["ema"]["ema_0.9"]["latest"], "validation": {"old": 1}}
        torch.save(state, directory / "latest.pt")
        with self.assertRaisesRegex(ValueError, "validation protocol"):
            verify(state["ema"]["ema_0.9"]["best"])
        for pair in self.tracks(state).values():
            for record in pair.values():
                record.pop("validation", None)
        torch.save(state, directory / "latest.pt")
        for pair in self.tracks(state).values():
            self.assertEqual(len(verify(pair["best"])), 64)

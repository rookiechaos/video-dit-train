"""Check training and recovery use the same unpadded validation cases and data identities."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from src.data import build_dataloader
from src.data_identity import training_input_identity
from src.evaluation.validation import (
    check_validation_protocol, data_replica_sum, evaluation_mode, training_validation_protocol,
    vae_validation_protocol, validation_window,
)
from src.model import DiTConfig
from src.pusht_provenance import training_cache_provenance
from src.runtime import NoOpScaler, RuntimeContext


def runtime(rank=0, world=1, sequence=1):
    return RuntimeContext(
        torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), world > 1, "ddp", rank, rank, world,
        sequence_parallel_size=sequence,
    )


def loader(rt, *, batch=4, frames=4, root="", split="val"):
    cfg = {"data": {"data_dir": root}, "train": {"batch_size": batch, "val_batches": None}}
    model = DiTConfig(in_channels=1, spatial_size=4, num_frames=frames, action_dim=1)
    return build_dataloader(cfg, model, rt, split=split)[0]


class SharedValidationTest(TestCase):
    def test_cases_and_seeds_match_actual_sampler_independently_of_sharding(self):
        single = loader(runtime())
        before = torch.get_rng_state()
        loader_state = single.generator.get_state()
        cases = [(single.dataset.case_id(idx), single.sampler.noise_seed(i)) for i, idx in enumerate(single.sampler)]
        digest = hashlib.sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest()
        settings = {"val_batches": None}
        expected = training_validation_protocol(single, settings, unconditional=False)
        self.assertEqual(expected["cases_sha256"], digest)
        # Three data replicas create one duplicate at the end of a 32-case panel.
        multi = loader(runtime(5, 6, 2), batch=2)
        self.assertEqual(training_validation_protocol(multi, settings, unconditional=False), expected)
        limited = {"val_batches": 2}
        quick = training_validation_protocol(single, limited, unconditional=False)
        self.assertEqual(quick["count"], 8)
        paired = loader(runtime(1, 2), batch=2)
        self.assertEqual(training_validation_protocol(paired, limited, unconditional=False), quick)
        self.assertEqual(len(single.sampler), len(cases))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(loader_state, single.generator.get_state()))

    def test_exact_check_detects_data_and_scoring_changes_with_identical_ids(self):
        single = loader(runtime())
        expected = training_validation_protocol(single, {}, unconditional=False)
        for dataset, settings, unconditional in (
            (loader(runtime(), frames=8), {}, False), (single, {}, True),
            (single, {"df_max_ctx_noise": 0.2}, False),
            (single, {"df_ctx_aug_prob": 0, "shared_clip_time": True}, False),
        ):
            current = training_validation_protocol(dataset, settings, unconditional=unconditional)
            self.assertEqual(current["cases_sha256"], expected["cases_sha256"])
            with self.assertRaisesRegex(ValueError, "DiT validation protocol"):
                check_validation_protocol(expected, current)

    def test_cache_recovery_agrees_with_fresh_training_scan_and_detects_same_name_edits(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for episode, split in enumerate(("train", "val")):
            (root / split).mkdir()
            clip = {"action": torch.full((4, 1), float(episode)), "latent": torch.zeros(1, 4, 4, 4)}
            torch.save(clip, root / split / "clip_000000.pt")
        train = loader(runtime(), root=root, batch=1, split="train").dataset
        val = loader(runtime(), root=root)
        source = training_cache_provenance(train)
        expected = training_validation_protocol(val, {}, unconditional=True)
        with patch("src.data.identity.load_cache_item", side_effect=AssertionError("rescanned")):
            observed = training_validation_protocol(val, {}, unconditional=True, cache_provenance=source)
        self.assertEqual(observed, expected)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            training_validation_protocol(
                val, {}, unconditional=True, cache_provenance={"inherited_split_sha256s": source["split_sha256s"]},
            )
        teacher_sha = "ce" * 32
        previous = hashlib.sha256()
        for dataset in (train, val.dataset):
            previous.update(f"{dataset.split}/1\0".encode())
            previous.update(dataset.files[0].name.encode())
            previous.update(hashlib.sha256(dataset.files[0].read_bytes()).digest())
        previous.update(bytes.fromhex(teacher_sha))
        identity = training_input_identity((train, val.dataset), teacher_sha)
        self.assertEqual(identity, {"inputs_sha256": previous.hexdigest(), "synthetic": {}})
        clip["latent"].fill_(1)
        torch.save(clip, val.dataset.files[0])
        current = training_validation_protocol(loader(runtime(), root=root), {}, unconditional=True)
        self.assertEqual(current["cases_sha256"], expected["cases_sha256"])
        self.assertNotEqual(current["data_identity"], expected["data_identity"])

    def test_mode_and_sampler_survive_failed_validation(self):
        model = torch.nn.Identity().train()
        val = loader(runtime())
        original = list(val.sampler)
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            with validation_window(val, 1), evaluation_mode(model):
                self.assertFalse(model.training)
                self.assertEqual(len(val), 1)
                raise RuntimeError("forward failed")
        self.assertTrue(model.training)
        self.assertEqual(list(val.sampler), original)

    def test_reduction_detaches_and_counts_only_one_sequence_rank(self):
        totals = torch.tensor([8.0, 2.0], requires_grad=True)
        for rank, expected in ((2, [9, 3]), (3, [1, 1])):
            result = data_replica_sum(totals, runtime(rank, 4, 2), reducer=lambda tensor, rt: tensor.add_(1))
            self.assertFalse(result.requires_grad)
            self.assertEqual(result.tolist(), expected)
            self.assertEqual(totals.tolist(), [8, 2])

    def test_vae_left_edge_protocol_keeps_legacy_case_digest(self):
        settings = {"val_batches": 2, "batch_size": 2, "temporal_weight": 0.2}
        actual = vae_validation_protocol(range(10), settings, "source")
        self.assertEqual(actual["cases_sha256"], hashlib.sha256(b'["source","val",[0,2,5,7]]').hexdigest())

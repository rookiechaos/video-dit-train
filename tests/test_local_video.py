from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import torch

from src.local_video import build_manifest, iter_clips, write_video


class LocalVideoTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_source_membership_is_deterministic_and_independent_of_filenames(self):
        source = self.root / "camera"
        source.mkdir()
        for index in range(10):
            path = source / (f"{index}.MOV" if index % 2 else f"{index}.mp4")
            path.write_bytes(bytes([index]))
        (source / "notes.txt").touch()
        (source / "._2.mp4").touch()
        kwargs = dict(seed=4, val_ratio=0.2, test_ratio=0.1)
        manifest = build_manifest(self.root, **kwargs)
        self.assertEqual(json.loads(json.dumps(manifest)), build_manifest(self.root, **kwargs))
        splits = manifest["splits"]
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 7, "val": 2, "test": 1})
        entries = [entry for split in splits.values() for entry in split]
        self.assertEqual({entry["episode_index"] for entry in entries}, set(range(10)))
        self.assertTrue(all(entry["path"].startswith("camera/") for entry in entries))
        (source / "1.MOV").rename(source / "other.mov")
        renamed = build_manifest(self.root, **kwargs)["splits"]
        for split in splits:
            self.assertEqual({e["sha256"] for e in splits[split]}, {e["sha256"] for e in renamed[split]})
        (source / "copy.mov").write_bytes(bytes([1]))
        deduplicated = build_manifest(self.root, **kwargs)["splits"]
        for split in renamed:
            self.assertCountEqual([e["sha256"] for e in renamed[split]], [e["sha256"] for e in deduplicated[split]])
        copies = [p for split in deduplicated.values() for entry in split for p in entry["duplicates"]]
        self.assertEqual(copies, ["camera/other.mov"])  # The first sorted path represents the group.

    def test_rejects_unusable_splits(self):
        for val, test in ((True, 0.1), (float("nan"), 0.1), (0.8, 0.3), (0, 0.1), (0.1, -0.1)):
            with self.subTest(val=val, test=test), self.assertRaisesRegex(ValueError, "val_ratio"):
                build_manifest(self.root, seed=42, val_ratio=val, test_ratio=test)
        with self.assertRaisesRegex(ValueError, "at least three"):
            build_manifest(self.root, seed=42, val_ratio=0.1, test_ratio=0.1)

    def test_invalid_pixels_leave_no_partial_file(self):
        path = self.root / "sample.mp4"
        for pixels in (
            torch.zeros(3, 1, 6, 7), torch.zeros(3, 0, 8, 8), torch.zeros(3, 2, 8, 8, dtype=torch.uint8),
            torch.zeros(1, 1, 8, 8), torch.full((3, 1, 8, 8), float("nan")),
        ):
            with self.assertRaises(ValueError):
                write_video(path, pixels, fps=8)
            self.assertFalse(path.exists())
        with self.assertRaisesRegex(ValueError, "positive integers"):
            list(iter_clips(path, size=8, frames=4, fps=8, stride=0, max_clips=1))

    @skipUnless(find_spec("av"), "MP4 round-trip requires PyAV.")
    def test_mp4_sampling_respects_timestamps_crop_stride_and_window_storage(self):
        path = self.root / "previews" / "sample.mp4"
        rgb = torch.linspace(-1, 1, steps=12).view(1, 12, 1, 1).expand(3, 12, 16, 32).clone()
        # The side bars should be excluded from the center crop.
        rgb[:, :, :, :8] = 1
        rgb[:, :, :, -8:] = 1
        write_video(path, rgb, fps=12)
        with self.assertRaises(FileExistsError):
            write_video(path, rgb, fps=12)
        clips = list(iter_clips(path, size=8, frames=3, fps=5, stride=2, max_clips=4))
        self.assertEqual([start for start, _ in clips], [0, 2])
        first, second = (clip for _, clip in clips)
        self.assertEqual(first.shape, (3, 3, 8, 8))
        self.assertEqual(first.dtype, torch.uint8)
        self.assertTrue(first.is_contiguous())
        self.assertEqual(first.untyped_storage().nbytes(), first.numel())
        expected = torch.tensor([0, 3, 5, 8, 10]).float() * 255 / 11
        levels = torch.cat((first, second[:, 1:]), dim=1).float().mean(dim=(0, 2, 3))
        torch.testing.assert_close(levels, expected, rtol=0, atol=6)
        self.assertTrue(torch.equal(first[:, -1], second[:, 0]))
        first.zero_()
        self.assertTrue(second[:, 0].any())

        _, padded = next(iter_clips(path, size=8, frames=3, fps=5, stride=3, max_clips=1, resize="pad"))
        self.assertFalse(padded[:, :, :2].any())
        self.assertFalse(padded[:, :, 6:].any())
        self.assertGreater(padded[:, 0, 3, 0].float().mean(), 200)

        sparse = list(iter_clips(path, size=8, frames=2, fps=12, stride=4, max_clips=2))
        self.assertEqual([start for start, _ in sparse], [0, 4])
        self.assertAlmostEqual(sparse[1][1][:, 0].float().mean().item(), 4 * 255 / 11, delta=6)
        with self.assertRaisesRegex(ValueError, "sample.mp4.*Need at least 7"):
            list(iter_clips(path, size=8, frames=7, fps=6, stride=1, max_clips=1))
        with self.assertRaisesRegex(ValueError, "sample.mp4.*upsampling"):
            list(iter_clips(path, size=8, frames=4, fps=24, stride=1, max_clips=1))

    @skipUnless(find_spec("av"), "Video decoding requires PyAV.")
    def test_invalid_video_error_identifies_the_offending_source(self):
        path = self.root / "broken.mov"
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "broken.mov"):
            list(iter_clips(path, size=8, frames=4, fps=4, stride=1, max_clips=1))

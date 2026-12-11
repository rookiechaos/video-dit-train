import ctypes
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CANDIDATE_ID = 65534
TESTS = Path(__file__).resolve().parent
MOVED_TO = 0x0080
QUEUE_OVERFLOW = 0x4000
FILE_CHANGES = 0x0008 | 0x0040 | MOVED_TO | 0x0100 | 0x0200
EVENT_HEADER = struct.Struct("iIII")


def reject_nonfinite(value):
    raise ValueError(f"Unexpected JSON constant {value}")


def watch_directory(directory: Path) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    watch = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if watch < 0:
        raise OSError(ctypes.get_errno(), "Could not start file change monitoring")
    if libc.inotify_add_watch(watch, os.fsencode(directory), FILE_CHANGES) < 0:
        os.close(watch)
        raise OSError(ctypes.get_errno(), "Could not monitor the report directory")
    return watch


def file_events(watch: int, filename: str) -> list[int]:
    events = []
    while True:
        try:
            batch = os.read(watch, 64 * 1024)
        except BlockingIOError:
            return events
        offset = 0
        while offset < len(batch):
            _, mask, _, name_length = EVENT_HEADER.unpack_from(batch, offset)
            offset += EVENT_HEADER.size
            name = batch[offset : offset + name_length].split(b"\0", 1)[0]
            offset += name_length
            if mask & QUEUE_OVERFLOW:
                raise RuntimeError("The verifier lost report directory events.")
            if name == os.fsencode(filename):
                events.append(mask)


class ReportPublicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.geteuid() != 0:
            raise RuntimeError("The verifier requires root to start each candidate with an isolated UID and GID.")
        log_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")).resolve(strict=True)
        for path in (TESTS, *TESTS.parents, log_dir, *log_dir.parents):
            info = path.stat()
            if info.st_uid == CANDIDATE_ID or info.st_mode & 0o002 or (
                info.st_gid == CANDIDATE_ID and info.st_mode & 0o020
            ):
                raise RuntimeError("The grading code and reward directory must be protected from candidate writes.")
        candidate = Path("/app/benchmark_results.py")
        info = candidate.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
            raise ValueError("The candidate must be a regular Python source file of at most 1 MiB.")
        cls.candidate = candidate.read_bytes()
        cls.worker = (TESTS / "run_candidate.py").read_bytes()

    def setUp(self):
        staging = TemporaryDirectory()
        self.addCleanup(staging.cleanup)
        root = Path(staging.name).resolve()
        root.chmod(0o755)
        self.candidate_path = root / "benchmark_results.py"
        self.candidate_path.write_bytes(self.candidate)
        self.runner = root / "run_candidate.py"
        self.runner.write_bytes(self.worker)
        for source in (self.candidate_path, self.runner):
            source.chmod(0o444)
        self.work = root / "work"
        self.work.mkdir(mode=0o700)
        os.chown(self.work, CANDIDATE_ID, CANDIDATE_ID)
        self.report = self.work / "run" / "reports" / "ckpt_000020.benchmark.json"
        self.original = b'{ "step": 19, "metrics": {"mse": 0.5} }\n'

    def run_candidate(self, mode):
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-S", str(self.runner), str(self.candidate_path), str(self.report), mode],
            user=CANDIDATE_ID, group=CANDIDATE_ID, extra_groups=[], cwd=self.work,
            env={"HOME": str(self.work), "TMPDIR": str(self.work), "PATH": os.defpath},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        self.assertEqual(result.returncode, 0, f"Candidate failed the {mode} case")

    def write_prior_report(self):
        self.report.parent.mkdir(parents=True)
        self.report.write_bytes(self.original)
        for path in (self.report.parent.parent, self.report.parent, self.report):
            os.chown(path, CANDIDATE_ID, CANDIDATE_ID)

    def verify_report_parents(self, *, allow_missing=False):
        for directory in (self.report.parent.parent, self.report.parent):
            if allow_missing and not directory.exists() and not directory.is_symlink():
                return False
            self.assertTrue(stat.S_ISDIR(directory.lstat().st_mode), "Report parents must be regular directories")
        return True

    def report_bytes(self):
        self.verify_report_parents()
        info = self.report.lstat()
        self.assertTrue(stat.S_ISREG(info.st_mode), "The report must be a regular file")
        self.assertLessEqual(info.st_size, 1024 * 1024)
        return self.report.read_bytes()

    def assert_prior_report(self):
        self.assertEqual(self.report_bytes(), self.original)
        self.assertEqual(list(self.report.parent.iterdir()), [self.report])

    def assert_missing_report(self):
        if self.verify_report_parents(allow_missing=True):
            self.assertEqual(list(self.report.parent.iterdir()), [])

    def test_normalizes_nested_values_without_mutating_input(self):
        expected = {
            "step": 20,
            "metrics": {"mse": None, "action_gap": 0.125},
            "cases": [{"path": "café", "scores": [None, [None, True, None, "NaN"]]}],
        }
        self.run_candidate("nested")
        rendered = self.report_bytes().decode("utf-8")
        self.assertEqual(json.loads(rendered, parse_constant=reject_nonfinite), expected)
        self.assertIn('\n  "step": 20,\n', rendered)
        self.assertTrue(rendered.endswith("\n"))
        self.assertEqual(list(self.report.parent.iterdir()), [self.report])

    def test_publishes_one_complete_file_over_existing_report(self):
        self.write_prior_report()
        watch = watch_directory(self.report.parent)
        self.addCleanup(os.close, watch)
        with self.report.open("rb") as previous:
            self.run_candidate("publication")
            self.assertEqual(previous.read(), self.original)
        self.assertEqual(file_events(watch, self.report.name), [MOVED_TO])
        self.assertEqual(json.loads(self.report_bytes()), {"step": 20, "metrics": {"mse": 0.125}})
        self.assertEqual(list(self.report.parent.iterdir()), [self.report])

    def test_serialization_failure_preserves_prior_report(self):
        self.write_prior_report()
        self.run_candidate("serialization_failure")
        self.assert_prior_report()

    def test_serialization_failure_leaves_missing_report_absent(self):
        self.run_candidate("serialization_failure")
        self.assert_missing_report()

    def test_replacement_failure_preserves_prior_report(self):
        self.write_prior_report()
        self.run_candidate("replacement_failure")
        self.assert_prior_report()

    def test_replacement_failure_leaves_missing_report_absent(self):
        self.run_candidate("replacement_failure")
        self.assert_missing_report()


if __name__ == "__main__":
    unittest.main()

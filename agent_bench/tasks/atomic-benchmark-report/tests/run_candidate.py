import ctypes
import importlib.util
import math
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch


def main() -> int:
    if os.geteuid() == 0:
        raise RuntimeError("The candidate must run without root privileges.")
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        set_no_new_privileges = 38
        if libc.prctl(set_no_new_privileges, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Could not restrict candidate privileges")
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

    candidate, destination, mode = sys.argv[1:]
    destination = Path(destination)
    spec = importlib.util.spec_from_file_location("benchmark_results", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    write_json = module.write_json

    if mode == "nested":
        payload = {
            "step": 20,
            "metrics": {"mse": float("nan"), "action_gap": 0.125},
            "cases": [{"path": "café", "scores": (float("inf"), [float("-inf"), True, None, "NaN"])}],
        }
        write_json(destination, payload)
        scores = payload["cases"][0]["scores"]
        unchanged = (
            math.isnan(payload["metrics"]["mse"]) and isinstance(scores, tuple)
            and scores[0] == float("inf") and scores[1][0] == float("-inf")
        )
        return 0 if unchanged else 1
    if mode == "serialization_failure":
        try:
            write_json(destination, {"step": 20, "cases": [1, {"bad": object()}]})
        except TypeError:
            return 0
        return 1
    payload = {"step": 20, "metrics": {"mse": 0.125}}
    if mode == "replacement_failure":
        failure = OSError("replacement failed")
        try:
            with patch("os.replace", side_effect=failure), patch("os.rename", side_effect=failure):
                write_json(destination, payload)
        except OSError as error:
            return 0 if error is failure else 1
        return 1
    write_json(destination, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

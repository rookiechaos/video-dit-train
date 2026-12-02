import json
import math
from pathlib import Path
from src.runtime import RuntimeContext


class MetricLogger:
    def __init__(self, log_dir: Path, rt: RuntimeContext):
        self.enabled = rt.is_main
        self.file = None
        if self.enabled:
            log_dir.mkdir(parents=True, exist_ok=True)
            self.file = open(log_dir / "metrics.jsonl", "a", encoding="utf-8")

    def log(self, step: int, metrics: dict) -> None:
        if not self.enabled or self.file is None:
            return
        record = {"step": step}
        for key, value in metrics.items():
            record[key] = None if isinstance(value, float) and not math.isfinite(value) else value
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.close()

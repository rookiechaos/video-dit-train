import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from src.runtime import RuntimeContext


class MetricLogger:
    def __init__(self, log_dir: Path, rt: RuntimeContext, *, resume_step: int | None = None, new_run: bool = False):
        self.enabled = rt.is_main
        self.file = None
        if self.enabled:
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / "metrics.jsonl"
            if resume_step is not None and path.is_file():
                with TemporaryDirectory(prefix=".metrics.", dir=log_dir) as staging:
                    retained = Path(staging) / path.name
                    with path.open(encoding="utf-8") as old, retained.open("w", encoding="utf-8") as new:
                        for line in old:
                            if not line.strip():
                                continue
                            try:
                                step = json.loads(line)["step"]
                            except json.JSONDecodeError:
                                # A terminated writer may leave an incomplete final record.
                                if not line.endswith("\n"):
                                    break
                                raise
                            if step <= resume_step:
                                new.write(line.rstrip("\r\n") + "\n")
                    retained.replace(path)
            # A fresh run owns the log before it can publish any checkpoints.
            self.file = path.open("x" if new_run else "a", encoding="utf-8")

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

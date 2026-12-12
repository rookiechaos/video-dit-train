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


def format_training_progress(step: int, max_steps: int, metrics: dict) -> str:
    """Render the same metrics that were just written to the training log."""
    msg = f"step {step:05d}/{max_steps}"
    if "train_loss" in metrics:
        msg += (
            f" | loss={metrics['train_loss']:.4f} | gnorm={metrics['grad_norm']:.2f} "
            f"| data tok/s={metrics['data_tokens_per_sec']:.0f}"
        )
        if "peak_mem_mb" in metrics:
            msg += f" | peak mem={metrics['peak_mem_mb']:.0f} MiB"
        elif "current_mem_mb" in metrics:
            msg += f" | current mem={metrics['current_mem_mb']:.0f} MiB"
        if "sampler_aligned_clip_fraction" in metrics:
            msg += f" | aligned={metrics['sampler_aligned_clip_fraction']:.0%}"
        if "generated_history_clip_fraction" in metrics:
            msg += f" | generated_history={metrics['generated_history_clip_fraction']:.0%}"
        if "self_rollout_clip_fraction" in metrics:
            msg += f" | self_rollout={metrics['self_rollout_clip_fraction']:.0%}"
        if "dmd_fake_score_loss" in metrics:
            msg += f" | fake_score={metrics['dmd_fake_score_loss']:.4f}"
    if "val_loss" in metrics:
        msg += f" | val={metrics['val_loss']:.4f}"
    if "val_ema_loss" in metrics:
        msg += f" (ema={metrics['val_ema_loss']:.4f})"
    if "benchmark_latent_mse" in metrics:
        msg += (
            f" | benchmark mse={metrics['benchmark_latent_mse']:.4f}"
            f" | action gap={metrics['benchmark_action_gap']:+.4f}"
        )
    return msg

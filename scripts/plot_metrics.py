import argparse
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def parse_run_specs(run_args: list[str] | None, runs_root: str) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []

    if run_args:
        for item in run_args:
            if "=" in item:
                label, raw_path = item.split("=", 1)
            else:
                p = Path(item)
                label = p.parent.name if p.is_file() else p.name
                raw_path = item

            path = Path(raw_path)
            jsonl_path = path if path.is_file() else path / "metrics.jsonl"
            if not jsonl_path.exists():
                raise FileNotFoundError(f"Metrics file not found: {jsonl_path}")
            specs.append((label.strip(), jsonl_path))
    else:
        root = Path(runs_root)
        if not root.exists():
            raise FileNotFoundError(f"Runs root directory does not exist: {root}")
        for jsonl_path in sorted(root.rglob("metrics.jsonl")):
            specs.append((jsonl_path.parent.name, jsonl_path))

    if not specs:
        raise ValueError("No metrics.jsonl files found to plot.")
    return specs


def load_metrics(jsonl_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    metric_keys = [
        "train_loss",
        "val_loss",
        "val_ema_loss",
        "grad_norm",
        "step_time_ms",
        "tokens_per_sec",
        "peak_mem_mb",
        "current_mem_mb",
    ]
    by_step: dict[str, dict[int, float]] = {k: {} for k in metric_keys}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            step = int(rec["step"])
            for k in metric_keys:
                if k in rec and rec[k] is not None:
                    val = float(rec[k])
                    if math.isfinite(val):
                        by_step[k][step] = val

    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, step_map in by_step.items():
        if step_map:
            sorted_steps = sorted(step_map.keys())
            series[k] = (
                np.array(sorted_steps, dtype=np.int64),
                np.array([step_map[s] for s in sorted_steps], dtype=np.float64),
            )
        else:
            series[k] = (np.array([], dtype=np.int64), np.array([], dtype=np.float64))
    return series


def smooth_ema(values: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    if len(values) <= 2 or alpha <= 0.0:
        return values
    smoothed = np.empty_like(values)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = alpha * smoothed[i - 1] + (1.0 - alpha) * values[i]
    return smoothed


def compute_summary_stats(label: str, series: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    tr_steps, tr_vals = series["train_loss"]
    val_steps, val_vals = series["val_loss"]
    ema_steps, ema_vals = series["val_ema_loss"]
    _, tok_vals = series["tokens_per_sec"]
    _, peak_mem_vals = series["peak_mem_mb"]
    _, current_mem_vals = series["current_mem_mb"]

    steady_tok = tok_vals[1:] if len(tok_vals) >= 3 else tok_vals
    tok_mean = float(np.mean(steady_tok)) if len(steady_tok) > 0 else 0.0
    tok_std = float(np.std(steady_tok)) if len(steady_tok) > 0 else 0.0
    peak_mem = float(np.max(peak_mem_vals, initial=0.0))
    max_sampled_mem = float(np.max(current_mem_vals, initial=0.0))

    max_step = max((int(steps[-1]) for steps in (tr_steps, val_steps, ema_steps) if len(steps) > 0), default=0)

    return {
        "label": label,
        "max_step": max_step,
        "final_train_loss": float(tr_vals[-1]) if len(tr_vals) > 0 else float("nan"),
        "best_val_loss": float(np.min(val_vals)) if len(val_vals) > 0 else float("nan"),
        "best_val_ema_loss": float(np.min(ema_vals)) if len(ema_vals) > 0 else float("nan"),
        "tok_mean": tok_mean,
        "tok_std": tok_std,
        "peak_mem_mb": peak_mem,
        "max_sampled_mem_mb": max_sampled_mem,
    }


def save_markdown_summary(stats_list: list[dict], out_path: Path) -> str:
    header = (
        "| Experiment | Steps | Final Train Loss | Best Val Loss | Best Val EMA Loss | "
        "Throughput (tok/s) | Reported Peak Memory (MiB) | Max Sampled Memory (MiB) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [header]
    for s in stats_list:
        tr_str = f"{s['final_train_loss']:.4f}" if math.isfinite(s["final_train_loss"]) else "N/A"
        val_str = f"{s['best_val_loss']:.4f}" if math.isfinite(s["best_val_loss"]) else "N/A"
        ema_str = f"{s['best_val_ema_loss']:.4f}" if math.isfinite(s["best_val_ema_loss"]) else "N/A"
        tok_str = f"{s['tok_mean']:.1f} ± {s['tok_std']:.1f}" if s["tok_mean"] > 0 else "N/A"
        peak_str = f"{s['peak_mem_mb']:.1f}" if s["peak_mem_mb"] > 0 else "N/A"
        sampled_str = f"{s['max_sampled_mem_mb']:.1f}" if s["max_sampled_mem_mb"] > 0 else "N/A"
        rows.append(
            f"| {s['label']} | {s['max_step']} | {tr_str} | {val_str} | {ema_str} | "
            f"{tok_str} | {peak_str} | {sampled_str} |"
        )

    table_md = "\n".join(rows)
    out_path.write_text(table_md + "\n", encoding="utf-8")
    return table_md


def plot_dashboard(
    runs_data: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]],
    stats_list: list[dict],
    out_png: Path,
    smooth_alpha: float = 0.85,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=300)
    ax_train, ax_val = axes[0, 0], axes[0, 1]
    ax_tok, ax_mem = axes[1, 0], axes[1, 1]

    palette = plt.get_cmap("tab10")
    colors = [palette(i % 10) for i in range(len(runs_data))]

    has_train = False
    for idx, (label, series) in enumerate(runs_data):
        steps, vals = series["train_loss"]
        if len(steps) == 0:
            continue
        has_train = True
        c = colors[idx]
        ax_train.plot(steps, vals, color=c, alpha=0.22, linewidth=1.0)
        ax_train.plot(steps, smooth_ema(vals, smooth_alpha), color=c, linewidth=2.0, label=label)

    ax_train.set_title("Training Objective")
    ax_train.set_xlabel("Global Step")
    ax_train.set_ylabel("Loss (FP32)")
    if has_train:
        ax_train.legend(frameon=False)
    else:
        ax_train.text(0.5, 0.5, "No train_loss records", ha="center", va="center", transform=ax_train.transAxes)

    has_val = False
    for idx, (label, series) in enumerate(runs_data):
        steps_ema, vals_ema = series["val_ema_loss"]
        steps_raw, vals_raw = series["val_loss"]
        if len(steps_ema) == 0 and len(steps_raw) == 0:
            continue
        has_val = True
        c = colors[idx]
        if len(steps_ema) > 0:
            ax_val.plot(steps_ema, vals_ema, marker="o", markersize=4, color=c, linewidth=2.0, label=f"{label} (EMA)")
        if len(steps_raw) > 0:
            ax_val.plot(
                steps_raw, vals_raw, linestyle="--", marker="x", markersize=4,
                color=c, linewidth=1.2, label=f"{label} (Model)",
            )

    ax_val.set_title("Validation Loss (Deterministic Fixed-Noise)")
    ax_val.set_xlabel("Global Step")
    ax_val.set_ylabel("Validation MSE Loss")
    if has_val:
        ax_val.legend(frameon=False)
    else:
        ax_val.text(0.5, 0.5, "No validation records yet", ha="center", va="center", transform=ax_val.transAxes)

    labels = [s["label"] for s in stats_list]
    x_pos = np.arange(len(labels))
    tok_means = [s["tok_mean"] for s in stats_list]
    tok_stds = [s["tok_std"] for s in stats_list]

    bars_tok = ax_tok.bar(
        x_pos, tok_means, yerr=tok_stds, capsize=4, width=0.55, color=colors, alpha=0.9, edgecolor="none"
    )
    ax_tok.set_title("Systems Benchmark: Steady-State Throughput")
    ax_tok.set_ylabel("Tokens / sec")
    ax_tok.set_xticks(x_pos)
    ax_tok.set_xticklabels(labels, rotation=15, ha="right")
    if max(tok_means, default=0) > 0:
        ax_tok.set_ylim(0, max(m + sd for m, sd in zip(tok_means, tok_stds)) * 1.18)
        for bar, val in zip(bars_tok, tok_means):
            ax_tok.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    memory_series = [
        ("Reported peak", [s["peak_mem_mb"] for s in stats_list]),
        ("Max sampled", [s["max_sampled_mem_mb"] for s in stats_list]),
    ]
    memory_series = [(label, values) for label, values in memory_series if max(values, default=0) > 0]
    ax_mem.set_title("Systems Benchmark: Device Tensor Memory")
    ax_mem.set_ylabel("Allocated Memory (MiB)")
    ax_mem.set_xticks(x_pos)
    ax_mem.set_xticklabels(labels, rotation=15, ha="right")
    if memory_series:
        width = 0.55 / len(memory_series)
        for idx, (label, values) in enumerate(memory_series):
            offset = (idx - (len(memory_series) - 1) / 2) * width
            bars = ax_mem.bar(x_pos + offset, values, width=width, label=label, alpha=0.9)
            ax_mem.bar_label(bars, labels=[f"{value:.0f}" if value > 0 else "" for value in values], padding=2)
        ax_mem.set_ylim(0, max(max(values) for _, values in memory_series) * 1.18)
        ax_mem.legend(frameon=False)

    plt.tight_layout(pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot CausalVideoDiT training convergence & throughput metrics")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Experiment specs in 'Label=path' format, e.g., M3-Pro=runs/mps_local V100=runs/v100_cluster",
    )
    parser.add_argument("--runs_root", type=str, default="./runs", help="Root folder to scan when --runs is omitted")
    parser.add_argument("--output_dir", type=str, default="./runs/plots", help="Output directory for figures & table")
    parser.add_argument("--smooth", type=float, default=0.85, help="EMA smoothing factor for train_loss [0, 1)")
    args = parser.parse_args()

    specs = parse_run_specs(args.runs, args.runs_root)
    runs_data = [(label, load_metrics(path)) for label, path in specs]
    stats_list = [compute_summary_stats(label, series) for label, series in runs_data]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "convergence_and_vspeed.png"
    out_md = out_dir / "summary.md"

    plot_dashboard(runs_data, stats_list, out_png, smooth_alpha=args.smooth)
    table_md = save_markdown_summary(stats_list, out_md)

    print("\n=== Experiment & Systems Benchmark Summary ===")
    print(table_md)
    print(f"\n[Saved] Dashboard figure -> {out_png}")
    print(f"[Saved] Markdown table   -> {out_md}")


if __name__ == "__main__":
    main()

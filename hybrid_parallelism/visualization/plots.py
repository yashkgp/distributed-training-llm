"""
Publication-quality plotting functions for distributed training metrics.

Each function returns a matplotlib Figure that can be saved or displayed.
"""

from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from .utils import COLORS, STYLE, ema_smooth, extract_metric


def _apply_style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=STYLE["title_size"], fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=STYLE["label_size"])
    ax.set_ylabel(ylabel, fontsize=STYLE["label_size"])
    ax.tick_params(labelsize=STYLE["tick_size"])
    ax.grid(True, alpha=STYLE["grid_alpha"], linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_training_curves(
    metrics_log: List[Dict[str, Any]],
    smooth_alpha: float = 0.1,
) -> plt.Figure:
    """Plot loss, learning rate, and gradient norm over training steps."""
    steps = list(range(len(metrics_log)))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=STYLE["dpi"])

    # Loss
    loss = extract_metric(metrics_log, "loss")
    axes[0].plot(steps, loss, alpha=0.3, color=COLORS["primary"][0], linewidth=0.8)
    axes[0].plot(steps, ema_smooth(loss, smooth_alpha), color=COLORS["primary"][0], linewidth=2, label="EMA")
    _apply_style(axes[0], "Training Loss", "Step", "Loss")
    axes[0].legend(fontsize=STYLE["tick_size"])

    # Learning rate
    lr = extract_metric(metrics_log, "learning_rate")
    axes[1].plot(steps, lr, color=COLORS["primary"][1], linewidth=2)
    _apply_style(axes[1], "Learning Rate", "Step", "LR")

    # Gradient norm
    grad_norm = extract_metric(metrics_log, "gradient_norm")
    axes[2].plot(steps, grad_norm, alpha=0.3, color=COLORS["primary"][2], linewidth=0.8)
    axes[2].plot(steps, ema_smooth(grad_norm, smooth_alpha), color=COLORS["primary"][2], linewidth=2)
    _apply_style(axes[2], "Gradient Norm", "Step", "Norm")

    fig.tight_layout()
    return fig


def plot_throughput(metrics_log: List[Dict[str, Any]]) -> plt.Figure:
    """Plot tokens/sec and samples/sec over training steps."""
    steps = list(range(len(metrics_log)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=STYLE["dpi"])

    tokens_per_sec = extract_metric(metrics_log, "tokens_per_second")
    axes[0].plot(steps, tokens_per_sec, color=COLORS["primary"][0], linewidth=1.5)
    axes[0].fill_between(steps, tokens_per_sec, alpha=0.15, color=COLORS["primary"][0])
    _apply_style(axes[0], "Training Throughput", "Step", "Tokens/sec")

    samples_per_sec = extract_metric(metrics_log, "samples_per_second")
    axes[1].plot(steps, samples_per_sec, color=COLORS["primary"][2], linewidth=1.5)
    axes[1].fill_between(steps, samples_per_sec, alpha=0.15, color=COLORS["primary"][2])
    _apply_style(axes[1], "Sample Throughput", "Step", "Samples/sec")

    fig.tight_layout()
    return fig


def plot_memory_usage(metrics_log: List[Dict[str, Any]]) -> plt.Figure:
    """Plot GPU memory utilization over time. Supports multi-rank data."""
    fig, ax = plt.subplots(figsize=STYLE["figsize"], dpi=STYLE["dpi"])
    steps = list(range(len(metrics_log)))

    # Check for per-rank memory data
    sample = metrics_log[0] if metrics_log else {}
    if "memory_by_rank" in sample and isinstance(sample["memory_by_rank"], dict):
        for i, rank in enumerate(sorted(sample["memory_by_rank"].keys())):
            mem = [float(m.get("memory_by_rank", {}).get(rank, 0)) for m in metrics_log]
            ax.plot(steps, mem, color=COLORS["primary"][i % len(COLORS["primary"])],
                    linewidth=1.5, label=f"Rank {rank}")
        ax.legend(fontsize=STYLE["tick_size"])
    else:
        mem = extract_metric(metrics_log, "memory_used_gb")
        ax.plot(steps, mem, color=COLORS["primary"][0], linewidth=2)
        ax.fill_between(steps, mem, alpha=0.15, color=COLORS["primary"][0])

    _apply_style(ax, "GPU Memory Usage", "Step", "Memory (GB)")
    fig.tight_layout()
    return fig


def plot_communication_overhead(comm_metrics: Dict[str, float]) -> plt.Figure:
    """Stacked bar chart of communication time by operation type."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=STYLE["dpi"])

    ops = list(comm_metrics.keys())
    times = [comm_metrics[op] for op in ops]
    colors = [COLORS["comm"].get(op.lower().replace("-", "_"), COLORS["primary"][i % len(COLORS["primary"])])
              for i, op in enumerate(ops)]

    bars = ax.barh(ops, times, color=colors, edgecolor="white", linewidth=0.5, height=0.6)
    for bar, t in zip(bars, times):
        ax.text(bar.get_width() + max(times) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{t:.1f}ms", va="center", fontsize=STYLE["tick_size"])

    _apply_style(ax, "Communication Overhead by Operation", "Time (ms)", "")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def plot_pipeline_schedule(pipeline_metrics: List[Dict[str, Any]]) -> plt.Figure:
    """Gantt chart of micro-batch execution across pipeline stages."""
    fig, ax = plt.subplots(figsize=(16, 6), dpi=STYLE["dpi"])

    if not pipeline_metrics:
        ax.text(0.5, 0.5, "No pipeline data", ha="center", va="center", fontsize=14)
        return fig

    stage_ids = sorted(set(m["stage_id"] for m in pipeline_metrics))
    min_time = min(m["start_time"] for m in pipeline_metrics)

    for event in pipeline_metrics:
        stage = event["stage_id"]
        is_fwd = event["type"] == "forward"
        palette = COLORS["pipeline_fwd"] if is_fwd else COLORS["pipeline_bwd"]
        color = palette[event.get("micro_batch_id", 0) % len(palette)]
        start = (event["start_time"] - min_time) * 1000  # to ms
        duration = event["duration_ms"]
        y = stage_ids.index(stage)

        ax.barh(y, duration, left=start, height=0.6, color=color,
                edgecolor="white", linewidth=0.3, alpha=0.9)

    ax.set_yticks(range(len(stage_ids)))
    ax.set_yticklabels([f"Stage {s}" for s in stage_ids])
    ax.invert_yaxis()

    fwd_patch = mpatches.Patch(color=COLORS["pipeline_fwd"][0], label="Forward")
    bwd_patch = mpatches.Patch(color=COLORS["pipeline_bwd"][0], label="Backward")
    ax.legend(handles=[fwd_patch, bwd_patch], fontsize=STYLE["tick_size"])
    _apply_style(ax, "Pipeline Schedule (Micro-batch Execution)", "Time (ms)", "")
    fig.tight_layout()
    return fig


def plot_scaling_efficiency(benchmark_results: List[Dict[str, Any]]) -> plt.Figure:
    """Strong and weak scaling efficiency curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=STYLE["dpi"])

    gpus = [r["num_gpus"] for r in benchmark_results]
    throughput = [r["tokens_per_second"] for r in benchmark_results]

    # Strong scaling
    if throughput and throughput[0] > 0:
        ideal = [throughput[0] * g / gpus[0] for g in gpus]
        axes[0].plot(gpus, ideal, "--", color=COLORS["scaling"]["ideal"], linewidth=2, label="Ideal")
        axes[0].plot(gpus, throughput, "o-", color=COLORS["scaling"]["strong"], linewidth=2, markersize=8, label="Actual")
        _apply_style(axes[0], "Strong Scaling", "Number of GPUs", "Tokens/sec")
        axes[0].legend(fontsize=STYLE["tick_size"])

    # Efficiency
    if throughput and throughput[0] > 0:
        efficiency = [t / (throughput[0] * g / gpus[0]) * 100 for t, g in zip(throughput, gpus)]
        axes[1].bar(range(len(gpus)), efficiency, color=COLORS["scaling"]["strong"],
                    edgecolor="white", width=0.6, alpha=0.85)
        axes[1].set_xticks(range(len(gpus)))
        axes[1].set_xticklabels([str(g) for g in gpus])
        axes[1].axhline(y=100, linestyle="--", color=COLORS["scaling"]["ideal"], linewidth=1.5)
        _apply_style(axes[1], "Scaling Efficiency", "Number of GPUs", "Efficiency (%)")

    fig.tight_layout()
    return fig


def plot_moe_load_balance(moe_metrics: Dict[str, Any]) -> plt.Figure:
    """Heatmap of expert utilization across layers and experts."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=STYLE["dpi"])

    # moe_metrics: {"utilization": 2D array [layers x experts]}
    data = np.array(moe_metrics.get("utilization", [[0]]))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xlabel("Expert ID", fontsize=STYLE["label_size"])
    ax.set_ylabel("MoE Layer", fontsize=STYLE["label_size"])
    ax.set_title("Expert Utilization Heatmap", fontsize=STYLE["title_size"], fontweight="bold", pad=10)
    fig.colorbar(im, ax=ax, label="Token Fraction", shrink=0.8)
    fig.tight_layout()
    return fig

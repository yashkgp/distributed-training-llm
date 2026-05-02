"""
Training dashboard that collects metrics and generates HTML reports.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .plots import (
    plot_training_curves,
    plot_throughput,
    plot_memory_usage,
    plot_communication_overhead,
    plot_pipeline_schedule,
    plot_scaling_efficiency,
    plot_moe_load_balance,
)
from .utils import format_number


class TrainingDashboard:
    """Collects training metrics and generates visualization reports.

    Args:
        update_interval: Generate plots every N steps during training.
    """

    def __init__(self, update_interval: int = 100):
        self.update_interval = update_interval
        self.metrics_log: List[Dict[str, Any]] = []
        self.comm_metrics: Dict[str, float] = {}
        self.pipeline_metrics: List[Dict[str, Any]] = []
        self.benchmark_results: List[Dict[str, Any]] = []
        self.moe_metrics: Dict[str, Any] = {}
        self._start_time = time.time()

    def record_step(self, step: int, metrics: Dict[str, Any]) -> None:
        """Record metrics for a single training step."""
        metrics["step"] = step
        self.metrics_log.append(metrics)

    def record_comm_metrics(self, comm_metrics: Dict[str, float]) -> None:
        """Record communication overhead breakdown."""
        self.comm_metrics = comm_metrics

    def record_pipeline_metrics(self, pipeline_metrics: List[Dict[str, Any]]) -> None:
        """Record pipeline schedule timeline events."""
        self.pipeline_metrics = pipeline_metrics

    def record_benchmark(self, benchmark_results: List[Dict[str, Any]]) -> None:
        """Record scaling benchmark results."""
        self.benchmark_results = benchmark_results

    def record_moe_metrics(self, moe_metrics: Dict[str, Any]) -> None:
        """Record MoE expert utilization data."""
        self.moe_metrics = moe_metrics

    def generate_report(self, output_dir: str) -> str:
        """Generate all plots and an HTML summary report.

        Args:
            output_dir: Directory to save plots and HTML.

        Returns:
            Path to the generated HTML file.
        """
        output_path = Path(output_dir)
        plots_dir = output_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        saved_plots = []

        # Training curves
        if self.metrics_log:
            for name, fn, data in [
                ("training_curves", plot_training_curves, self.metrics_log),
                ("throughput", plot_throughput, self.metrics_log),
                ("memory_usage", plot_memory_usage, self.metrics_log),
            ]:
                fig = fn(data)
                path = plots_dir / f"{name}.png"
                fig.savefig(path, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                saved_plots.append((name.replace("_", " ").title(), f"plots/{name}.png"))

        # Communication overhead
        if self.comm_metrics:
            fig = plot_communication_overhead(self.comm_metrics)
            path = plots_dir / "communication_overhead.png"
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            saved_plots.append(("Communication Overhead", "plots/communication_overhead.png"))

        # Pipeline schedule
        if self.pipeline_metrics:
            fig = plot_pipeline_schedule(self.pipeline_metrics)
            path = plots_dir / "pipeline_schedule.png"
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            saved_plots.append(("Pipeline Schedule", "plots/pipeline_schedule.png"))

        # Scaling efficiency
        if self.benchmark_results:
            fig = plot_scaling_efficiency(self.benchmark_results)
            path = plots_dir / "scaling_efficiency.png"
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            saved_plots.append(("Scaling Efficiency", "plots/scaling_efficiency.png"))

        # MoE load balance
        if self.moe_metrics:
            fig = plot_moe_load_balance(self.moe_metrics)
            path = plots_dir / "moe_load_balance.png"
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            saved_plots.append(("MoE Load Balance", "plots/moe_load_balance.png"))

        # Save raw metrics as JSON
        json_path = output_path / "metrics.json"
        with open(json_path, "w") as f:
            json.dump({"metrics_log": self.metrics_log, "comm_metrics": self.comm_metrics}, f, indent=2)

        # Generate HTML
        html_path = output_path / "report.html"
        html_path.write_text(self._generate_html(saved_plots))
        return str(html_path)

    def _generate_html(self, plots: List[tuple]) -> str:
        summary = self._compute_summary()
        elapsed = time.time() - self._start_time

        rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in summary.items())
        imgs = "".join(
            f'<div class="plot"><h2>{title}</h2><img src="{path}" alt="{title}"></div>'
            for title, path in plots
        )

        return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Training Report</title>
<style>
body {{ font-family: -apple-system, sans-serif; margin: 40px; background: #fafafa; color: #333; }}
h1 {{ color: #1565C0; border-bottom: 2px solid #1565C0; padding-bottom: 10px; }}
table {{ border-collapse: collapse; width: 100%; max-width: 600px; margin: 20px 0; }}
td {{ padding: 8px 16px; border-bottom: 1px solid #e0e0e0; }}
tr:nth-child(even) {{ background: #f5f5f5; }}
td:first-child {{ font-weight: 600; }}
.plot {{ margin: 30px 0; }}
.plot img {{ max-width: 100%; border: 1px solid #e0e0e0; border-radius: 4px; }}
.footer {{ margin-top: 40px; color: #999; font-size: 0.85em; }}
</style></head><body>
<h1>Hybrid Parallel Training Report</h1>
<h2>Summary</h2><table>{rows}</table>
{imgs}
<div class="footer">Generated in {elapsed:.1f}s</div>
</body></html>"""

    def _compute_summary(self) -> Dict[str, str]:
        summary = {"Total Steps": str(len(self.metrics_log))}
        if self.metrics_log:
            losses = [m.get("loss", 0) for m in self.metrics_log]
            summary["Final Loss"] = f"{losses[-1]:.4f}"
            summary["Min Loss"] = f"{min(losses):.4f}"
            tps = [m.get("tokens_per_second", 0) for m in self.metrics_log if m.get("tokens_per_second")]
            if tps:
                summary["Avg Throughput"] = f"{sum(tps) / len(tps):,.0f} tok/s"
            mem = [m.get("memory_used_gb", 0) for m in self.metrics_log if m.get("memory_used_gb")]
            if mem:
                summary["Peak Memory"] = f"{max(mem):.1f} GB"
        return summary

"""Tests for the visualization module using synthetic data."""

import os
import tempfile
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


def _make_metrics_log(n=50):
    """Generate synthetic training metrics."""
    import math
    return [
        {
            "step": i,
            "loss": 5.0 * math.exp(-0.05 * i) + 0.1,
            "learning_rate": min(1e-4 * (i + 1) / 10, 1e-4) if i < 10 else 1e-4 * (1 + math.cos(math.pi * i / n)) / 2,
            "gradient_norm": 1.0 + 0.5 * math.sin(i * 0.3),
            "tokens_per_second": 50000 + 1000 * i,
            "samples_per_second": 100 + 2 * i,
            "memory_used_gb": 20.0 + 0.05 * i,
        }
        for i in range(n)
    ]


class TestPlots:
    def test_training_curves(self):
        from hybrid_parallelism.visualization.plots import plot_training_curves
        fig = plot_training_curves(_make_metrics_log())
        assert fig is not None
        assert len(fig.axes) == 3
        matplotlib.pyplot.close(fig)

    def test_throughput(self):
        from hybrid_parallelism.visualization.plots import plot_throughput
        fig = plot_throughput(_make_metrics_log())
        assert fig is not None
        matplotlib.pyplot.close(fig)

    def test_memory_usage(self):
        from hybrid_parallelism.visualization.plots import plot_memory_usage
        fig = plot_memory_usage(_make_metrics_log())
        assert fig is not None
        matplotlib.pyplot.close(fig)

    def test_communication_overhead(self):
        from hybrid_parallelism.visualization.plots import plot_communication_overhead
        fig = plot_communication_overhead({
            "all_reduce": 15.2, "all_gather": 8.1, "reduce_scatter": 6.3, "send": 2.1, "recv": 1.8,
        })
        assert fig is not None
        matplotlib.pyplot.close(fig)

    def test_pipeline_schedule(self):
        from hybrid_parallelism.visualization.plots import plot_pipeline_schedule
        events = [
            {"type": t, "stage_id": s, "micro_batch_id": mb, "start_time": s * 0.01 + mb * 0.005 + (0.04 if t == "backward" else 0), "duration_ms": 4.0}
            for s in range(4) for mb in range(4) for t in ("forward", "backward")
        ]
        fig = plot_pipeline_schedule(events)
        assert fig is not None
        matplotlib.pyplot.close(fig)

    def test_scaling_efficiency(self):
        from hybrid_parallelism.visualization.plots import plot_scaling_efficiency
        results = [
            {"num_gpus": 1, "tokens_per_second": 10000},
            {"num_gpus": 2, "tokens_per_second": 19000},
            {"num_gpus": 4, "tokens_per_second": 36000},
            {"num_gpus": 8, "tokens_per_second": 68000},
        ]
        fig = plot_scaling_efficiency(results)
        assert fig is not None
        matplotlib.pyplot.close(fig)

    def test_moe_load_balance(self):
        from hybrid_parallelism.visualization.plots import plot_moe_load_balance
        import numpy as np
        fig = plot_moe_load_balance({"utilization": np.random.rand(6, 8).tolist()})
        assert fig is not None
        matplotlib.pyplot.close(fig)


class TestDashboard:
    def test_generate_report(self):
        from hybrid_parallelism.visualization.dashboard import TrainingDashboard
        dashboard = TrainingDashboard()
        for m in _make_metrics_log(20):
            dashboard.record_step(m["step"], m)
        dashboard.record_comm_metrics({"all_reduce": 10.0, "all_gather": 5.0})

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = dashboard.generate_report(tmpdir)
            assert os.path.exists(html_path)
            content = open(html_path).read()
            assert "Training Report" in content
            assert os.path.exists(os.path.join(tmpdir, "metrics.json"))


class TestUtils:
    def test_ema_smooth(self):
        from hybrid_parallelism.visualization.utils import ema_smooth
        result = ema_smooth([1, 2, 3, 4, 5], alpha=0.5)
        assert len(result) == 5
        assert result[0] == 1.0

    def test_moving_average(self):
        from hybrid_parallelism.visualization.utils import moving_average
        result = moving_average([1, 2, 3, 4, 5], window=3)
        assert len(result) == 5
        assert result[0] == 1.0
        assert abs(result[2] - 2.0) < 1e-6

    def test_format_number(self):
        from hybrid_parallelism.visualization.utils import format_number
        assert "M" in format_number(1_500_000)
        assert "K" in format_number(1_500)
        assert "B" in format_number(1_500_000_000)

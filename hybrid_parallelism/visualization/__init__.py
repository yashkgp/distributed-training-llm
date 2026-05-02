"""
Training Visualization Dashboard for Hybrid Parallel Training.

Provides plotting and dashboard capabilities for visualizing training metrics,
communication overhead, pipeline schedules, and scaling efficiency.
"""

from .dashboard import TrainingDashboard
from .plots import (
    plot_training_curves,
    plot_throughput,
    plot_memory_usage,
    plot_communication_overhead,
    plot_pipeline_schedule,
    plot_scaling_efficiency,
    plot_moe_load_balance,
)
from .utils import ema_smooth, moving_average

__all__ = [
    "TrainingDashboard",
    "plot_training_curves",
    "plot_throughput",
    "plot_memory_usage",
    "plot_communication_overhead",
    "plot_pipeline_schedule",
    "plot_scaling_efficiency",
    "plot_moe_load_balance",
    "ema_smooth",
    "moving_average",
]

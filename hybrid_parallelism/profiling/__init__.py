"""
GPU Profiling System for Hybrid Parallel Training.

This module provides comprehensive profiling capabilities for distributed
training, including:
- GPU utilization and memory metrics
- Communication overhead measurement
- Pipeline parallelism analysis
- Training throughput tracking

Usage:
    from hybrid_parallelism.profiling import ProfilerManager

    # Initialize profiler
    profiler = ProfilerManager.get_instance()
    profiler.initialize(config)

    # Start step profiling
    profiler.start_step()

    # ... training code ...

    # End step profiling
    metrics = profiler.end_step()

    # Export results
    profiler.export("profiling_results.json")
"""

from .manager import ProfilerManager
from .gpu_metrics import GPUMetricsProfiler
from .communication import CommunicationProfiler
from .pipeline import PipelineProfiler
from .training import TrainingProfiler
from .events import ProfilerEvent, EventType

__all__ = [
    "ProfilerManager",
    "GPUMetricsProfiler",
    "CommunicationProfiler",
    "PipelineProfiler",
    "TrainingProfiler",
    "ProfilerEvent",
    "EventType",
]

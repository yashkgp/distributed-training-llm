"""
Pipeline Profiler.

Tracks metrics specific to pipeline parallelism:
- Per-stage timing (forward and backward)
- Pipeline bubble analysis
- Micro-batch latency distribution
- Stage utilization and load balancing
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum, auto
from contextlib import contextmanager
import time
import threading
from collections import defaultdict

import torch


class PipelinePhase(Enum):
    """Phases of pipeline execution."""
    WARMUP = "warmup"
    STEADY_STATE = "steady_state"
    COOLDOWN = "cooldown"
    FORWARD = "forward"
    BACKWARD = "backward"
    IDLE = "idle"


@dataclass
class MicroBatchTiming:
    """
    Timing record for a single micro-batch through one stage.

    Attributes:
        micro_batch_id: ID of the micro-batch.
        stage_id: Pipeline stage ID.
        step: Training step.
        forward_start: Forward pass start time.
        forward_end: Forward pass end time.
        backward_start: Backward pass start time.
        backward_end: Backward pass end time.
        recv_activation_time_ms: Time waiting for activation from previous stage.
        send_activation_time_ms: Time sending activation to next stage.
        recv_gradient_time_ms: Time waiting for gradient from next stage.
        send_gradient_time_ms: Time sending gradient to previous stage.
    """
    micro_batch_id: int
    stage_id: int
    step: int = 0
    forward_start: float = 0.0
    forward_end: float = 0.0
    backward_start: float = 0.0
    backward_end: float = 0.0
    recv_activation_time_ms: float = 0.0
    send_activation_time_ms: float = 0.0
    recv_gradient_time_ms: float = 0.0
    send_gradient_time_ms: float = 0.0

    @property
    def forward_time_ms(self) -> float:
        """Forward pass duration in ms."""
        if self.forward_end > 0 and self.forward_start > 0:
            return (self.forward_end - self.forward_start) * 1000
        return 0.0

    @property
    def backward_time_ms(self) -> float:
        """Backward pass duration in ms."""
        if self.backward_end > 0 and self.backward_start > 0:
            return (self.backward_end - self.backward_start) * 1000
        return 0.0

    @property
    def total_compute_time_ms(self) -> float:
        """Total compute time (forward + backward)."""
        return self.forward_time_ms + self.backward_time_ms

    @property
    def total_comm_time_ms(self) -> float:
        """Total communication time."""
        return (self.recv_activation_time_ms + self.send_activation_time_ms +
                self.recv_gradient_time_ms + self.send_gradient_time_ms)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "micro_batch_id": self.micro_batch_id,
            "stage_id": self.stage_id,
            "step": self.step,
            "forward_time_ms": self.forward_time_ms,
            "backward_time_ms": self.backward_time_ms,
            "total_compute_ms": self.total_compute_time_ms,
            "recv_activation_ms": self.recv_activation_time_ms,
            "send_activation_ms": self.send_activation_time_ms,
            "recv_gradient_ms": self.recv_gradient_time_ms,
            "send_gradient_ms": self.send_gradient_time_ms,
            "total_comm_ms": self.total_comm_time_ms,
        }


@dataclass
class StageStats:
    """
    Aggregated statistics for a pipeline stage.
    """
    stage_id: int
    num_micro_batches: int = 0

    # Forward stats
    total_forward_time_ms: float = 0.0
    avg_forward_time_ms: float = 0.0
    min_forward_time_ms: float = float('inf')
    max_forward_time_ms: float = 0.0

    # Backward stats
    total_backward_time_ms: float = 0.0
    avg_backward_time_ms: float = 0.0
    min_backward_time_ms: float = float('inf')
    max_backward_time_ms: float = 0.0

    # Communication stats
    total_recv_activation_ms: float = 0.0
    total_send_activation_ms: float = 0.0
    total_recv_gradient_ms: float = 0.0
    total_send_gradient_ms: float = 0.0

    # Idle time tracking
    total_idle_time_ms: float = 0.0

    def update(self, timing: MicroBatchTiming):
        """Update stats with a micro-batch timing."""
        self.num_micro_batches += 1

        # Forward
        fwd = timing.forward_time_ms
        self.total_forward_time_ms += fwd
        self.avg_forward_time_ms = self.total_forward_time_ms / self.num_micro_batches
        self.min_forward_time_ms = min(self.min_forward_time_ms, fwd) if fwd > 0 else self.min_forward_time_ms
        self.max_forward_time_ms = max(self.max_forward_time_ms, fwd)

        # Backward
        bwd = timing.backward_time_ms
        self.total_backward_time_ms += bwd
        self.avg_backward_time_ms = self.total_backward_time_ms / self.num_micro_batches
        self.min_backward_time_ms = min(self.min_backward_time_ms, bwd) if bwd > 0 else self.min_backward_time_ms
        self.max_backward_time_ms = max(self.max_backward_time_ms, bwd)

        # Communication
        self.total_recv_activation_ms += timing.recv_activation_time_ms
        self.total_send_activation_ms += timing.send_activation_time_ms
        self.total_recv_gradient_ms += timing.recv_gradient_time_ms
        self.total_send_gradient_ms += timing.send_gradient_time_ms

    @property
    def total_compute_time_ms(self) -> float:
        """Total compute time across all micro-batches."""
        return self.total_forward_time_ms + self.total_backward_time_ms

    @property
    def total_comm_time_ms(self) -> float:
        """Total communication time."""
        return (self.total_recv_activation_ms + self.total_send_activation_ms +
                self.total_recv_gradient_ms + self.total_send_gradient_ms)

    @property
    def compute_efficiency(self) -> float:
        """Ratio of compute time to total time."""
        total = self.total_compute_time_ms + self.total_comm_time_ms + self.total_idle_time_ms
        if total > 0:
            return self.total_compute_time_ms / total
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "stage_id": self.stage_id,
            "num_micro_batches": self.num_micro_batches,
            "forward": {
                "total_ms": self.total_forward_time_ms,
                "avg_ms": self.avg_forward_time_ms,
                "min_ms": self.min_forward_time_ms if self.min_forward_time_ms != float('inf') else 0,
                "max_ms": self.max_forward_time_ms,
            },
            "backward": {
                "total_ms": self.total_backward_time_ms,
                "avg_ms": self.avg_backward_time_ms,
                "min_ms": self.min_backward_time_ms if self.min_backward_time_ms != float('inf') else 0,
                "max_ms": self.max_backward_time_ms,
            },
            "communication": {
                "recv_activation_ms": self.total_recv_activation_ms,
                "send_activation_ms": self.total_send_activation_ms,
                "recv_gradient_ms": self.total_recv_gradient_ms,
                "send_gradient_ms": self.total_send_gradient_ms,
                "total_ms": self.total_comm_time_ms,
            },
            "idle_time_ms": self.total_idle_time_ms,
            "compute_efficiency_pct": self.compute_efficiency * 100,
        }


@dataclass
class StepPipelineMetrics:
    """
    Pipeline metrics for a single training step.
    """
    step: int
    num_stages: int
    num_micro_batches: int
    schedule_type: str = "unknown"

    # Timing
    step_start_time: float = 0.0
    step_end_time: float = 0.0
    total_step_time_ms: float = 0.0

    # Bubble analysis
    bubble_time_ms: float = 0.0
    bubble_ratio: float = 0.0

    # Per-stage stats
    stage_stats: Dict[int, StageStats] = field(default_factory=dict)

    # Micro-batch timings
    micro_batch_timings: List[MicroBatchTiming] = field(default_factory=list)

    def compute_bubble_ratio(self):
        """
        Compute pipeline bubble ratio.

        Bubble ratio = (Total time - Ideal time) / Total time

        Where ideal time assumes no pipeline overhead (all stages
        running continuously).
        """
        if self.total_step_time_ms <= 0 or self.num_stages <= 1:
            self.bubble_ratio = 0.0
            return

        # Ideal time: longest stage compute × (num_micro_batches + num_stages - 1)
        # divided by num_stages (perfect parallelization)
        max_stage_compute = max(
            (s.total_compute_time_ms for s in self.stage_stats.values()),
            default=0
        )

        if max_stage_compute <= 0:
            self.bubble_ratio = 0.0
            return

        # Ideal pipeline time (with no bubble)
        # Each micro-batch takes max_stage_compute/num_micro_batches on average
        avg_compute_per_mb = max_stage_compute / max(self.num_micro_batches, 1)
        ideal_time = avg_compute_per_mb * (self.num_micro_batches + self.num_stages - 1)

        # Actual time
        actual_time = self.total_step_time_ms

        # Bubble is the overhead beyond ideal
        self.bubble_time_ms = max(0, actual_time - ideal_time)
        self.bubble_ratio = self.bubble_time_ms / max(actual_time, 1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        self.compute_bubble_ratio()
        return {
            "step": self.step,
            "num_stages": self.num_stages,
            "num_micro_batches": self.num_micro_batches,
            "schedule_type": self.schedule_type,
            "total_step_time_ms": self.total_step_time_ms,
            "bubble_time_ms": self.bubble_time_ms,
            "bubble_ratio_pct": self.bubble_ratio * 100,
            "stages": {
                stage_id: stats.to_dict()
                for stage_id, stats in self.stage_stats.items()
            },
        }


class PipelineProfiler:
    """
    Profiles pipeline parallelism execution.

    Tracks per-stage timing, bubble ratio, and provides detailed
    analysis of pipeline efficiency.
    """

    def __init__(
        self,
        num_stages: int = 1,
        stage_id: int = 0,
        num_micro_batches: int = 1,
        schedule_type: str = "unknown",
        enabled: bool = True,
    ):
        """
        Initialize pipeline profiler.

        Args:
            num_stages: Total number of pipeline stages.
            stage_id: This rank's stage ID.
            num_micro_batches: Number of micro-batches per step.
            schedule_type: Pipeline schedule type (gpipe, 1f1b).
            enabled: Whether profiling is enabled.
        """
        self.num_stages = num_stages
        self.stage_id = stage_id
        self.num_micro_batches = num_micro_batches
        self.schedule_type = schedule_type
        self.enabled = enabled

        # Current step tracking
        self._current_step = 0
        self._current_metrics: Optional[StepPipelineMetrics] = None

        # Active micro-batch timings
        self._active_timings: Dict[int, MicroBatchTiming] = {}

        # History
        self._step_history: List[StepPipelineMetrics] = []
        self._max_history = 1000

        # Aggregated stage stats
        self._aggregated_stats: Dict[int, StageStats] = defaultdict(
            lambda: StageStats(stage_id=self.stage_id)
        )

        # Lock for thread safety
        self._lock = threading.Lock()

        # CUDA events for timing
        self._cuda_events: Dict[str, torch.cuda.Event] = {}

    def configure(
        self,
        num_stages: int,
        stage_id: int,
        num_micro_batches: int,
        schedule_type: str,
    ):
        """Update configuration."""
        self.num_stages = num_stages
        self.stage_id = stage_id
        self.num_micro_batches = num_micro_batches
        self.schedule_type = schedule_type

    def start_step(self, step: int):
        """Start profiling a new training step."""
        if not self.enabled:
            return

        with self._lock:
            self._current_step = step
            self._current_metrics = StepPipelineMetrics(
                step=step,
                num_stages=self.num_stages,
                num_micro_batches=self.num_micro_batches,
                schedule_type=self.schedule_type,
                step_start_time=time.perf_counter(),
            )
            self._current_metrics.stage_stats[self.stage_id] = StageStats(
                stage_id=self.stage_id
            )
            self._active_timings.clear()

    def end_step(self) -> Optional[StepPipelineMetrics]:
        """End profiling for the current step."""
        if not self.enabled or self._current_metrics is None:
            return None

        with self._lock:
            self._current_metrics.step_end_time = time.perf_counter()
            self._current_metrics.total_step_time_ms = (
                (self._current_metrics.step_end_time -
                 self._current_metrics.step_start_time) * 1000
            )
            self._current_metrics.compute_bubble_ratio()

            # Store in history
            if len(self._step_history) >= self._max_history:
                self._step_history.pop(0)
            self._step_history.append(self._current_metrics)

            metrics = self._current_metrics
            self._current_metrics = None
            return metrics

    @contextmanager
    def track_forward(self, micro_batch_id: int):
        """Track forward pass for a micro-batch."""
        if not self.enabled:
            yield
            return

        timing = self._get_or_create_timing(micro_batch_id)
        timing.forward_start = time.perf_counter()

        try:
            yield
        finally:
            timing.forward_end = time.perf_counter()
            self._update_stage_stats(timing)

    @contextmanager
    def track_backward(self, micro_batch_id: int):
        """Track backward pass for a micro-batch."""
        if not self.enabled:
            yield
            return

        timing = self._get_or_create_timing(micro_batch_id)
        timing.backward_start = time.perf_counter()

        try:
            yield
        finally:
            timing.backward_end = time.perf_counter()
            self._update_stage_stats(timing)

    def record_recv_activation(self, micro_batch_id: int, duration_ms: float):
        """Record time spent receiving activation from previous stage."""
        if not self.enabled:
            return
        timing = self._get_or_create_timing(micro_batch_id)
        timing.recv_activation_time_ms += duration_ms

    def record_send_activation(self, micro_batch_id: int, duration_ms: float):
        """Record time spent sending activation to next stage."""
        if not self.enabled:
            return
        timing = self._get_or_create_timing(micro_batch_id)
        timing.send_activation_time_ms += duration_ms

    def record_recv_gradient(self, micro_batch_id: int, duration_ms: float):
        """Record time spent receiving gradient from next stage."""
        if not self.enabled:
            return
        timing = self._get_or_create_timing(micro_batch_id)
        timing.recv_gradient_time_ms += duration_ms

    def record_send_gradient(self, micro_batch_id: int, duration_ms: float):
        """Record time spent sending gradient to previous stage."""
        if not self.enabled:
            return
        timing = self._get_or_create_timing(micro_batch_id)
        timing.send_gradient_time_ms += duration_ms

    def _get_or_create_timing(self, micro_batch_id: int) -> MicroBatchTiming:
        """Get or create timing record for a micro-batch."""
        with self._lock:
            if micro_batch_id not in self._active_timings:
                self._active_timings[micro_batch_id] = MicroBatchTiming(
                    micro_batch_id=micro_batch_id,
                    stage_id=self.stage_id,
                    step=self._current_step,
                )
            return self._active_timings[micro_batch_id]

    def _update_stage_stats(self, timing: MicroBatchTiming):
        """Update stage statistics with timing data."""
        with self._lock:
            if self._current_metrics is not None:
                if self.stage_id not in self._current_metrics.stage_stats:
                    self._current_metrics.stage_stats[self.stage_id] = StageStats(
                        stage_id=self.stage_id
                    )
                # Note: we update stats when forward/backward complete
                # Actual update happens at end_step

            # Update aggregated stats
            self._aggregated_stats[self.stage_id].update(timing)

    def get_step_metrics(self, step: int) -> Optional[StepPipelineMetrics]:
        """Get metrics for a specific step."""
        with self._lock:
            for m in self._step_history:
                if m.step == step:
                    return m
        return None

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of pipeline profiling.

        Returns:
            Dictionary with summary statistics.
        """
        with self._lock:
            if not self._step_history:
                return {
                    "num_steps": 0,
                    "avg_bubble_ratio_pct": 0,
                    "avg_step_time_ms": 0,
                }

            bubble_ratios = [m.bubble_ratio for m in self._step_history]
            step_times = [m.total_step_time_ms for m in self._step_history]

            return {
                "num_stages": self.num_stages,
                "stage_id": self.stage_id,
                "num_micro_batches": self.num_micro_batches,
                "schedule_type": self.schedule_type,
                "num_steps_profiled": len(self._step_history),
                "bubble_analysis": {
                    "avg_bubble_ratio_pct": (sum(bubble_ratios) / len(bubble_ratios)) * 100,
                    "min_bubble_ratio_pct": min(bubble_ratios) * 100,
                    "max_bubble_ratio_pct": max(bubble_ratios) * 100,
                    "avg_bubble_time_ms": sum(m.bubble_time_ms for m in self._step_history) / len(self._step_history),
                },
                "timing": {
                    "avg_step_time_ms": sum(step_times) / len(step_times),
                    "min_step_time_ms": min(step_times),
                    "max_step_time_ms": max(step_times),
                },
                "stage_stats": {
                    stage_id: stats.to_dict()
                    for stage_id, stats in self._aggregated_stats.items()
                },
            }

    def get_timeline(self, step: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get timeline of micro-batch executions for visualization.

        Args:
            step: Specific step to get timeline for, or None for latest.

        Returns:
            List of timeline events.
        """
        with self._lock:
            if step is not None:
                metrics = self.get_step_metrics(step)
            elif self._step_history:
                metrics = self._step_history[-1]
            else:
                return []

            if metrics is None:
                return []

            timeline = []
            for timing in self._active_timings.values():
                if timing.forward_start > 0:
                    timeline.append({
                        "type": "forward",
                        "micro_batch_id": timing.micro_batch_id,
                        "stage_id": timing.stage_id,
                        "start_time": timing.forward_start,
                        "end_time": timing.forward_end,
                        "duration_ms": timing.forward_time_ms,
                    })
                if timing.backward_start > 0:
                    timeline.append({
                        "type": "backward",
                        "micro_batch_id": timing.micro_batch_id,
                        "stage_id": timing.stage_id,
                        "start_time": timing.backward_start,
                        "end_time": timing.backward_end,
                        "duration_ms": timing.backward_time_ms,
                    })

            # Sort by start time
            timeline.sort(key=lambda x: x["start_time"])
            return timeline

    def reset(self):
        """Reset all profiling data."""
        with self._lock:
            self._step_history.clear()
            self._active_timings.clear()
            self._aggregated_stats.clear()
            self._current_metrics = None

    def to_dict(self) -> Dict[str, Any]:
        """Export all data as dictionary."""
        return {
            "config": {
                "num_stages": self.num_stages,
                "stage_id": self.stage_id,
                "num_micro_batches": self.num_micro_batches,
                "schedule_type": self.schedule_type,
                "enabled": self.enabled,
            },
            "summary": self.get_summary(),
            "recent_steps": [
                m.to_dict() for m in self._step_history[-100:]
            ],
        }

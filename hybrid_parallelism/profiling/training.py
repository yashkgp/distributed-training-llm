"""
Training Profiler.

High-level profiler for tracking training performance:
- Step timing and throughput
- Forward/backward/optimizer breakdown
- Memory usage over time
- Loss and gradient statistics
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from contextlib import contextmanager
import time
import threading
from collections import deque

import torch


@dataclass
class StepTiming:
    """
    Timing breakdown for a single training step.
    """
    step: int
    total_time_ms: float = 0.0
    forward_time_ms: float = 0.0
    backward_time_ms: float = 0.0
    optimizer_time_ms: float = 0.0
    data_loading_time_ms: float = 0.0
    gradient_sync_time_ms: float = 0.0
    gradient_clip_time_ms: float = 0.0
    other_time_ms: float = 0.0

    # Compute breakdown
    attention_time_ms: float = 0.0
    ffn_time_ms: float = 0.0
    embedding_time_ms: float = 0.0
    loss_time_ms: float = 0.0

    # Batch info
    batch_size: int = 0
    seq_length: int = 0
    tokens_processed: int = 0

    @property
    def compute_time_ms(self) -> float:
        """Total compute time (forward + backward)."""
        return self.forward_time_ms + self.backward_time_ms

    @property
    def overhead_time_ms(self) -> float:
        """Non-compute overhead."""
        return self.total_time_ms - self.compute_time_ms

    @property
    def compute_efficiency(self) -> float:
        """Ratio of compute to total time."""
        if self.total_time_ms > 0:
            return self.compute_time_ms / self.total_time_ms
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "step": self.step,
            "total_time_ms": self.total_time_ms,
            "forward_time_ms": self.forward_time_ms,
            "backward_time_ms": self.backward_time_ms,
            "optimizer_time_ms": self.optimizer_time_ms,
            "data_loading_time_ms": self.data_loading_time_ms,
            "gradient_sync_time_ms": self.gradient_sync_time_ms,
            "gradient_clip_time_ms": self.gradient_clip_time_ms,
            "compute_time_ms": self.compute_time_ms,
            "overhead_time_ms": self.overhead_time_ms,
            "compute_efficiency_pct": self.compute_efficiency * 100,
            "tokens_processed": self.tokens_processed,
            "tokens_per_second": self.tokens_processed / (self.total_time_ms / 1000) if self.total_time_ms > 0 else 0,
        }


@dataclass
class TrainingMetrics:
    """
    Metrics for a training step including loss and gradients.
    """
    step: int
    loss: float = 0.0
    aux_loss: float = 0.0
    learning_rate: float = 0.0
    gradient_norm: float = 0.0
    gradient_norm_clipped: float = 0.0
    tokens_seen: int = 0

    # Memory at this step
    memory_allocated_gb: float = 0.0
    memory_reserved_gb: float = 0.0

    # Gradient statistics
    grad_min: float = 0.0
    grad_max: float = 0.0
    grad_mean: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "step": self.step,
            "loss": self.loss,
            "aux_loss": self.aux_loss,
            "learning_rate": self.learning_rate,
            "gradient_norm": self.gradient_norm,
            "gradient_norm_clipped": self.gradient_norm_clipped,
            "tokens_seen": self.tokens_seen,
            "memory_allocated_gb": self.memory_allocated_gb,
            "memory_reserved_gb": self.memory_reserved_gb,
        }


@dataclass
class ThroughputStats:
    """
    Throughput statistics over a window of steps.
    """
    window_size: int = 0
    tokens_per_second: float = 0.0
    samples_per_second: float = 0.0
    steps_per_second: float = 0.0
    avg_step_time_ms: float = 0.0
    min_step_time_ms: float = float('inf')
    max_step_time_ms: float = 0.0

    # MFU (Model FLOPS Utilization) if computable
    mfu_percent: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "window_size": self.window_size,
            "tokens_per_second": self.tokens_per_second,
            "samples_per_second": self.samples_per_second,
            "steps_per_second": self.steps_per_second,
            "avg_step_time_ms": self.avg_step_time_ms,
            "min_step_time_ms": self.min_step_time_ms if self.min_step_time_ms != float('inf') else 0,
            "max_step_time_ms": self.max_step_time_ms,
            "mfu_percent": self.mfu_percent,
        }


class TrainingProfiler:
    """
    Profiles training performance at a high level.

    Tracks throughput, step timing breakdown, and training metrics.
    Provides moving averages and statistics over configurable windows.
    """

    def __init__(
        self,
        enabled: bool = True,
        history_size: int = 10000,
        throughput_window: int = 50,
        model_flops: Optional[int] = None,
        gpu_peak_flops: Optional[int] = None,
    ):
        """
        Initialize training profiler.

        Args:
            enabled: Whether profiling is enabled.
            history_size: Maximum number of steps to keep in history.
            throughput_window: Number of steps for throughput averaging.
            model_flops: Estimated FLOPs per forward pass (for MFU).
            gpu_peak_flops: Peak GPU FLOPs (for MFU).
        """
        self.enabled = enabled
        self.history_size = history_size
        self.throughput_window = throughput_window
        self.model_flops = model_flops
        self.gpu_peak_flops = gpu_peak_flops

        # Current step state
        self._current_step = 0
        self._current_timing: Optional[StepTiming] = None
        self._current_metrics: Optional[TrainingMetrics] = None

        # Phase timing
        self._phase_start_times: Dict[str, float] = {}

        # History
        self._timing_history: deque = deque(maxlen=history_size)
        self._metrics_history: deque = deque(maxlen=history_size)

        # Running totals
        self._total_tokens = 0
        self._total_samples = 0
        self._training_start_time: Optional[float] = None

        # Lock
        self._lock = threading.Lock()

    def start_training(self):
        """Mark the start of training."""
        self._training_start_time = time.perf_counter()

    def start_step(self, step: int, batch_size: int = 0, seq_length: int = 0):
        """
        Start timing a new training step.

        Args:
            step: Step number.
            batch_size: Batch size for this step.
            seq_length: Sequence length.
        """
        if not self.enabled:
            return

        with self._lock:
            self._current_step = step
            self._current_timing = StepTiming(
                step=step,
                batch_size=batch_size,
                seq_length=seq_length,
                tokens_processed=batch_size * seq_length,
            )
            self._current_metrics = TrainingMetrics(step=step)
            self._phase_start_times["step"] = time.perf_counter()

    def end_step(
        self,
        loss: float = 0.0,
        aux_loss: float = 0.0,
        learning_rate: float = 0.0,
        gradient_norm: float = 0.0,
        tokens_seen: int = 0,
    ) -> Optional[StepTiming]:
        """
        End timing for the current step.

        Args:
            loss: Training loss.
            aux_loss: Auxiliary loss (e.g., MoE load balancing).
            learning_rate: Current learning rate.
            gradient_norm: Gradient norm before clipping.
            tokens_seen: Total tokens seen so far.

        Returns:
            StepTiming for this step.
        """
        if not self.enabled or self._current_timing is None:
            return None

        with self._lock:
            end_time = time.perf_counter()
            start_time = self._phase_start_times.get("step", end_time)
            self._current_timing.total_time_ms = (end_time - start_time) * 1000

            # Update metrics
            self._current_metrics.loss = loss
            self._current_metrics.aux_loss = aux_loss
            self._current_metrics.learning_rate = learning_rate
            self._current_metrics.gradient_norm = gradient_norm
            self._current_metrics.tokens_seen = tokens_seen

            # Memory stats
            if torch.cuda.is_available():
                self._current_metrics.memory_allocated_gb = (
                    torch.cuda.memory_allocated() / (1024 ** 3)
                )
                self._current_metrics.memory_reserved_gb = (
                    torch.cuda.memory_reserved() / (1024 ** 3)
                )

            # Store history
            self._timing_history.append(self._current_timing)
            self._metrics_history.append(self._current_metrics)

            # Update totals
            self._total_tokens += self._current_timing.tokens_processed
            self._total_samples += self._current_timing.batch_size

            timing = self._current_timing
            self._current_timing = None
            self._current_metrics = None
            return timing

    @contextmanager
    def track_phase(self, phase: str):
        """
        Context manager to track a training phase.

        Args:
            phase: Phase name (forward, backward, optimizer, etc.)

        Example:
            with profiler.track_phase("forward"):
                output = model(input)
        """
        if not self.enabled:
            yield
            return

        start_time = time.perf_counter()
        try:
            yield
        finally:
            duration_ms = (time.perf_counter() - start_time) * 1000
            self._record_phase_time(phase, duration_ms)

    def _record_phase_time(self, phase: str, duration_ms: float):
        """Record time for a phase."""
        if self._current_timing is None:
            return

        phase_map = {
            "forward": "forward_time_ms",
            "backward": "backward_time_ms",
            "optimizer": "optimizer_time_ms",
            "data_loading": "data_loading_time_ms",
            "gradient_sync": "gradient_sync_time_ms",
            "gradient_clip": "gradient_clip_time_ms",
            "attention": "attention_time_ms",
            "ffn": "ffn_time_ms",
            "embedding": "embedding_time_ms",
            "loss": "loss_time_ms",
        }

        attr = phase_map.get(phase)
        if attr and hasattr(self._current_timing, attr):
            setattr(self._current_timing, attr,
                    getattr(self._current_timing, attr) + duration_ms)

    def record_phase_time(self, phase: str, duration_ms: float):
        """Directly record time for a phase."""
        if not self.enabled:
            return
        with self._lock:
            self._record_phase_time(phase, duration_ms)

    def get_throughput_stats(self, window: Optional[int] = None) -> ThroughputStats:
        """
        Get throughput statistics over a window of recent steps.

        Args:
            window: Number of steps to average over (default: throughput_window).

        Returns:
            ThroughputStats object.
        """
        window = window or self.throughput_window

        with self._lock:
            timings = list(self._timing_history)[-window:]

        if not timings:
            return ThroughputStats()

        total_time_ms = sum(t.total_time_ms for t in timings)
        total_tokens = sum(t.tokens_processed for t in timings)
        total_samples = sum(t.batch_size for t in timings)
        step_times = [t.total_time_ms for t in timings]

        stats = ThroughputStats(
            window_size=len(timings),
            avg_step_time_ms=total_time_ms / len(timings),
            min_step_time_ms=min(step_times),
            max_step_time_ms=max(step_times),
        )

        if total_time_ms > 0:
            stats.tokens_per_second = total_tokens / (total_time_ms / 1000)
            stats.samples_per_second = total_samples / (total_time_ms / 1000)
            stats.steps_per_second = len(timings) / (total_time_ms / 1000)

        # Compute MFU if we have the necessary info
        if self.model_flops and self.gpu_peak_flops and total_time_ms > 0:
            # FLOPs per step (forward + backward = 3x forward)
            flops_per_step = self.model_flops * 3
            achieved_flops = (flops_per_step * len(timings)) / (total_time_ms / 1000)
            stats.mfu_percent = (achieved_flops / self.gpu_peak_flops) * 100

        return stats

    def get_timing_breakdown(self, window: Optional[int] = None) -> Dict[str, Any]:
        """
        Get average timing breakdown over recent steps.

        Args:
            window: Number of steps to average over.

        Returns:
            Dictionary with timing breakdown.
        """
        window = window or self.throughput_window

        with self._lock:
            timings = list(self._timing_history)[-window:]

        if not timings:
            return {}

        n = len(timings)

        breakdown = {
            "num_steps": n,
            "total_time_ms": sum(t.total_time_ms for t in timings) / n,
            "forward_time_ms": sum(t.forward_time_ms for t in timings) / n,
            "backward_time_ms": sum(t.backward_time_ms for t in timings) / n,
            "optimizer_time_ms": sum(t.optimizer_time_ms for t in timings) / n,
            "gradient_sync_time_ms": sum(t.gradient_sync_time_ms for t in timings) / n,
            "gradient_clip_time_ms": sum(t.gradient_clip_time_ms for t in timings) / n,
            "data_loading_time_ms": sum(t.data_loading_time_ms for t in timings) / n,
        }

        # Compute percentages
        total = breakdown["total_time_ms"]
        if total > 0:
            breakdown["forward_pct"] = (breakdown["forward_time_ms"] / total) * 100
            breakdown["backward_pct"] = (breakdown["backward_time_ms"] / total) * 100
            breakdown["optimizer_pct"] = (breakdown["optimizer_time_ms"] / total) * 100
            breakdown["gradient_sync_pct"] = (breakdown["gradient_sync_time_ms"] / total) * 100
            breakdown["compute_pct"] = (
                (breakdown["forward_time_ms"] + breakdown["backward_time_ms"]) / total
            ) * 100

        return breakdown

    def get_loss_stats(self, window: Optional[int] = None) -> Dict[str, Any]:
        """
        Get loss statistics over recent steps.

        Args:
            window: Number of steps to average over.

        Returns:
            Dictionary with loss statistics.
        """
        window = window or self.throughput_window

        with self._lock:
            metrics = list(self._metrics_history)[-window:]

        if not metrics:
            return {}

        losses = [m.loss for m in metrics if m.loss > 0]
        grad_norms = [m.gradient_norm for m in metrics if m.gradient_norm > 0]

        return {
            "num_steps": len(metrics),
            "avg_loss": sum(losses) / len(losses) if losses else 0,
            "min_loss": min(losses) if losses else 0,
            "max_loss": max(losses) if losses else 0,
            "latest_loss": losses[-1] if losses else 0,
            "avg_grad_norm": sum(grad_norms) / len(grad_norms) if grad_norms else 0,
            "max_grad_norm": max(grad_norms) if grad_norms else 0,
        }

    def get_memory_stats(self, window: Optional[int] = None) -> Dict[str, Any]:
        """
        Get memory statistics over recent steps.

        Args:
            window: Number of steps to average over.

        Returns:
            Dictionary with memory statistics.
        """
        window = window or self.throughput_window

        with self._lock:
            metrics = list(self._metrics_history)[-window:]

        if not metrics:
            return {}

        allocated = [m.memory_allocated_gb for m in metrics]
        reserved = [m.memory_reserved_gb for m in metrics]

        stats = {
            "num_steps": len(metrics),
            "avg_allocated_gb": sum(allocated) / len(allocated),
            "max_allocated_gb": max(allocated),
            "avg_reserved_gb": sum(reserved) / len(reserved),
            "max_reserved_gb": max(reserved),
        }

        # Peak memory from PyTorch
        if torch.cuda.is_available():
            stats["peak_allocated_gb"] = torch.cuda.max_memory_allocated() / (1024 ** 3)
            stats["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / (1024 ** 3)

        return stats

    def get_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive training summary.

        Returns:
            Dictionary with full training summary.
        """
        elapsed_time = 0
        if self._training_start_time:
            elapsed_time = time.perf_counter() - self._training_start_time

        return {
            "total_steps": len(self._timing_history),
            "total_tokens": self._total_tokens,
            "total_samples": self._total_samples,
            "elapsed_time_s": elapsed_time,
            "overall_tokens_per_second": (
                self._total_tokens / elapsed_time if elapsed_time > 0 else 0
            ),
            "throughput": self.get_throughput_stats().to_dict(),
            "timing_breakdown": self.get_timing_breakdown(),
            "loss_stats": self.get_loss_stats(),
            "memory_stats": self.get_memory_stats(),
        }

    def get_step_history(
        self,
        start_step: Optional[int] = None,
        end_step: Optional[int] = None,
        last_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get step timing history.

        Args:
            start_step: Starting step (inclusive).
            end_step: Ending step (exclusive).
            last_n: Return only last N steps.

        Returns:
            List of step timing dictionaries.
        """
        with self._lock:
            timings = list(self._timing_history)

        if start_step is not None:
            timings = [t for t in timings if t.step >= start_step]
        if end_step is not None:
            timings = [t for t in timings if t.step < end_step]
        if last_n is not None:
            timings = timings[-last_n:]

        return [t.to_dict() for t in timings]

    def reset(self):
        """Reset all profiling data."""
        with self._lock:
            self._timing_history.clear()
            self._metrics_history.clear()
            self._total_tokens = 0
            self._total_samples = 0
            self._current_timing = None
            self._current_metrics = None
            self._training_start_time = None

    def to_dict(self) -> Dict[str, Any]:
        """Export all data as dictionary."""
        return {
            "config": {
                "enabled": self.enabled,
                "history_size": self.history_size,
                "throughput_window": self.throughput_window,
            },
            "summary": self.get_summary(),
            "step_history": self.get_step_history(last_n=1000),
        }

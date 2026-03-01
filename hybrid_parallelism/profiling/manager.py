"""
Profiler Manager.

Central coordinator for all profiling subsystems. Provides a unified
interface for GPU metrics, communication profiling, pipeline analysis,
and training performance tracking.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from contextlib import contextmanager
from pathlib import Path
import json
import time
import threading

import torch

from .gpu_metrics import GPUMetricsProfiler
from .communication import CommunicationProfiler, CommOperation, CommContext
from .pipeline import PipelineProfiler
from .training import TrainingProfiler
from .events import EventBuffer, ProfilerEvent, EventType


@dataclass
class ProfilerConfig:
    """
    Configuration for the profiler manager.

    Attributes:
        enabled: Master switch for all profiling.
        gpu_metrics_enabled: Enable GPU metrics collection.
        gpu_sample_interval_ms: GPU sampling interval in ms.
        communication_enabled: Enable communication profiling.
        pipeline_enabled: Enable pipeline profiling.
        training_enabled: Enable training profiling.
        use_cuda_events: Use CUDA events for accurate timing.
        max_events: Maximum events to buffer.
        export_format: Default export format (json, tensorboard).
        auto_export: Automatically export at end of training.
        export_path: Path for auto-export.
    """
    enabled: bool = True
    gpu_metrics_enabled: bool = True
    gpu_sample_interval_ms: float = 100.0
    communication_enabled: bool = True
    pipeline_enabled: bool = True
    training_enabled: bool = True
    use_cuda_events: bool = True
    max_events: int = 100000
    export_format: str = "json"
    auto_export: bool = False
    export_path: str = "profiling_results"


class ProfilerManager:
    """
    Central manager for all profiling subsystems.

    Provides a unified interface for:
    - GPU hardware metrics (utilization, memory, temperature)
    - Communication profiling (collective operations timing)
    - Pipeline parallelism analysis (bubble ratio, stage timing)
    - Training performance (throughput, timing breakdown)

    Usage:
        profiler = ProfilerManager.get_instance()
        profiler.initialize(config)

        # During training
        profiler.start_step(step)
        with profiler.track_forward():
            output = model(input)
        with profiler.track_backward():
            loss.backward()
        profiler.end_step(loss=loss.item())

        # Export results
        profiler.export("results.json")
    """

    _instance: Optional["ProfilerManager"] = None
    _lock = threading.Lock()

    def __init__(self):
        """Initialize profiler manager (use get_instance() for singleton)."""
        self.config = ProfilerConfig()

        # Sub-profilers
        self.gpu_profiler: Optional[GPUMetricsProfiler] = None
        self.comm_profiler: Optional[CommunicationProfiler] = None
        self.pipeline_profiler: Optional[PipelineProfiler] = None
        self.training_profiler: Optional[TrainingProfiler] = None

        # Event buffer
        self.event_buffer = EventBuffer(max_size=100000)

        # State
        self._initialized = False
        self._current_step = 0
        self._rank = 0
        self._world_size = 1

        # Timing state
        self._step_start_time = 0.0
        self._phase_timers: Dict[str, float] = {}

    @classmethod
    def get_instance(cls) -> "ProfilerManager":
        """Get the singleton profiler manager instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """Reset the singleton instance (for testing)."""
        with cls._lock:
            if cls._instance is not None:
                cls._instance.shutdown()
            cls._instance = None

    def initialize(
        self,
        config: Optional[ProfilerConfig] = None,
        rank: int = 0,
        world_size: int = 1,
        # Pipeline config
        num_stages: int = 1,
        stage_id: int = 0,
        num_micro_batches: int = 1,
        pipeline_schedule: str = "gpipe",
        # Model info for MFU
        model_flops: Optional[int] = None,
        gpu_peak_flops: Optional[int] = None,
    ):
        """
        Initialize all profiling subsystems.

        Args:
            config: Profiler configuration.
            rank: Global rank of this process.
            world_size: Total number of processes.
            num_stages: Number of pipeline stages.
            stage_id: This process's pipeline stage.
            num_micro_batches: Micro-batches per step.
            pipeline_schedule: Pipeline schedule type.
            model_flops: Model FLOPs for MFU calculation.
            gpu_peak_flops: Peak GPU FLOPs for MFU calculation.
        """
        if self._initialized:
            return

        self.config = config or ProfilerConfig()
        self._rank = rank
        self._world_size = world_size

        if not self.config.enabled:
            self._initialized = True
            return

        # Initialize GPU profiler
        if self.config.gpu_metrics_enabled:
            gpu_ids = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            self.gpu_profiler = GPUMetricsProfiler(
                gpu_ids=gpu_ids,
                sample_interval_ms=self.config.gpu_sample_interval_ms,
                enable_background_collection=True,
            )
            self.gpu_profiler.initialize()
            self.gpu_profiler.start_background_collection()

        # Initialize communication profiler
        if self.config.communication_enabled:
            self.comm_profiler = CommunicationProfiler(
                enabled=True,
                use_cuda_events=self.config.use_cuda_events,
            )

        # Initialize pipeline profiler
        if self.config.pipeline_enabled:
            self.pipeline_profiler = PipelineProfiler(
                num_stages=num_stages,
                stage_id=stage_id,
                num_micro_batches=num_micro_batches,
                schedule_type=pipeline_schedule,
                enabled=True,
            )

        # Initialize training profiler
        if self.config.training_enabled:
            self.training_profiler = TrainingProfiler(
                enabled=True,
                model_flops=model_flops,
                gpu_peak_flops=gpu_peak_flops,
            )
            self.training_profiler.start_training()

        self._initialized = True

    def shutdown(self):
        """Shutdown all profiling subsystems."""
        if self.config.auto_export:
            self.export(self.config.export_path)

        if self.gpu_profiler:
            self.gpu_profiler.shutdown()

        self._initialized = False

    def start_step(
        self,
        step: int,
        batch_size: int = 0,
        seq_length: int = 0,
    ):
        """
        Start profiling a new training step.

        Args:
            step: Training step number.
            batch_size: Batch size for this step.
            seq_length: Sequence length.
        """
        if not self.config.enabled:
            return

        self._current_step = step
        self._step_start_time = time.perf_counter()

        if self.training_profiler:
            self.training_profiler.start_step(step, batch_size, seq_length)

        if self.pipeline_profiler:
            self.pipeline_profiler.start_step(step)

        if self.comm_profiler:
            self.comm_profiler.set_step(step)

        # Record event
        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.STEP_START,
            timestamp=self._step_start_time,
            rank=self._rank,
            metadata={"step": step, "batch_size": batch_size, "seq_length": seq_length},
        ))

    def end_step(
        self,
        loss: float = 0.0,
        aux_loss: float = 0.0,
        learning_rate: float = 0.0,
        gradient_norm: float = 0.0,
        tokens_seen: int = 0,
    ) -> Dict[str, Any]:
        """
        End profiling for the current step.

        Args:
            loss: Training loss.
            aux_loss: Auxiliary loss.
            learning_rate: Current learning rate.
            gradient_norm: Gradient norm.
            tokens_seen: Total tokens seen.

        Returns:
            Dictionary with step metrics.
        """
        if not self.config.enabled:
            return {}

        step_end_time = time.perf_counter()
        step_time_ms = (step_end_time - self._step_start_time) * 1000

        metrics: Dict[str, Any] = {
            "step": self._current_step,
            "step_time_ms": step_time_ms,
            "loss": loss,
        }

        if self.training_profiler:
            timing = self.training_profiler.end_step(
                loss=loss,
                aux_loss=aux_loss,
                learning_rate=learning_rate,
                gradient_norm=gradient_norm,
                tokens_seen=tokens_seen,
            )
            if timing:
                metrics["timing"] = timing.to_dict()

        if self.pipeline_profiler:
            pipeline_metrics = self.pipeline_profiler.end_step()
            if pipeline_metrics:
                metrics["pipeline"] = {
                    "bubble_ratio_pct": pipeline_metrics.bubble_ratio * 100,
                    "bubble_time_ms": pipeline_metrics.bubble_time_ms,
                }

        if self.gpu_profiler:
            gpu_snapshot = self.gpu_profiler.sample_all_gpus()
            if gpu_snapshot:
                for gpu_id, snapshot in gpu_snapshot.items():
                    metrics[f"gpu_{gpu_id}"] = {
                        "utilization_pct": snapshot.gpu_utilization,
                        "memory_used_gb": snapshot.memory_used_bytes / (1024 ** 3),
                        "temperature_c": snapshot.temperature_c,
                    }

        # Record event
        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.STEP_END,
            timestamp=step_end_time,
            rank=self._rank,
            metadata=metrics,
        ))

        return metrics

    @contextmanager
    def track_forward(self, micro_batch_id: int = -1):
        """
        Context manager to track forward pass.

        Args:
            micro_batch_id: Micro-batch ID for pipeline profiling.
        """
        if not self.config.enabled:
            yield
            return

        start_time = time.perf_counter()
        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.FORWARD_START,
            timestamp=start_time,
            rank=self._rank,
            micro_batch_id=micro_batch_id,
        ))

        # Pipeline profiler tracking
        if self.pipeline_profiler and micro_batch_id >= 0:
            with self.pipeline_profiler.track_forward(micro_batch_id):
                yield
        else:
            yield

        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000

        if self.training_profiler:
            self.training_profiler.record_phase_time("forward", duration_ms)

        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.FORWARD_END,
            timestamp=end_time,
            rank=self._rank,
            micro_batch_id=micro_batch_id,
            metadata={"duration_ms": duration_ms},
        ))

    @contextmanager
    def track_backward(self, micro_batch_id: int = -1):
        """
        Context manager to track backward pass.

        Args:
            micro_batch_id: Micro-batch ID for pipeline profiling.
        """
        if not self.config.enabled:
            yield
            return

        start_time = time.perf_counter()
        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.BACKWARD_START,
            timestamp=start_time,
            rank=self._rank,
            micro_batch_id=micro_batch_id,
        ))

        if self.pipeline_profiler and micro_batch_id >= 0:
            with self.pipeline_profiler.track_backward(micro_batch_id):
                yield
        else:
            yield

        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000

        if self.training_profiler:
            self.training_profiler.record_phase_time("backward", duration_ms)

        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.BACKWARD_END,
            timestamp=end_time,
            rank=self._rank,
            micro_batch_id=micro_batch_id,
            metadata={"duration_ms": duration_ms},
        ))

    @contextmanager
    def track_optimizer(self):
        """Context manager to track optimizer step."""
        if not self.config.enabled:
            yield
            return

        start_time = time.perf_counter()
        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.OPTIMIZER_START,
            timestamp=start_time,
            rank=self._rank,
        ))

        yield

        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000

        if self.training_profiler:
            self.training_profiler.record_phase_time("optimizer", duration_ms)

        self.event_buffer.add(ProfilerEvent(
            event_type=EventType.OPTIMIZER_END,
            timestamp=end_time,
            rank=self._rank,
            metadata={"duration_ms": duration_ms},
        ))

    @contextmanager
    def track_communication(
        self,
        operation: CommOperation,
        context: CommContext,
        tensor: Optional[torch.Tensor] = None,
        group_size: int = 1,
    ):
        """
        Context manager to track a communication operation.

        Args:
            operation: Type of communication operation.
            context: Training context.
            tensor: Tensor being communicated.
            group_size: Size of the process group.
        """
        if not self.config.enabled or not self.comm_profiler:
            yield
            return

        with self.comm_profiler.track(
            operation=operation,
            context=context,
            tensor=tensor,
            group_size=group_size,
            rank=self._rank,
        ):
            yield

    @contextmanager
    def track_gradient_sync(self, tensor: Optional[torch.Tensor] = None, dp_size: int = 1):
        """Convenience method to track DP gradient synchronization."""
        with self.track_communication(
            CommOperation.ALLREDUCE,
            CommContext.DP_GRADIENT_SYNC,
            tensor=tensor,
            group_size=dp_size,
        ):
            if self.training_profiler:
                with self.training_profiler.track_phase("gradient_sync"):
                    yield
            else:
                yield

    @contextmanager
    def track_gradient_clip(self):
        """Context manager to track gradient clipping."""
        if not self.config.enabled:
            yield
            return

        if self.training_profiler:
            with self.training_profiler.track_phase("gradient_clip"):
                yield
        else:
            yield

    def record_pipeline_recv_activation(self, micro_batch_id: int, duration_ms: float):
        """Record pipeline activation receive time."""
        if self.pipeline_profiler:
            self.pipeline_profiler.record_recv_activation(micro_batch_id, duration_ms)

    def record_pipeline_send_activation(self, micro_batch_id: int, duration_ms: float):
        """Record pipeline activation send time."""
        if self.pipeline_profiler:
            self.pipeline_profiler.record_send_activation(micro_batch_id, duration_ms)

    def record_pipeline_recv_gradient(self, micro_batch_id: int, duration_ms: float):
        """Record pipeline gradient receive time."""
        if self.pipeline_profiler:
            self.pipeline_profiler.record_recv_gradient(micro_batch_id, duration_ms)

    def record_pipeline_send_gradient(self, micro_batch_id: int, duration_ms: float):
        """Record pipeline gradient send time."""
        if self.pipeline_profiler:
            self.pipeline_profiler.record_send_gradient(micro_batch_id, duration_ms)

    def get_gpu_summary(self) -> Dict[str, Any]:
        """Get GPU metrics summary."""
        if not self.gpu_profiler:
            return {}
        return {
            gpu_id: summary.to_dict()
            for gpu_id, summary in self.gpu_profiler.get_all_summaries().items()
        }

    def get_communication_summary(self) -> Dict[str, Any]:
        """Get communication profiling summary."""
        if not self.comm_profiler:
            return {}
        return self.comm_profiler.get_summary()

    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get pipeline profiling summary."""
        if not self.pipeline_profiler:
            return {}
        return self.pipeline_profiler.get_summary()

    def get_training_summary(self) -> Dict[str, Any]:
        """Get training profiling summary."""
        if not self.training_profiler:
            return {}
        return self.training_profiler.get_summary()

    def get_throughput(self) -> Dict[str, Any]:
        """Get current throughput statistics."""
        if not self.training_profiler:
            return {}
        return self.training_profiler.get_throughput_stats().to_dict()

    def get_full_report(self) -> Dict[str, Any]:
        """
        Get comprehensive profiling report.

        Returns:
            Dictionary with all profiling data.
        """
        report = {
            "config": {
                "enabled": self.config.enabled,
                "rank": self._rank,
                "world_size": self._world_size,
            },
            "summary": {
                "current_step": self._current_step,
            },
        }

        if self.gpu_profiler:
            report["gpu_metrics"] = self.gpu_profiler.to_dict()

        if self.comm_profiler:
            report["communication"] = self.comm_profiler.to_dict()

        if self.pipeline_profiler:
            report["pipeline"] = self.pipeline_profiler.to_dict()

        if self.training_profiler:
            report["training"] = self.training_profiler.to_dict()

        return report

    def export(
        self,
        path: Union[str, Path],
        format: Optional[str] = None,
    ):
        """
        Export profiling results.

        Args:
            path: Output path.
            format: Export format (json, tensorboard). Default from config.
        """
        format = format or self.config.export_format
        path = Path(path)

        if format == "json":
            self._export_json(path)
        elif format == "tensorboard":
            self._export_tensorboard(path)
        else:
            raise ValueError(f"Unknown export format: {format}")

    def _export_json(self, path: Path):
        """Export to JSON format."""
        # Add rank suffix
        if self._world_size > 1:
            path = path.with_suffix(f".rank{self._rank}.json")
        else:
            path = path.with_suffix(".json")

        path.parent.mkdir(parents=True, exist_ok=True)

        report = self.get_full_report()

        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        if self._rank == 0:
            print(f"Profiling results exported to {path}")

    def _export_tensorboard(self, path: Path):
        """Export to TensorBoard format."""
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            print("TensorBoard not available, falling back to JSON")
            self._export_json(path)
            return

        writer = SummaryWriter(str(path))

        # Export training metrics
        if self.training_profiler:
            for timing in self.training_profiler._timing_history:
                step = timing.step
                writer.add_scalar("timing/total_ms", timing.total_time_ms, step)
                writer.add_scalar("timing/forward_ms", timing.forward_time_ms, step)
                writer.add_scalar("timing/backward_ms", timing.backward_time_ms, step)
                writer.add_scalar("throughput/tokens_per_sec",
                                 timing.tokens_processed / (timing.total_time_ms / 1000)
                                 if timing.total_time_ms > 0 else 0, step)

            for metrics in self.training_profiler._metrics_history:
                step = metrics.step
                writer.add_scalar("loss/train", metrics.loss, step)
                writer.add_scalar("gradient/norm", metrics.gradient_norm, step)
                writer.add_scalar("memory/allocated_gb", metrics.memory_allocated_gb, step)

        # Export GPU metrics
        if self.gpu_profiler:
            for gpu_id, summary in self.gpu_profiler.get_all_summaries().items():
                writer.add_scalar(f"gpu_{gpu_id}/avg_utilization",
                                 summary.avg_gpu_utilization, self._current_step)
                writer.add_scalar(f"gpu_{gpu_id}/max_memory_gb",
                                 summary.max_memory_used_gb, self._current_step)

        # Export pipeline metrics
        if self.pipeline_profiler:
            summary = self.pipeline_profiler.get_summary()
            if "bubble_analysis" in summary:
                writer.add_scalar("pipeline/avg_bubble_ratio_pct",
                                 summary["bubble_analysis"]["avg_bubble_ratio_pct"],
                                 self._current_step)

        writer.close()

        if self._rank == 0:
            print(f"Profiling results exported to TensorBoard at {path}")

    def reset(self):
        """Reset all profiling data."""
        if self.gpu_profiler:
            self.gpu_profiler.clear_history()
        if self.comm_profiler:
            self.comm_profiler.reset()
        if self.pipeline_profiler:
            self.pipeline_profiler.reset()
        if self.training_profiler:
            self.training_profiler.reset()
        self.event_buffer.clear()

    @property
    def enabled(self) -> bool:
        """Whether profiling is enabled."""
        return self.config.enabled

    @enabled.setter
    def enabled(self, value: bool):
        """Enable or disable profiling."""
        self.config.enabled = value

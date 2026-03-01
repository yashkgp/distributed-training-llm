"""
Tests for the GPU profiling system.

These tests verify the profiling subsystems work correctly
without requiring actual distributed training or GPUs.
"""

import pytest
import time
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch


class TestProfilerEvents:
    """Tests for profiler event system."""

    def test_event_creation(self):
        """Test ProfilerEvent creation."""
        from hybrid_parallelism.profiling.events import ProfilerEvent, EventType

        event = ProfilerEvent(
            event_type=EventType.STEP_START,
            timestamp=time.perf_counter(),
            rank=0,
            metadata={"step": 1},
        )

        assert event.event_type == EventType.STEP_START
        assert event.rank == 0
        assert event.metadata["step"] == 1

    def test_cuda_event_timer(self):
        """Test CUDA event timer (falls back to wall clock if no CUDA)."""
        from hybrid_parallelism.profiling.events import CUDAEventTimer

        timer = CUDAEventTimer(enable_timing=True)
        timer.start()
        time.sleep(0.01)  # 10ms
        timer.stop()

        elapsed = timer.wall_time_ms()
        assert elapsed >= 10  # At least 10ms

    def test_event_buffer(self):
        """Test event buffer with max size."""
        from hybrid_parallelism.profiling.events import EventBuffer, ProfilerEvent, EventType

        buffer = EventBuffer(max_size=10)

        # Add 15 events
        for i in range(15):
            buffer.add(ProfilerEvent(
                event_type=EventType.STEP_START,
                timestamp=time.perf_counter(),
                metadata={"step": i},
            ))

        # Should only have 10 events
        assert len(buffer) == 10
        assert buffer.total_count == 15

    def test_event_buffer_filtering(self):
        """Test filtering events by type."""
        from hybrid_parallelism.profiling.events import EventBuffer, ProfilerEvent, EventType

        buffer = EventBuffer(max_size=100)

        buffer.add(ProfilerEvent(event_type=EventType.STEP_START, timestamp=0))
        buffer.add(ProfilerEvent(event_type=EventType.FORWARD_START, timestamp=0))
        buffer.add(ProfilerEvent(event_type=EventType.STEP_END, timestamp=0))

        step_events = buffer.get_events(EventType.STEP_START)
        assert len(step_events) == 1


class TestGPUMetricsProfiler:
    """Tests for GPU metrics profiler."""

    def test_profiler_initialization(self):
        """Test profiler initializes correctly."""
        from hybrid_parallelism.profiling.gpu_metrics import GPUMetricsProfiler

        profiler = GPUMetricsProfiler(
            gpu_ids=[0] if torch.cuda.is_available() else [],
            sample_interval_ms=100,
            enable_background_collection=False,
        )

        assert profiler.sample_interval_ms == 100
        assert not profiler.enable_background_collection

    def test_pytorch_memory_snapshot(self):
        """Test PyTorch memory snapshot structure."""
        from hybrid_parallelism.profiling.gpu_metrics import PyTorchMemorySnapshot

        snapshot = PyTorchMemorySnapshot(
            timestamp=time.perf_counter(),
            gpu_id=0,
            allocated_bytes=1024 * 1024 * 100,  # 100MB
            reserved_bytes=1024 * 1024 * 200,   # 200MB
        )

        data = snapshot.to_dict()
        assert "allocated_gb" in data
        assert "fragmentation_pct" in data
        assert data["fragmentation_pct"] == 50.0  # 100MB of 200MB unused

    def test_gpu_snapshot_structure(self):
        """Test GPU snapshot data structure."""
        from hybrid_parallelism.profiling.gpu_metrics import GPUSnapshot

        snapshot = GPUSnapshot(
            timestamp=time.perf_counter(),
            gpu_id=0,
            gpu_utilization=75.0,
            memory_used_bytes=10 * 1024**3,  # 10GB
            memory_total_bytes=40 * 1024**3,  # 40GB
            temperature_c=65,
        )

        data = snapshot.to_dict()
        assert data["gpu_utilization_pct"] == 75.0
        assert data["memory_used_gb"] == 10.0
        assert data["memory_used_pct"] == 25.0
        assert data["temperature_c"] == 65


class TestCommunicationProfiler:
    """Tests for communication profiler."""

    def test_profiler_creation(self):
        """Test communication profiler creation."""
        from hybrid_parallelism.profiling.communication import CommunicationProfiler

        profiler = CommunicationProfiler(enabled=True)
        assert profiler.enabled

    def test_track_operation(self):
        """Test tracking a communication operation."""
        from hybrid_parallelism.profiling.communication import (
            CommunicationProfiler,
            CommOperation,
            CommContext,
        )

        profiler = CommunicationProfiler(enabled=True, use_cuda_events=False)
        profiler.set_step(1)

        with profiler.track(
            operation=CommOperation.ALLREDUCE,
            context=CommContext.DP_GRADIENT_SYNC,
            group_size=4,
        ):
            time.sleep(0.01)  # Simulate 10ms operation

        records = profiler.get_records()
        assert len(records) == 1
        assert records[0].operation == CommOperation.ALLREDUCE
        assert records[0].context == CommContext.DP_GRADIENT_SYNC
        assert records[0].duration_ms >= 10

    def test_stats_aggregation(self):
        """Test statistics aggregation."""
        from hybrid_parallelism.profiling.communication import (
            CommunicationProfiler,
            CommOperation,
            CommContext,
        )

        profiler = CommunicationProfiler(enabled=True, use_cuda_events=False)

        # Add multiple operations
        for i in range(5):
            with profiler.track(
                operation=CommOperation.ALLREDUCE,
                context=CommContext.DP_GRADIENT_SYNC,
            ):
                time.sleep(0.001)

        stats = profiler.get_stats(
            operation=CommOperation.ALLREDUCE,
            context=CommContext.DP_GRADIENT_SYNC,
        )

        assert len(stats) == 1
        assert stats[0].count == 5

    def test_summary(self):
        """Test summary generation."""
        from hybrid_parallelism.profiling.communication import (
            CommunicationProfiler,
            CommOperation,
            CommContext,
        )

        profiler = CommunicationProfiler(enabled=True, use_cuda_events=False)

        with profiler.track(CommOperation.ALLREDUCE, CommContext.DP_GRADIENT_SYNC):
            pass
        with profiler.track(CommOperation.SEND, CommContext.PP_FORWARD_ACTIVATION):
            pass

        summary = profiler.get_summary()
        assert "total_operations" in summary
        assert summary["total_operations"] == 2
        assert "time_by_operation" in summary


class TestPipelineProfiler:
    """Tests for pipeline profiler."""

    def test_profiler_creation(self):
        """Test pipeline profiler creation."""
        from hybrid_parallelism.profiling.pipeline import PipelineProfiler

        profiler = PipelineProfiler(
            num_stages=4,
            stage_id=0,
            num_micro_batches=8,
            schedule_type="1f1b",
        )

        assert profiler.num_stages == 4
        assert profiler.stage_id == 0
        assert profiler.schedule_type == "1f1b"

    def test_track_forward_backward(self):
        """Test tracking forward and backward passes."""
        from hybrid_parallelism.profiling.pipeline import PipelineProfiler

        profiler = PipelineProfiler(
            num_stages=2,
            stage_id=0,
            num_micro_batches=4,
        )

        profiler.start_step(0)

        with profiler.track_forward(micro_batch_id=0):
            time.sleep(0.01)

        with profiler.track_backward(micro_batch_id=0):
            time.sleep(0.005)

        metrics = profiler.end_step()

        assert metrics is not None
        assert metrics.step == 0
        assert metrics.num_micro_batches == 4

    def test_bubble_ratio_calculation(self):
        """Test bubble ratio calculation."""
        from hybrid_parallelism.profiling.pipeline import StepPipelineMetrics, StageStats

        metrics = StepPipelineMetrics(
            step=0,
            num_stages=4,
            num_micro_batches=8,
            total_step_time_ms=100.0,
        )

        # Add stage stats
        for stage_id in range(4):
            stats = StageStats(stage_id=stage_id)
            stats.total_forward_time_ms = 20.0
            stats.total_backward_time_ms = 20.0
            metrics.stage_stats[stage_id] = stats

        metrics.compute_bubble_ratio()
        assert metrics.bubble_ratio >= 0


class TestTrainingProfiler:
    """Tests for training profiler."""

    def test_profiler_creation(self):
        """Test training profiler creation."""
        from hybrid_parallelism.profiling.training import TrainingProfiler

        profiler = TrainingProfiler(enabled=True, throughput_window=50)
        assert profiler.enabled
        assert profiler.throughput_window == 50

    def test_step_tracking(self):
        """Test tracking a training step."""
        from hybrid_parallelism.profiling.training import TrainingProfiler

        profiler = TrainingProfiler(enabled=True)
        profiler.start_training()

        profiler.start_step(step=0, batch_size=32, seq_length=512)

        with profiler.track_phase("forward"):
            time.sleep(0.01)

        with profiler.track_phase("backward"):
            time.sleep(0.01)

        timing = profiler.end_step(loss=1.5, gradient_norm=0.5)

        assert timing is not None
        assert timing.step == 0
        assert timing.batch_size == 32
        assert timing.forward_time_ms > 0
        assert timing.backward_time_ms > 0

    def test_throughput_stats(self):
        """Test throughput statistics calculation."""
        from hybrid_parallelism.profiling.training import TrainingProfiler

        profiler = TrainingProfiler(enabled=True, throughput_window=5)
        profiler.start_training()

        # Simulate 10 steps
        for i in range(10):
            profiler.start_step(step=i, batch_size=32, seq_length=512)
            time.sleep(0.001)
            profiler.end_step(loss=1.0)

        stats = profiler.get_throughput_stats()
        assert stats.window_size == 5
        assert stats.tokens_per_second > 0
        assert stats.avg_step_time_ms > 0

    def test_timing_breakdown(self):
        """Test timing breakdown calculation."""
        from hybrid_parallelism.profiling.training import TrainingProfiler

        profiler = TrainingProfiler(enabled=True)
        profiler.start_training()

        for i in range(5):
            profiler.start_step(step=i, batch_size=32, seq_length=512)
            profiler.record_phase_time("forward", 10.0)
            profiler.record_phase_time("backward", 20.0)
            profiler.record_phase_time("optimizer", 5.0)
            profiler.end_step(loss=1.0)

        breakdown = profiler.get_timing_breakdown()
        assert breakdown["forward_time_ms"] == 10.0
        assert breakdown["backward_time_ms"] == 20.0


class TestProfilerManager:
    """Tests for the central profiler manager."""

    def test_singleton_pattern(self):
        """Test profiler manager is a singleton."""
        from hybrid_parallelism.profiling.manager import ProfilerManager

        ProfilerManager.reset_instance()

        manager1 = ProfilerManager.get_instance()
        manager2 = ProfilerManager.get_instance()

        assert manager1 is manager2

        ProfilerManager.reset_instance()

    def test_initialization(self):
        """Test profiler manager initialization."""
        from hybrid_parallelism.profiling.manager import ProfilerManager, ProfilerConfig

        ProfilerManager.reset_instance()
        manager = ProfilerManager.get_instance()

        config = ProfilerConfig(
            enabled=True,
            gpu_metrics_enabled=False,  # Disable GPU metrics for testing
            communication_enabled=True,
            pipeline_enabled=True,
            training_enabled=True,
        )

        manager.initialize(
            config=config,
            rank=0,
            world_size=1,
            num_stages=2,
            stage_id=0,
            num_micro_batches=4,
        )

        assert manager._initialized
        assert manager.comm_profiler is not None
        assert manager.pipeline_profiler is not None
        assert manager.training_profiler is not None

        ProfilerManager.reset_instance()

    def test_step_tracking(self):
        """Test step tracking through manager."""
        from hybrid_parallelism.profiling.manager import ProfilerManager, ProfilerConfig

        ProfilerManager.reset_instance()
        manager = ProfilerManager.get_instance()

        config = ProfilerConfig(
            enabled=True,
            gpu_metrics_enabled=False,
        )

        manager.initialize(config=config, rank=0, world_size=1)

        manager.start_step(step=0, batch_size=32, seq_length=512)

        with manager.track_forward():
            time.sleep(0.001)

        with manager.track_backward():
            time.sleep(0.001)

        metrics = manager.end_step(loss=1.5)

        assert "step" in metrics
        assert metrics["step"] == 0

        ProfilerManager.reset_instance()

    def test_export_json(self):
        """Test JSON export."""
        from hybrid_parallelism.profiling.manager import ProfilerManager, ProfilerConfig

        ProfilerManager.reset_instance()
        manager = ProfilerManager.get_instance()

        config = ProfilerConfig(
            enabled=True,
            gpu_metrics_enabled=False,
        )

        manager.initialize(config=config, rank=0, world_size=1)

        # Do some profiling
        manager.start_step(step=0, batch_size=32, seq_length=512)
        manager.end_step(loss=1.5)

        # Export to temp file
        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = Path(tmpdir) / "profiling"
            manager.export(export_path, format="json")

            # Check file was created
            json_file = export_path.with_suffix(".json")
            assert json_file.exists()

            # Verify JSON is valid
            with open(json_file) as f:
                data = json.load(f)
                assert "config" in data

        ProfilerManager.reset_instance()

    def test_full_report(self):
        """Test generating full report."""
        from hybrid_parallelism.profiling.manager import ProfilerManager, ProfilerConfig

        ProfilerManager.reset_instance()
        manager = ProfilerManager.get_instance()

        config = ProfilerConfig(
            enabled=True,
            gpu_metrics_enabled=False,
        )

        manager.initialize(config=config, rank=0, world_size=1)

        manager.start_step(step=0, batch_size=32, seq_length=512)
        manager.end_step(loss=1.5)

        report = manager.get_full_report()

        assert "config" in report
        assert "summary" in report
        assert "training" in report

        ProfilerManager.reset_instance()


class TestMicroBatchTiming:
    """Tests for micro-batch timing."""

    def test_timing_properties(self):
        """Test micro-batch timing property calculations."""
        from hybrid_parallelism.profiling.pipeline import MicroBatchTiming

        timing = MicroBatchTiming(
            micro_batch_id=0,
            stage_id=0,
            forward_start=0.0,
            forward_end=0.01,  # 10ms
            backward_start=0.01,
            backward_end=0.025,  # 15ms
            recv_activation_time_ms=2.0,
            send_activation_time_ms=1.0,
        )

        assert timing.forward_time_ms == 10.0
        assert timing.backward_time_ms == 15.0
        assert timing.total_compute_time_ms == 25.0
        assert timing.total_comm_time_ms == 3.0


class TestCommStats:
    """Tests for communication statistics."""

    def test_stats_update(self):
        """Test updating comm stats."""
        from hybrid_parallelism.profiling.communication import (
            CommStats,
            CommRecord,
            CommOperation,
            CommContext,
        )

        stats = CommStats(
            operation=CommOperation.ALLREDUCE,
            context=CommContext.DP_GRADIENT_SYNC,
        )

        record = CommRecord(
            operation=CommOperation.ALLREDUCE,
            context=CommContext.DP_GRADIENT_SYNC,
            start_time=0,
            end_time=0.01,
            duration_ms=10.0,
            tensor_size_bytes=1024 * 1024,  # 1MB
        )

        stats.update(record)

        assert stats.count == 1
        assert stats.total_time_ms == 10.0
        assert stats.total_bytes == 1024 * 1024


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

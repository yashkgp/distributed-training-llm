"""
Tests for pipeline parallelism components.

Verifies:
- Pipeline stage wrapper
- GPipe and 1F1B schedules
- Micro-batch management
"""

import pytest
import torch
import torch.nn as nn
import os
import sys

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


def setup_mock_parallel_state(pp_size=1, pp_rank=0):
    """Mock ParallelState for single-GPU testing."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from hybrid_parallelism.parallel_state import ParallelState

    ParallelState._initialized = True
    ParallelState._tensor_parallel_size = 1
    ParallelState._tensor_parallel_rank = 0
    ParallelState._tensor_parallel_group = None
    ParallelState._data_parallel_size = 1
    ParallelState._data_parallel_rank = 0
    ParallelState._data_parallel_group = None
    ParallelState._pipeline_parallel_size = pp_size
    ParallelState._pipeline_parallel_rank = pp_rank
    ParallelState._pipeline_parallel_group = None
    ParallelState._pipeline_prev_rank = pp_rank - 1 if pp_rank > 0 else None
    ParallelState._pipeline_next_rank = pp_rank + 1 if pp_rank < pp_size - 1 else None
    ParallelState._expert_parallel_size = 1
    ParallelState._expert_parallel_rank = 0
    ParallelState._global_rank = 0
    ParallelState._world_size = 1
    ParallelState._local_rank = 0


class TestPipelineStage:
    """Test pipeline stage wrapper."""

    def test_first_stage_detection(self):
        """Test first stage detection."""
        setup_mock_parallel_state(pp_size=4, pp_rank=0)

        from hybrid_parallelism.pipeline.stage import PipelineStage

        module = nn.Linear(256, 256).cuda()
        stage = PipelineStage(module, stage_id=0, num_stages=4)

        assert stage.is_first_stage
        assert not stage.is_last_stage

    def test_last_stage_detection(self):
        """Test last stage detection."""
        setup_mock_parallel_state(pp_size=4, pp_rank=3)

        from hybrid_parallelism.pipeline.stage import PipelineStage

        module = nn.Linear(256, 256).cuda()
        stage = PipelineStage(module, stage_id=3, num_stages=4)

        assert not stage.is_first_stage
        assert stage.is_last_stage

    def test_middle_stage_detection(self):
        """Test middle stage detection."""
        setup_mock_parallel_state(pp_size=4, pp_rank=2)

        from hybrid_parallelism.pipeline.stage import PipelineStage

        module = nn.Linear(256, 256).cuda()
        stage = PipelineStage(module, stage_id=2, num_stages=4)

        assert not stage.is_first_stage
        assert not stage.is_last_stage


class TestPartitionModel:
    """Test model partitioning for pipeline parallelism."""

    def test_even_partition(self):
        """Test even layer partitioning."""
        setup_mock_parallel_state(pp_size=4, pp_rank=0)

        from hybrid_parallelism.pipeline.stage import partition_model_for_pipeline

        layers = [nn.Linear(256, 256) for _ in range(24)]
        local_layers = partition_model_for_pipeline(layers, pp_size=4)

        # Rank 0 should get layers 0-5
        assert len(local_layers) == 6

    def test_custom_balance(self):
        """Test custom layer balance."""
        setup_mock_parallel_state(pp_size=4, pp_rank=1)

        from hybrid_parallelism.pipeline.stage import partition_model_for_pipeline

        layers = [nn.Linear(256, 256) for _ in range(24)]
        # Custom balance: 4, 6, 8, 6 layers
        local_layers = partition_model_for_pipeline(
            layers, pp_size=4, balance=[4, 6, 8, 6]
        )

        # Rank 1 should get 6 layers (indices 4-9)
        assert len(local_layers) == 6


class TestMicroBatchSplitting:
    """Test micro-batch splitting utilities."""

    def test_split_batch(self):
        """Test batch splitting into micro-batches."""
        from hybrid_parallelism.data import split_batch_for_pipeline

        batch = {
            "input_ids": torch.randint(0, 1000, (16, 128)),
            "labels": torch.randint(0, 1000, (16, 128)),
        }

        micro_batches = split_batch_for_pipeline(batch, num_micro_batches=4)

        assert len(micro_batches) == 4
        for mb in micro_batches:
            assert mb["input_ids"].shape == (4, 128)
            assert mb["labels"].shape == (4, 128)


class TestScheduleFactory:
    """Test schedule factory function."""

    def test_gpipe_schedule(self):
        """Test GPipe schedule creation."""
        setup_mock_parallel_state(pp_size=1, pp_rank=0)

        from hybrid_parallelism.pipeline.schedule import get_pipeline_schedule
        from hybrid_parallelism.pipeline.stage import PipelineStage

        module = nn.Linear(256, 256).cuda()
        stage = PipelineStage(module, stage_id=0, num_stages=1)

        schedule = get_pipeline_schedule("gpipe", num_micro_batches=4, stage=stage)

        from hybrid_parallelism.pipeline.schedule import GPipeSchedule
        assert isinstance(schedule, GPipeSchedule)

    def test_1f1b_schedule(self):
        """Test 1F1B schedule creation."""
        setup_mock_parallel_state(pp_size=1, pp_rank=0)

        from hybrid_parallelism.pipeline.schedule import get_pipeline_schedule
        from hybrid_parallelism.pipeline.stage import PipelineStage

        module = nn.Linear(256, 256).cuda()
        stage = PipelineStage(module, stage_id=0, num_stages=1)

        schedule = get_pipeline_schedule("1f1b", num_micro_batches=4, stage=stage)

        from hybrid_parallelism.pipeline.schedule import OneFOneBSchedule
        assert isinstance(schedule, OneFOneBSchedule)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Shared test fixtures for hybrid parallelism tests.

CPU/GPU test gating: tests that actually dispatch CUDA kernels or call
`torch.distributed.init_process_group` should be marked ``@pytest.mark.gpu``
(see ``pyproject.toml`` for the marker definition). The collection hook below
auto-skips any ``gpu``/``multigpu`` tests on CPU-only machines so contributors
can run ``pytest`` on a laptop without CUDA. CI invokes
``pytest -m "not gpu and not multigpu"`` explicitly.
"""

import os
import sys
import tempfile
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from hybrid_parallelism.config import (
    ParallelConfig, ModelConfig, TrainingConfig, HybridParallelConfig,
)
from hybrid_parallelism.parallel_state import ParallelState


@pytest.fixture
def mock_parallel_state():
    """Set up ParallelState for single-GPU testing."""
    ParallelState._initialized = True
    ParallelState._tensor_parallel_size = 1
    ParallelState._tensor_parallel_rank = 0
    ParallelState._tensor_parallel_group = None
    ParallelState._data_parallel_size = 1
    ParallelState._data_parallel_rank = 0
    ParallelState._data_parallel_group = None
    ParallelState._pipeline_parallel_size = 1
    ParallelState._pipeline_parallel_rank = 0
    ParallelState._pipeline_parallel_group = None
    ParallelState._pipeline_prev_rank = None
    ParallelState._pipeline_next_rank = None
    ParallelState._expert_parallel_size = 1
    ParallelState._expert_parallel_rank = 0
    ParallelState._global_rank = 0
    ParallelState._world_size = 1
    ParallelState._local_rank = 0
    yield
    ParallelState._initialized = False


@pytest.fixture
def small_model_config():
    """Tiny model config for fast tests."""
    return ModelConfig(
        hidden_size=128, num_layers=4, num_attention_heads=4,
        vocab_size=1000, max_seq_length=64, ffn_hidden_size=512,
        dropout=0.0, attention_dropout=0.0, use_moe=False,
        use_rotary_embeddings=False, use_bias=True,
    )


@pytest.fixture
def small_training_config():
    return TrainingConfig(
        global_batch_size=8, micro_batch_size=4, learning_rate=1e-3,
        max_steps=10, warmup_steps=2, gradient_clipping=1.0,
        bf16=False, fp16=False, seed=42,
    )


@pytest.fixture
def small_parallel_config():
    return ParallelConfig(
        data_parallel_size=1, tensor_parallel_size=1, pipeline_parallel_size=1,
    )


@pytest.fixture
def small_config(small_parallel_config, small_model_config, small_training_config):
    return HybridParallelConfig(
        parallel=small_parallel_config, model=small_model_config,
        training=small_training_config, run_name="test_run",
    )


@pytest.fixture
def sample_batch():
    """Synthetic input batch for testing."""
    return {
        "input_ids": torch.randint(0, 1000, (8, 64)),
        "labels": torch.randint(0, 1000, (8, 64)),
    }


@pytest.fixture
def temp_checkpoint_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


def pytest_collection_modifyitems(config, items):
    """Auto-skip ``gpu``/``multigpu`` tests when CUDA is unavailable."""
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="requires CUDA; not available on this host")
    for item in items:
        if "gpu" in item.keywords or "multigpu" in item.keywords:
            item.add_marker(skip_gpu)

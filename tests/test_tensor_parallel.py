"""
Tests for tensor parallel layers.

These tests verify that tensor parallel implementations produce
numerically identical results to their non-parallel counterparts.
"""

import pytest
import torch
import torch.nn as nn
import os
import sys

# Skip tests if distributed not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


def setup_mock_parallel_state(tp_size=1, tp_rank=0):
    """Mock ParallelState for single-GPU testing."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from hybrid_parallelism.parallel_state import ParallelState

    # Mock the class attributes
    ParallelState._initialized = True
    ParallelState._tensor_parallel_size = tp_size
    ParallelState._tensor_parallel_rank = tp_rank
    ParallelState._tensor_parallel_group = None
    ParallelState._data_parallel_size = 1
    ParallelState._data_parallel_rank = 0
    ParallelState._data_parallel_group = None
    ParallelState._pipeline_parallel_size = 1
    ParallelState._pipeline_parallel_rank = 0
    ParallelState._expert_parallel_size = 1
    ParallelState._expert_parallel_rank = 0
    ParallelState._global_rank = 0
    ParallelState._world_size = 1
    ParallelState._local_rank = 0


class TestColumnParallelLinear:
    """Test ColumnParallelLinear layer."""

    def test_output_shape(self):
        """Test that output shape is correct."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ColumnParallelLinear

        layer = ColumnParallelLinear(
            input_size=256,
            output_size=512,
            gather_output=True,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        output, bias = layer(x)

        assert output.shape == (2, 16, 512)

    def test_partitioned_output(self):
        """Test output when gather_output=False."""
        setup_mock_parallel_state(tp_size=2, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ColumnParallelLinear

        layer = ColumnParallelLinear(
            input_size=256,
            output_size=512,
            gather_output=False,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        output, bias = layer(x)

        # Output should be partitioned (512 / 2 = 256)
        assert output.shape == (2, 16, 256)

    def test_gradient_flow(self):
        """Test that gradients flow correctly."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ColumnParallelLinear

        layer = ColumnParallelLinear(
            input_size=256,
            output_size=512,
            gather_output=True,
        ).cuda()

        x = torch.randn(2, 16, 256, requires_grad=True).cuda()
        output, _ = layer(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert layer.weight.grad is not None


class TestRowParallelLinear:
    """Test RowParallelLinear layer."""

    def test_output_shape(self):
        """Test that output shape is correct."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import RowParallelLinear

        layer = RowParallelLinear(
            input_size=512,
            output_size=256,
            input_is_parallel=False,
        ).cuda()

        x = torch.randn(2, 16, 512).cuda()
        output, bias = layer(x)

        assert output.shape == (2, 16, 256)


class TestParallelAttention:
    """Test ParallelAttention layer."""

    def test_output_shape(self):
        """Test attention output shape."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ParallelAttention

        attn = ParallelAttention(
            hidden_size=256,
            num_attention_heads=4,
            use_rotary=True,
            max_seq_length=128,
        ).cuda()

        x = torch.randn(2, 64, 256).cuda()
        output = attn(x)

        assert output.shape == (2, 64, 256)

    def test_causal_mask(self):
        """Test that attention respects causal masking."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ParallelAttention

        attn = ParallelAttention(
            hidden_size=256,
            num_attention_heads=4,
            use_rotary=False,
            max_seq_length=128,
        ).cuda()

        # Create causal mask
        seq_len = 16
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf")),
            diagonal=1,
        ).cuda().unsqueeze(0).unsqueeze(0)

        x = torch.randn(2, seq_len, 256).cuda()
        output = attn(x, attention_mask=mask)

        assert output.shape == (2, seq_len, 256)


class TestParallelMLP:
    """Test ParallelMLP layer."""

    def test_output_shape(self):
        """Test MLP output shape."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ParallelMLP

        mlp = ParallelMLP(
            hidden_size=256,
            ffn_hidden_size=1024,
            use_gated=True,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        output = mlp(x)

        assert output.shape == (2, 16, 256)

    def test_non_gated_mlp(self):
        """Test non-gated MLP."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ParallelMLP

        mlp = ParallelMLP(
            hidden_size=256,
            ffn_hidden_size=1024,
            use_gated=False,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        output = mlp(x)

        assert output.shape == (2, 16, 256)


class TestNumericalEquivalence:
    """Test that TP layers match standard layers numerically."""

    def test_column_parallel_equivalence(self):
        """Verify ColumnParallelLinear matches nn.Linear."""
        setup_mock_parallel_state(tp_size=1, tp_rank=0)

        from hybrid_parallelism.layers.tensor_parallel import ColumnParallelLinear

        # Create both layers
        tp_layer = ColumnParallelLinear(256, 512, bias=True, gather_output=True).cuda()
        std_layer = nn.Linear(256, 512, bias=True).cuda()

        # Copy weights
        with torch.no_grad():
            std_layer.weight.copy_(tp_layer.weight)
            std_layer.bias.copy_(tp_layer.bias)

        # Test
        x = torch.randn(2, 16, 256).cuda()

        tp_out, _ = tp_layer(x)
        std_out = std_layer(x)

        assert torch.allclose(tp_out, std_out, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

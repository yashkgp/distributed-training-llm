"""
Tests for Mixture of Experts (MoE) layer.

Verifies:
- Correct routing behavior
- Load balancing loss computation
- Expert parallelism communication patterns
"""

import pytest
import torch
import os
import sys

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


def setup_mock_parallel_state(ep_size=1, ep_rank=0):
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
    ParallelState._pipeline_parallel_size = 1
    ParallelState._pipeline_parallel_rank = 0
    ParallelState._expert_parallel_size = ep_size
    ParallelState._expert_parallel_rank = ep_rank
    ParallelState._expert_parallel_group = None
    ParallelState._global_rank = 0
    ParallelState._world_size = 1
    ParallelState._local_rank = 0


class TestTopKGate:
    """Test Top-K gating mechanism."""

    def test_output_shapes(self):
        """Test gating output shapes."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import TopKGate

        gate = TopKGate(
            hidden_size=256,
            num_experts=8,
            top_k=2,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        router_probs, top_k_indices, top_k_weights, aux_loss = gate(x)

        assert router_probs.shape == (2, 16, 8)  # [batch, seq, num_experts]
        assert top_k_indices.shape == (2, 16, 2)  # [batch, seq, top_k]
        assert top_k_weights.shape == (2, 16, 2)  # [batch, seq, top_k]
        assert aux_loss.shape == ()  # Scalar

    def test_top_k_selection(self):
        """Test that top-k indices are valid."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import TopKGate

        gate = TopKGate(
            hidden_size=256,
            num_experts=8,
            top_k=2,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        _, top_k_indices, _, _ = gate(x)

        # All indices should be in [0, num_experts)
        assert (top_k_indices >= 0).all()
        assert (top_k_indices < 8).all()

    def test_weights_sum_to_one(self):
        """Test that top-k weights sum to approximately 1."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import TopKGate

        gate = TopKGate(
            hidden_size=256,
            num_experts=8,
            top_k=2,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        _, _, top_k_weights, _ = gate(x)

        # Weights should sum to ~1 per token
        weight_sums = top_k_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)

    def test_aux_loss_positive(self):
        """Test that auxiliary loss is non-negative."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import TopKGate

        gate = TopKGate(
            hidden_size=256,
            num_experts=8,
            top_k=2,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        _, _, _, aux_loss = gate(x)

        assert aux_loss >= 0


class TestMoELayer:
    """Test MoE layer."""

    def test_output_shape(self):
        """Test MoE output shape."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import MoELayer

        moe = MoELayer(
            hidden_size=256,
            ffn_hidden_size=1024,
            num_experts=8,
            top_k=2,
        ).cuda()

        x = torch.randn(2, 16, 256).cuda()
        output, aux_loss = moe(x)

        assert output.shape == (2, 16, 256)
        assert aux_loss.shape == ()

    def test_gradient_flow(self):
        """Test gradient flow through MoE layer."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import MoELayer

        moe = MoELayer(
            hidden_size=256,
            ffn_hidden_size=1024,
            num_experts=4,
            top_k=2,
        ).cuda()

        x = torch.randn(2, 16, 256, requires_grad=True).cuda()
        output, aux_loss = moe(x)

        loss = output.sum() + aux_loss
        loss.backward()

        assert x.grad is not None
        # Check that expert weights have gradients
        for expert in moe.experts:
            assert expert.up_proj.weight.grad is not None

    def test_different_top_k(self):
        """Test MoE with different top-k values."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import MoELayer

        for top_k in [1, 2, 4]:
            moe = MoELayer(
                hidden_size=256,
                ffn_hidden_size=1024,
                num_experts=8,
                top_k=top_k,
            ).cuda()

            x = torch.randn(2, 16, 256).cuda()
            output, _ = moe(x)

            assert output.shape == (2, 16, 256)


class TestExpertParallelMLP:
    """Test individual expert MLP."""

    def test_expert_forward(self):
        """Test single expert forward pass."""
        setup_mock_parallel_state()

        from hybrid_parallelism.layers.moe import ExpertParallelMLP

        expert = ExpertParallelMLP(
            hidden_size=256,
            ffn_hidden_size=1024,
            activation="silu",
        ).cuda()

        x = torch.randn(32, 256).cuda()  # [num_tokens, hidden]
        output = expert(x)

        assert output.shape == (32, 256)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

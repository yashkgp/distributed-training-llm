"""Tests for the model architecture."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


class TestModelForward:
    def test_forward_shape(self, mock_parallel_state, small_model_config):
        from hybrid_parallelism.model import HybridParallelTransformer

        model = HybridParallelTransformer(small_model_config).cuda()
        input_ids = torch.randint(0, 1000, (2, 32)).cuda()
        output = model(input_ids)

        # Output should be logits: (batch, seq_len, vocab_size)
        assert output.shape == (2, 32, small_model_config.vocab_size)

    def test_backward(self, mock_parallel_state, small_model_config):
        from hybrid_parallelism.model import HybridParallelTransformer

        model = HybridParallelTransformer(small_model_config).cuda()
        input_ids = torch.randint(0, 1000, (2, 32)).cuda()
        output = model(input_ids)
        loss = output.sum()
        loss.backward()

        # All parameters should have gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_parameter_count(self, mock_parallel_state, small_model_config):
        from hybrid_parallelism.model import HybridParallelTransformer

        model = HybridParallelTransformer(small_model_config).cuda()
        actual_params = sum(p.numel() for p in model.parameters())
        estimated = small_model_config.num_parameters()

        # Allow 30% tolerance (estimate is approximate)
        assert actual_params > 0
        assert abs(actual_params - estimated) / estimated < 0.3


class TestAttentionMask:
    def test_causal_mask(self, mock_parallel_state):
        from hybrid_parallelism.layers.tensor_parallel import ParallelAttention

        attn = ParallelAttention(
            hidden_size=128, num_attention_heads=4,
            use_rotary=False, max_seq_length=64,
        ).cuda()

        seq_len = 16
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf")), diagonal=1
        ).cuda().unsqueeze(0).unsqueeze(0)

        x = torch.randn(2, seq_len, 128).cuda()
        output = attn(x, attention_mask=mask)
        assert output.shape == (2, seq_len, 128)
        assert torch.isfinite(output).all()

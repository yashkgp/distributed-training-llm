"""Tests for configuration validation edge cases."""

import tempfile
import pytest
import yaml

from hybrid_parallelism.config import (
    ParallelConfig, ModelConfig, TrainingConfig, HybridParallelConfig,
)


class TestParallelConfigValidation:
    def test_valid_config(self):
        config = ParallelConfig(data_parallel_size=2, tensor_parallel_size=2, pipeline_parallel_size=1)
        assert config.world_size == 4

    def test_sp_requires_tp(self):
        with pytest.raises(ValueError, match="Sequence parallelism requires"):
            ParallelConfig(sequence_parallel=True, tensor_parallel_size=1)

    def test_expert_divisibility(self):
        with pytest.raises(ValueError, match="divisible"):
            ParallelConfig(expert_parallel_size=3, num_experts=8)

    def test_micro_batches_less_than_pp(self):
        with pytest.raises(ValueError, match="num_micro_batches"):
            ParallelConfig(pipeline_parallel_size=4, num_micro_batches=2)


class TestModelConfigValidation:
    def test_heads_divide_hidden(self):
        with pytest.raises(ValueError, match="divisible"):
            ModelConfig(hidden_size=100, num_attention_heads=3)

    def test_kv_heads_divide_heads(self):
        with pytest.raises(ValueError, match="divisible"):
            ModelConfig(hidden_size=256, num_attention_heads=8, num_kv_heads=3)

    def test_defaults(self):
        config = ModelConfig(hidden_size=512, num_layers=12, num_attention_heads=8)
        assert config.ffn_hidden_size == 2048
        assert config.num_kv_heads == 8
        assert config.head_dim == 64

    def test_parameter_count(self):
        config = ModelConfig(hidden_size=256, num_layers=4, num_attention_heads=4, vocab_size=1000)
        params = config.num_parameters()
        assert params > 0


class TestTrainingConfigValidation:
    def test_no_dual_precision(self):
        with pytest.raises(ValueError, match="Cannot use both"):
            TrainingConfig(bf16=True, fp16=True)

    def test_batch_size_ordering(self):
        with pytest.raises(ValueError, match="global_batch_size"):
            TrainingConfig(global_batch_size=2, micro_batch_size=8)


class TestHybridConfigValidation:
    def test_heads_divisible_by_tp(self):
        with pytest.raises(ValueError, match="num_attention_heads"):
            HybridParallelConfig(
                parallel=ParallelConfig(tensor_parallel_size=3),
                model=ModelConfig(hidden_size=256, num_attention_heads=8),
            )

    def test_layers_divisible_by_pp(self):
        with pytest.raises(ValueError, match="num_layers"):
            HybridParallelConfig(
                parallel=ParallelConfig(pipeline_parallel_size=5, num_micro_batches=5),
                model=ModelConfig(hidden_size=256, num_layers=12, num_attention_heads=4),
            )

    def test_batch_divisible_by_dp(self):
        with pytest.raises(ValueError, match="global_batch_size"):
            HybridParallelConfig(
                parallel=ParallelConfig(data_parallel_size=3),
                training=TrainingConfig(global_batch_size=64, micro_batch_size=4),
            )

    def test_gradient_accumulation_steps(self):
        config = HybridParallelConfig(
            parallel=ParallelConfig(data_parallel_size=2),
            training=TrainingConfig(global_batch_size=64, micro_batch_size=4),
        )
        assert config.gradient_accumulation_steps == 8  # 64/2/4


class TestYamlRoundTrip:
    def test_save_load(self):
        config = HybridParallelConfig(
            parallel=ParallelConfig(data_parallel_size=2, tensor_parallel_size=2),
            model=ModelConfig(hidden_size=512, num_layers=12, num_attention_heads=8),
            training=TrainingConfig(global_batch_size=16, micro_batch_size=4),
            run_name="test_roundtrip",
        )
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            config.to_yaml(f.name)
            loaded = HybridParallelConfig.from_yaml(f.name)

        assert loaded.parallel.data_parallel_size == 2
        assert loaded.parallel.tensor_parallel_size == 2
        assert loaded.model.hidden_size == 512
        assert loaded.model.num_layers == 12
        assert loaded.run_name == "test_roundtrip"

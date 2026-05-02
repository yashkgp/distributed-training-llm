"""Tests for the auto-parallelism configurator."""

import tempfile
import pytest

from hybrid_parallelism.config import ModelConfig, TrainingConfig
from hybrid_parallelism.auto_parallel import (
    AutoParallelConfigurator,
    ClusterInfo,
    GPU_PRESETS,
)


@pytest.fixture
def small_model():
    return ModelConfig(hidden_size=512, num_layers=12, num_attention_heads=8, vocab_size=32000)


@pytest.fixture
def large_model():
    return ModelConfig(hidden_size=4096, num_layers=32, num_attention_heads=32, vocab_size=50257)


@pytest.fixture
def configurator(small_model):
    return AutoParallelConfigurator(small_model)


class TestClusterInfo:
    def test_from_preset_a100(self):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=8)
        assert cluster.gpu_memory_gb == 80
        assert cluster.num_gpus == 8

    def test_from_preset_invalid(self):
        with pytest.raises(ValueError, match="Unknown GPU type"):
            ClusterInfo.from_preset("FAKE-GPU", num_gpus=4)

    def test_all_presets_valid(self):
        for name in GPU_PRESETS:
            cluster = ClusterInfo.from_preset(name, num_gpus=4)
            assert cluster.gpu_memory_gb > 0


class TestMemoryEstimation:
    def test_memory_decreases_with_tp(self, configurator):
        mem_tp1 = configurator.estimate_memory(dp=1, tp=1, pp=1)
        mem_tp2 = configurator.estimate_memory(dp=1, tp=2, pp=1)
        assert mem_tp2 < mem_tp1

    def test_memory_decreases_with_pp(self, configurator):
        mem_pp1 = configurator.estimate_memory(dp=1, tp=1, pp=1)
        mem_pp2 = configurator.estimate_memory(dp=1, tp=1, pp=2)
        assert mem_pp2 < mem_pp1

    def test_sp_reduces_activation_memory(self, configurator):
        mem_no_sp = configurator.estimate_memory(dp=1, tp=2, pp=1, sp=False)
        mem_sp = configurator.estimate_memory(dp=1, tp=2, pp=1, sp=True)
        assert mem_sp < mem_no_sp

    def test_memory_is_positive(self, configurator):
        assert configurator.estimate_memory(dp=1, tp=1, pp=1) > 0


class TestValidation:
    def test_valid_config(self, configurator):
        errors = configurator.validate_config(dp=2, tp=2, pp=2, sp=True, ep=1, num_gpus=8)
        assert errors == []

    def test_invalid_product(self, configurator):
        errors = configurator.validate_config(dp=2, tp=2, pp=2, sp=False, ep=1, num_gpus=4)
        assert any("num_gpus" in e for e in errors)

    def test_layers_not_divisible(self, configurator):
        errors = configurator.validate_config(dp=1, tp=1, pp=5, sp=False, ep=1, num_gpus=5)
        assert any("divisible" in e for e in errors)

    def test_sp_requires_tp(self, configurator):
        errors = configurator.validate_config(dp=1, tp=1, pp=1, sp=True, ep=1, num_gpus=1)
        assert any("tp > 1" in e for e in errors)


class TestRecommendation:
    def test_returns_results(self, configurator):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=8)
        recs = configurator.recommend(cluster, top_k=3)
        assert len(recs) > 0
        assert len(recs) <= 3

    def test_sorted_by_throughput(self, configurator):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=8)
        recs = configurator.recommend(cluster, top_k=5)
        for i in range(len(recs) - 1):
            assert recs[i].estimated_throughput_tps >= recs[i + 1].estimated_throughput_tps

    def test_memory_within_bounds(self, configurator):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=8)
        recs = configurator.recommend(cluster)
        for r in recs:
            assert r.estimated_memory_gb <= cluster.gpu_memory_gb

    def test_single_gpu(self, configurator):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=1)
        recs = configurator.recommend(cluster)
        assert len(recs) >= 1
        assert recs[0].dp == 1 and recs[0].tp == 1 and recs[0].pp == 1

    def test_two_gpus(self, configurator):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=2)
        recs = configurator.recommend(cluster)
        for r in recs:
            assert r.dp * r.tp * r.pp == 2

    def test_explanation_present(self, configurator):
        cluster = ClusterInfo.from_preset("A100-80GB", num_gpus=4)
        recs = configurator.recommend(cluster)
        for r in recs:
            assert len(r.explanation) > 0

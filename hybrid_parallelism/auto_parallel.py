"""
Auto-Parallelism Configurator.

Recommends optimal DP/TP/PP/SP/EP settings based on model size,
cluster topology, and GPU memory constraints.
"""

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, List, Optional, Tuple

from .config import ModelConfig, ParallelConfig, TrainingConfig


# ---------------------------------------------------------------------------
# GPU presets
# ---------------------------------------------------------------------------

GPU_PRESETS = {
    "A100-40GB": {"memory_gb": 40, "tflops_fp16": 312, "intra_bw_gbps": 600, "inter_bw_gbps": 100},
    "A100-80GB": {"memory_gb": 80, "tflops_fp16": 312, "intra_bw_gbps": 600, "inter_bw_gbps": 100},
    "H100-80GB": {"memory_gb": 80, "tflops_fp16": 990, "intra_bw_gbps": 900, "inter_bw_gbps": 200},
    "V100-32GB": {"memory_gb": 32, "tflops_fp16": 125, "intra_bw_gbps": 300, "inter_bw_gbps": 100},
    "RTX4090-24GB": {"memory_gb": 24, "tflops_fp16": 165, "intra_bw_gbps": 64, "inter_bw_gbps": 25},
}


@dataclass
class ClusterInfo:
    """Description of the training cluster."""
    num_gpus: int = 8
    gpu_memory_gb: float = 80.0
    gpu_type: str = "A100-80GB"
    intra_node_bandwidth_gbps: float = 600.0
    inter_node_bandwidth_gbps: float = 100.0
    gpus_per_node: int = 8

    @classmethod
    def from_preset(cls, gpu_type: str, num_gpus: int, gpus_per_node: int = 8) -> "ClusterInfo":
        preset = GPU_PRESETS.get(gpu_type)
        if not preset:
            raise ValueError(f"Unknown GPU type: {gpu_type}. Available: {list(GPU_PRESETS.keys())}")
        return cls(
            num_gpus=num_gpus, gpu_memory_gb=preset["memory_gb"], gpu_type=gpu_type,
            intra_node_bandwidth_gbps=preset["intra_bw_gbps"],
            inter_node_bandwidth_gbps=preset["inter_bw_gbps"],
            gpus_per_node=gpus_per_node,
        )


@dataclass
class ConfigRecommendation:
    """A ranked parallelism recommendation with estimates."""
    dp: int
    tp: int
    pp: int
    sp: bool
    ep: int
    estimated_memory_gb: float
    estimated_throughput_tps: float  # tokens per second
    bubble_ratio: float
    explanation: str
    rank: int = 0


class AutoParallelConfigurator:
    """Recommends optimal parallelism configurations."""

    def __init__(self, model_config: ModelConfig, training_config: Optional[TrainingConfig] = None):
        self.model = model_config
        self.training = training_config or TrainingConfig()
        self._param_count = model_config.num_parameters()

    # ----- Memory estimation -----

    def estimate_memory(self, dp: int, tp: int, pp: int, sp: bool = False, ep: int = 1) -> float:
        """Estimate per-GPU memory in GB for a given parallelism config.

        Components: parameters, optimizer states, activations, gradients.
        """
        bytes_per_param = 2  # bf16/fp16
        params = self._param_count

        # Parameters partitioned across TP and PP
        param_mem = params * bytes_per_param / tp / pp

        # Optimizer states: Adam stores fp32 master weights + momentum + variance = 12 bytes/param
        optim_mem = params * 12 / tp / pp

        # Gradients (same dtype as params)
        grad_mem = params * bytes_per_param / tp / pp

        # Activation memory (approximate)
        b = self.training.micro_batch_size
        s = self.model.max_seq_length
        h = self.model.hidden_size
        L = self.model.num_layers // pp
        act_bytes_per_layer = b * s * h * 2 * bytes_per_param  # ~2 tensors per layer
        if sp:
            act_bytes_per_layer /= tp
        act_mem = L * act_bytes_per_layer

        # Communication buffers (~5% of param memory)
        comm_mem = param_mem * 0.05

        total_bytes = param_mem + optim_mem + grad_mem + act_mem + comm_mem
        return total_bytes / (1024 ** 3)  # to GB

    # ----- Throughput estimation -----

    def estimate_throughput(
        self, dp: int, tp: int, pp: int, sp: bool, ep: int,
        cluster: ClusterInfo,
    ) -> float:
        """Estimate training throughput in tokens/second."""
        b = self.training.micro_batch_size * dp
        s = self.model.max_seq_length
        tokens_per_step = b * s

        # Compute time: based on FLOPs model (6 * params * tokens for fwd+bwd)
        flops_per_step = 6 * self._param_count * tokens_per_step / dp
        preset = GPU_PRESETS.get(cluster.gpu_type, {"tflops_fp16": 312})
        gpu_tflops = preset["tflops_fp16"]
        compute_time_s = flops_per_step / (gpu_tflops * 1e12) / tp  # split across TP

        # DP communication: ring all-reduce
        model_size_bytes = self._param_count * 2 / tp / pp
        dp_bw = cluster.inter_node_bandwidth_gbps * 1e9 / 8 if dp > 1 else float("inf")
        dp_comm_s = 2 * model_size_bytes / dp_bw if dp > 1 else 0

        # TP communication: 2 all-reduces per layer (fwd + bwd)
        act_size = self.training.micro_batch_size * self.model.max_seq_length * self.model.hidden_size * 2
        tp_bw = cluster.intra_node_bandwidth_gbps * 1e9 / 8
        num_layers = self.model.num_layers // pp
        tp_comm_s = 2 * act_size * 2 * num_layers / tp_bw if tp > 1 else 0

        # Pipeline bubble
        num_mb = max(self.training.global_batch_size // (self.training.micro_batch_size * dp), pp)
        bubble_ratio = (pp - 1) / (num_mb + pp - 1) if pp > 1 else 0

        total_time = compute_time_s + dp_comm_s + tp_comm_s
        total_time *= (1 + bubble_ratio)

        return tokens_per_step / total_time if total_time > 0 else 0

    # ----- Validation -----

    def validate_config(self, dp: int, tp: int, pp: int, sp: bool, ep: int, num_gpus: int) -> List[str]:
        """Return list of validation errors (empty = valid)."""
        errors = []
        if dp * tp * pp != num_gpus:
            errors.append(f"dp*tp*pp ({dp}*{tp}*{pp}={dp*tp*pp}) != num_gpus ({num_gpus})")
        if self.model.num_layers % pp != 0:
            errors.append(f"num_layers ({self.model.num_layers}) not divisible by pp ({pp})")
        if self.model.num_attention_heads % tp != 0:
            errors.append(f"num_attention_heads ({self.model.num_attention_heads}) not divisible by tp ({tp})")
        if sp and tp == 1:
            errors.append("Sequence parallelism requires tp > 1")
        if ep > 1 and not self.model.use_moe:
            errors.append("Expert parallelism requires use_moe=True")
        return errors

    # ----- Recommendation -----

    def recommend(self, cluster: ClusterInfo, top_k: int = 3) -> List[ConfigRecommendation]:
        """Return top-k configurations ranked by estimated throughput."""
        n = cluster.num_gpus
        candidates = []

        # Generate valid (dp, tp, pp) combos
        for tp in [1, 2, 4, 8]:
            for pp in [1, 2, 4, 8]:
                if tp > n or pp > n or tp * pp > n:
                    continue
                if n % (tp * pp) != 0:
                    continue
                dp = n // (tp * pp)
                sp = tp > 1
                ep = 1

                errors = self.validate_config(dp, tp, pp, sp, ep, n)
                if errors:
                    continue

                mem = self.estimate_memory(dp, tp, pp, sp, ep)
                if mem > cluster.gpu_memory_gb * 0.9:  # 90% safety margin
                    continue

                throughput = self.estimate_throughput(dp, tp, pp, sp, ep, cluster)
                num_mb = max(self.training.global_batch_size // (self.training.micro_batch_size * dp), pp)
                bubble = (pp - 1) / (num_mb + pp - 1) if pp > 1 else 0

                candidates.append(ConfigRecommendation(
                    dp=dp, tp=tp, pp=pp, sp=sp, ep=ep,
                    estimated_memory_gb=mem,
                    estimated_throughput_tps=throughput,
                    bubble_ratio=bubble,
                    explanation=self._explain(dp, tp, pp, sp, ep, mem, throughput, bubble),
                ))

        # Sort by throughput descending
        candidates.sort(key=lambda c: c.estimated_throughput_tps, reverse=True)
        for i, c in enumerate(candidates[:top_k]):
            c.rank = i + 1
        return candidates[:top_k]

    def _explain(self, dp, tp, pp, sp, ep, mem, throughput, bubble) -> str:
        parts = [f"DP={dp}, TP={tp}, PP={pp}"]
        if sp:
            parts.append("SP=on")
        parts.append(f"Memory: {mem:.1f}GB")
        parts.append(f"Throughput: {throughput:,.0f} tok/s")
        if bubble > 0:
            parts.append(f"Bubble: {bubble*100:.1f}%")
        return " | ".join(parts)

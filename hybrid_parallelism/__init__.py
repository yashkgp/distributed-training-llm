"""
Hybrid Parallelism Training Pipeline for LLMs

This package implements multiple parallelism strategies for distributed LLM training:
- Data Parallelism (DP): Replicate model across GPUs, split batches
- Tensor Parallelism (TP): Split individual layers across GPUs
- Pipeline Parallelism (PP): Split model vertically across stages
- Sequence Parallelism (SP): Split sequence dimension for memory savings
- Expert Parallelism (EP): For Mixture-of-Experts routing
"""

from .config import ParallelConfig, ModelConfig, TrainingConfig, HybridParallelConfig
from .parallel_state import ParallelState

__version__ = "0.1.0"
__all__ = [
    "ParallelConfig",
    "ModelConfig",
    "TrainingConfig",
    "HybridParallelConfig",
    "ParallelState",
]

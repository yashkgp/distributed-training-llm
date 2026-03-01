"""
Parallel layers for hybrid parallelism.

This module provides tensor parallel, sequence parallel, and expert parallel
layer implementations.
"""

from .tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    ParallelAttention,
    ParallelMLP,
)
from .sequence_parallel import (
    SequenceParallelLayerNorm,
    SequenceParallelDropout,
)
from .embeddings import (
    ParallelEmbedding,
    VocabParallelEmbedding,
)
from .moe import (
    MoELayer,
    TopKGate,
    ExpertParallelMLP,
)

__all__ = [
    # Tensor parallel
    "ColumnParallelLinear",
    "RowParallelLinear",
    "ParallelAttention",
    "ParallelMLP",
    # Sequence parallel
    "SequenceParallelLayerNorm",
    "SequenceParallelDropout",
    # Embeddings
    "ParallelEmbedding",
    "VocabParallelEmbedding",
    # MoE
    "MoELayer",
    "TopKGate",
    "ExpertParallelMLP",
]

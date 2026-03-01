"""
Sequence parallel layers for distributed training.

Sequence parallelism partitions the sequence dimension across tensor parallel
ranks to reduce activation memory. This is especially useful for:
- LayerNorm: activations reduced from [B, S, H] to [B, S/tp, H]
- Dropout: same as LayerNorm
- Attention: all-gather before, reduce-scatter after

Key insight: When using tensor parallelism, activations are replicated
across TP ranks during LayerNorm/Dropout. Sequence parallelism instead
partitions the sequence dimension, reducing memory by tp_size.

Communication pattern:
    - Before attention: all-gather sequence dimension
    - After attention: reduce-scatter sequence dimension

Memory savings:
    - LayerNorm activations: S -> S/tp
    - Dropout activations: S -> S/tp
    - Total activation memory reduction: ~1/tp for these operations

Reference: Reducing Activation Recomputation in Large Transformer Models
           (https://arxiv.org/abs/2205.05198)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist

from ..parallel_state import ParallelState


# ============================================================================
# Sequence Parallel Communication Functions
# ============================================================================

class _AllGatherFromSequenceParallelRegion(torch.autograd.Function):
    """
    All-gather along sequence dimension in forward, reduce-scatter in backward.

    Used before attention to gather full sequence from partitioned state.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """
        All-gather input along specified dimension.

        Args:
            input_: Partitioned tensor [batch, seq/tp, hidden]
            dim: Dimension to gather along (default: 1 for sequence)

        Returns:
            Full tensor [batch, seq, hidden]
        """
        ctx.dim = dim
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return input_

        tp_group = ParallelState.get_tensor_parallel_group()

        # All-gather along specified dimension
        tensor_list = [torch.empty_like(input_) for _ in range(tp_size)]
        dist.all_gather(tensor_list, input_.contiguous(), group=tp_group)

        # Concatenate along dimension
        output = torch.cat(tensor_list, dim=dim)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Reduce-scatter gradients in backward."""
        dim = ctx.dim
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return grad_output, None

        tp_rank = ParallelState.get_tensor_parallel_rank()
        tp_group = ParallelState.get_tensor_parallel_group()

        # Reduce-scatter along dimension
        # Split gradient and reduce
        dim_size = grad_output.size(dim)
        assert dim_size % tp_size == 0
        split_size = dim_size // tp_size

        # Split into chunks
        grad_chunks = grad_output.chunk(tp_size, dim=dim)

        # Reduce-scatter: each rank gets sum of one chunk
        output = torch.empty_like(grad_chunks[0])
        dist.reduce_scatter(output, list(grad_chunks), group=tp_group)

        return output, None


class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    """
    Reduce-scatter along sequence dimension in forward, all-gather in backward.

    Used after attention to scatter results back to sequence parallel layout.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """
        Reduce-scatter input along specified dimension.

        Args:
            input_: Full tensor [batch, seq, hidden]
            dim: Dimension to scatter along (default: 1 for sequence)

        Returns:
            Partitioned tensor [batch, seq/tp, hidden]
        """
        ctx.dim = dim
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return input_

        tp_rank = ParallelState.get_tensor_parallel_rank()
        tp_group = ParallelState.get_tensor_parallel_group()

        # Split input along dimension
        dim_size = input_.size(dim)
        assert dim_size % tp_size == 0
        input_chunks = input_.chunk(tp_size, dim=dim)

        # Reduce-scatter
        output = torch.empty_like(input_chunks[0])
        dist.reduce_scatter(output, list(input_chunks), group=tp_group)

        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """All-gather gradients in backward."""
        dim = ctx.dim
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return grad_output, None

        tp_group = ParallelState.get_tensor_parallel_group()

        # All-gather gradients
        tensor_list = [torch.empty_like(grad_output) for _ in range(tp_size)]
        dist.all_gather(tensor_list, grad_output.contiguous(), group=tp_group)

        return torch.cat(tensor_list, dim=dim), None


# Functional wrappers
def all_gather_from_sequence_parallel_region(
    input_: torch.Tensor,
    dim: int = 1,
) -> torch.Tensor:
    """All-gather sequence parallel tensor (for use before attention)."""
    return _AllGatherFromSequenceParallelRegion.apply(input_, dim)


def reduce_scatter_to_sequence_parallel_region(
    input_: torch.Tensor,
    dim: int = 1,
) -> torch.Tensor:
    """Reduce-scatter to sequence parallel layout (for use after attention)."""
    return _ReduceScatterToSequenceParallelRegion.apply(input_, dim)


# ============================================================================
# Sequence Parallel Layers
# ============================================================================

class SequenceParallelLayerNorm(nn.Module):
    """
    Layer normalization with sequence parallelism.

    When sequence parallelism is enabled, the input sequence is partitioned
    across tensor parallel ranks. This layer:
    - Takes partitioned input [batch, seq/tp, hidden]
    - Normalizes locally (each position is independent)
    - Returns partitioned output [batch, seq/tp, hidden]

    This is mathematically equivalent to standard LayerNorm because
    normalization is applied per-position.

    Memory savings: activations reduced from [B, S, H] to [B, S/tp, H]

    Args:
        hidden_size: Hidden dimension to normalize over.
        eps: Epsilon for numerical stability.
        sequence_parallel: Whether to use sequence parallelism.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        sequence_parallel: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.eps = eps
        self.sequence_parallel = sequence_parallel

        # Learnable affine parameters
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization.

        Args:
            input_: Input tensor
                If sequence_parallel: [batch, seq/tp, hidden]
                Else: [batch, seq, hidden]

        Returns:
            Normalized tensor with same shape as input.
        """
        # LayerNorm is applied per-position, so it's the same whether
        # sequence is partitioned or not
        return nn.functional.layer_norm(
            input_,
            (self.hidden_size,),
            self.weight,
            self.bias,
            self.eps,
        )


class SequenceParallelDropout(nn.Module):
    """
    Dropout with sequence parallelism.

    When sequence parallelism is enabled, dropout is applied to the
    partitioned sequence. The dropout mask is independent per rank,
    which is correct because each rank has different sequence positions.

    Args:
        p: Dropout probability.
        sequence_parallel: Whether to use sequence parallelism.
    """

    def __init__(
        self,
        p: float = 0.1,
        sequence_parallel: bool = True,
    ):
        super().__init__()

        self.p = p
        self.sequence_parallel = sequence_parallel
        self.dropout = nn.Dropout(p)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """
        Apply dropout.

        Args:
            input_: Input tensor
                If sequence_parallel: [batch, seq/tp, hidden]
                Else: [batch, seq, hidden]

        Returns:
            Tensor with dropout applied, same shape as input.
        """
        return self.dropout(input_)


class SequenceParallelTransformerBlock(nn.Module):
    """
    Transformer block with sequence parallelism integration.

    This is a helper module that wraps attention and MLP with proper
    sequence parallel communication:

    1. Input arrives in sequence parallel layout [batch, seq/tp, hidden]
    2. LayerNorm (sequence parallel)
    3. All-gather for attention input [batch, seq, hidden]
    4. Attention
    5. Reduce-scatter to sequence parallel [batch, seq/tp, hidden]
    6. Residual connection
    7. LayerNorm (sequence parallel)
    8. All-gather for MLP input [batch, seq, hidden]
    9. MLP
    10. Reduce-scatter to sequence parallel [batch, seq/tp, hidden]
    11. Residual connection

    Args:
        attention: Attention module (should handle full sequence)
        mlp: MLP module (should handle full sequence)
        hidden_size: Hidden dimension.
        dropout: Dropout probability.
        sequence_parallel: Whether to use sequence parallelism.
    """

    def __init__(
        self,
        attention: nn.Module,
        mlp: nn.Module,
        hidden_size: int,
        dropout: float = 0.1,
        sequence_parallel: bool = True,
    ):
        super().__init__()

        self.attention = attention
        self.mlp = mlp
        self.sequence_parallel = sequence_parallel

        # Layer norms (in sequence parallel layout)
        self.ln1 = SequenceParallelLayerNorm(
            hidden_size,
            sequence_parallel=sequence_parallel,
        )
        self.ln2 = SequenceParallelLayerNorm(
            hidden_size,
            sequence_parallel=sequence_parallel,
        )

        # Dropouts (in sequence parallel layout)
        self.dropout1 = SequenceParallelDropout(
            dropout,
            sequence_parallel=sequence_parallel,
        )
        self.dropout2 = SequenceParallelDropout(
            dropout,
            sequence_parallel=sequence_parallel,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with sequence parallelism.

        Args:
            hidden_states: Input tensor [batch, seq/tp, hidden] if SP else [batch, seq, hidden]
            attention_mask: Attention mask

        Returns:
            Output tensor, same shape as input.
        """
        # Pre-norm for attention
        residual = hidden_states
        hidden_states = self.ln1(hidden_states)

        if self.sequence_parallel:
            # All-gather for attention (need full sequence)
            hidden_states = all_gather_from_sequence_parallel_region(hidden_states)

        # Attention
        attn_output = self.attention(hidden_states, attention_mask=attention_mask)

        if self.sequence_parallel:
            # Reduce-scatter back to SP layout
            attn_output = reduce_scatter_to_sequence_parallel_region(attn_output)

        # Residual + dropout
        hidden_states = residual + self.dropout1(attn_output)

        # Pre-norm for MLP
        residual = hidden_states
        hidden_states = self.ln2(hidden_states)

        if self.sequence_parallel:
            # All-gather for MLP (need full sequence)
            hidden_states = all_gather_from_sequence_parallel_region(hidden_states)

        # MLP
        mlp_output = self.mlp(hidden_states)

        if self.sequence_parallel:
            # Reduce-scatter back to SP layout
            mlp_output = reduce_scatter_to_sequence_parallel_region(mlp_output)

        # Residual + dropout
        hidden_states = residual + self.dropout2(mlp_output)

        return hidden_states


class SequenceParallelWrapper(nn.Module):
    """
    Wrapper to convert any module to work with sequence parallelism.

    This wrapper handles the all-gather before the module and reduce-scatter
    after the module, allowing non-SP-aware modules to be used in an SP context.

    Usage:
        sp_attention = SequenceParallelWrapper(
            ParallelAttention(...),
            gather_input=True,
            scatter_output=True,
        )

    Args:
        module: Module to wrap.
        gather_input: If True, all-gather input before module.
        scatter_output: If True, reduce-scatter output after module.
    """

    def __init__(
        self,
        module: nn.Module,
        gather_input: bool = True,
        scatter_output: bool = True,
    ):
        super().__init__()

        self.module = module
        self.gather_input = gather_input
        self.scatter_output = scatter_output

    def forward(self, input_: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward with optional all-gather/reduce-scatter.

        Args:
            input_: Input tensor [batch, seq/tp, hidden]
            **kwargs: Additional arguments passed to wrapped module.

        Returns:
            Output tensor [batch, seq/tp, hidden] if scatter_output else [batch, seq, hidden]
        """
        if self.gather_input:
            input_ = all_gather_from_sequence_parallel_region(input_)

        output = self.module(input_, **kwargs)

        if self.scatter_output:
            output = reduce_scatter_to_sequence_parallel_region(output)

        return output

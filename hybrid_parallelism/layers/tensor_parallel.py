"""
Tensor parallel layers for distributed training.

This module implements Megatron-LM style tensor parallelism where individual
layers are split across multiple GPUs. Key concepts:

Column Parallel Linear:
    - Splits weight matrix columns: W = [W_0 | W_1 | ... | W_{tp-1}]
    - Each GPU computes: Y_i = X @ W_i^T
    - Output is partitioned across GPUs (no communication in forward)
    - Backward: all-reduce gradients w.r.t. input

Row Parallel Linear:
    - Splits weight matrix rows: W = [W_0; W_1; ...; W_{tp-1}]
    - Input must be partitioned: X = [X_0 | X_1 | ...]
    - Each GPU computes: Y_i = X_i @ W_i^T
    - Forward: all-reduce to sum partial results
    - Backward: no communication for weight gradients

The combination of Column -> Row parallel eliminates one all-reduce
in the forward pass (output of Column is already partitioned for Row input).

Reference: Megatron-LM paper (https://arxiv.org/abs/1909.08053)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from ..parallel_state import ParallelState


# ============================================================================
# Autograd Functions for Tensor Parallelism
# ============================================================================

class _CopyToModelParallelRegion(torch.autograd.Function):
    """
    Identity in forward, all-reduce in backward.

    Used at the START of a tensor parallel region. In forward, input is
    copied to all TP ranks (identity). In backward, gradients are summed
    across TP ranks (all-reduce).

    This is used when input to a TP region comes from outside (e.g., from
    a non-TP layer or from the previous pipeline stage).
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor) -> torch.Tensor:
        return input_

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # All-reduce gradients across tensor parallel group
        tp_group = ParallelState.get_tensor_parallel_group()
        if tp_group is not None and ParallelState.get_tensor_parallel_size() > 1:
            dist.all_reduce(grad_output, group=tp_group)
        return grad_output


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """
    All-reduce in forward, identity in backward.

    Used at the END of a tensor parallel region. In forward, outputs from
    all TP ranks are summed (all-reduce). In backward, gradient flows
    through unchanged (identity).

    This is used when output from a TP region goes outside (e.g., to a
    non-TP layer or to the next pipeline stage).
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor) -> torch.Tensor:
        tp_group = ParallelState.get_tensor_parallel_group()
        if tp_group is not None and ParallelState.get_tensor_parallel_size() > 1:
            dist.all_reduce(input_, group=tp_group)
        return input_

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class _GatherFromModelParallelRegion(torch.autograd.Function):
    """
    All-gather in forward, split in backward.

    Gathers partitioned tensors from all TP ranks along the last dimension.
    Used when you need the full tensor after column-parallel computation.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor) -> torch.Tensor:
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return input_

        tp_group = ParallelState.get_tensor_parallel_group()

        # All-gather along last dimension
        tensor_list = [torch.empty_like(input_) for _ in range(tp_size)]
        dist.all_gather(tensor_list, input_, group=tp_group)

        # Concatenate along last dimension
        output = torch.cat(tensor_list, dim=-1)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return grad_output

        tp_rank = ParallelState.get_tensor_parallel_rank()

        # Split gradient along last dimension
        dim_size = grad_output.size(-1)
        assert dim_size % tp_size == 0
        split_size = dim_size // tp_size

        # Return only this rank's portion
        grad_input = grad_output[..., tp_rank * split_size : (tp_rank + 1) * split_size]
        return grad_input.contiguous()


class _ScatterToModelParallelRegion(torch.autograd.Function):
    """
    Split in forward, all-gather in backward.

    Splits a tensor across TP ranks along the last dimension.
    Inverse of _GatherFromModelParallelRegion.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor) -> torch.Tensor:
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return input_

        tp_rank = ParallelState.get_tensor_parallel_rank()

        # Split along last dimension
        dim_size = input_.size(-1)
        assert dim_size % tp_size == 0
        split_size = dim_size // tp_size

        output = input_[..., tp_rank * split_size : (tp_rank + 1) * split_size]
        return output.contiguous()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        tp_size = ParallelState.get_tensor_parallel_size()
        if tp_size == 1:
            return grad_output

        tp_group = ParallelState.get_tensor_parallel_group()

        # All-gather gradients
        tensor_list = [torch.empty_like(grad_output) for _ in range(tp_size)]
        dist.all_gather(tensor_list, grad_output, group=tp_group)

        return torch.cat(tensor_list, dim=-1)


# Functional wrappers
def copy_to_model_parallel_region(input_: torch.Tensor) -> torch.Tensor:
    """Copy input to tensor parallel region (identity forward, all-reduce backward)."""
    return _CopyToModelParallelRegion.apply(input_)


def reduce_from_model_parallel_region(input_: torch.Tensor) -> torch.Tensor:
    """Reduce from tensor parallel region (all-reduce forward, identity backward)."""
    return _ReduceFromModelParallelRegion.apply(input_)


def gather_from_model_parallel_region(input_: torch.Tensor) -> torch.Tensor:
    """Gather from tensor parallel region (all-gather forward, split backward)."""
    return _GatherFromModelParallelRegion.apply(input_)


def scatter_to_model_parallel_region(input_: torch.Tensor) -> torch.Tensor:
    """Scatter to tensor parallel region (split forward, all-gather backward)."""
    return _ScatterToModelParallelRegion.apply(input_)


# ============================================================================
# Tensor Parallel Linear Layers
# ============================================================================

class ColumnParallelLinear(nn.Module):
    """
    Linear layer with column parallelism.

    The weight matrix is split along the output dimension (columns):
        W_full = [W_0 | W_1 | ... | W_{tp-1}]
        where W_i is on GPU i

    Each GPU computes:
        Y_i = X @ W_i^T + bias_i

    The output Y is partitioned across GPUs (output_size_per_partition = output_size / tp).

    Args:
        input_size: Input dimension.
        output_size: Output dimension (will be divided by TP size).
        bias: Whether to add bias.
        gather_output: If True, all-gather output so all GPUs have full output.
            Set False when followed by RowParallelLinear.
        skip_bias_add: If True, return bias separately for fused operations.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gather_output: bool = True,
        skip_bias_add: bool = False,
        init_method: Optional[callable] = None,
    ):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size
        self.gather_output = gather_output
        self.skip_bias_add = skip_bias_add

        # Get tensor parallel info
        tp_size = ParallelState.get_tensor_parallel_size()
        tp_rank = ParallelState.get_tensor_parallel_rank()

        # Divide output dimension across TP ranks
        assert output_size % tp_size == 0, \
            f"output_size ({output_size}) must be divisible by tp_size ({tp_size})"
        self.output_size_per_partition = output_size // tp_size

        # Create weight: [output_per_partition, input]
        self.weight = nn.Parameter(
            torch.empty(self.output_size_per_partition, input_size)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(self.output_size_per_partition))
        else:
            self.register_parameter("bias", None)

        # Initialize weights
        self._init_weights(init_method)

    def _init_weights(self, init_method: Optional[callable] = None):
        """Initialize weights with proper scaling for tensor parallelism."""
        if init_method is not None:
            init_method(self.weight)
        else:
            # Default: Xavier uniform scaled for TP
            nn.init.xavier_uniform_(self.weight)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self, input_: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with column parallelism.

        Args:
            input_: Input tensor of shape [batch, seq, input_size]

        Returns:
            If skip_bias_add: (output, bias) where output has no bias added
            Else: (output_with_bias, None)
        """
        # Copy input to all TP ranks (identity forward, all-reduce backward)
        input_parallel = copy_to_model_parallel_region(input_)

        # Linear transformation: [batch, seq, output_per_partition]
        output_parallel = F.linear(input_parallel, self.weight)

        if self.gather_output:
            # Gather output from all TP ranks: [batch, seq, output_size]
            output = gather_from_model_parallel_region(output_parallel)
        else:
            output = output_parallel

        # Handle bias
        if self.skip_bias_add:
            return output, self.bias
        else:
            if self.bias is not None:
                output = output + self.bias
            return output, None


class RowParallelLinear(nn.Module):
    """
    Linear layer with row parallelism.

    The weight matrix is split along the input dimension (rows):
        W_full = [W_0; W_1; ...; W_{tp-1}]
        where W_i is on GPU i

    Each GPU computes:
        Y_i = X_i @ W_i^T

    The output Y is the sum of partial results (all-reduce).

    Args:
        input_size: Input dimension (will be divided by TP size).
        output_size: Output dimension.
        bias: Whether to add bias (only on one rank to avoid duplication).
        input_is_parallel: If True, input is already partitioned.
            Set True when preceded by ColumnParallelLinear.
        skip_bias_add: If True, return bias separately for fused operations.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        input_is_parallel: bool = False,
        skip_bias_add: bool = False,
        init_method: Optional[callable] = None,
    ):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size
        self.input_is_parallel = input_is_parallel
        self.skip_bias_add = skip_bias_add

        # Get tensor parallel info
        tp_size = ParallelState.get_tensor_parallel_size()
        tp_rank = ParallelState.get_tensor_parallel_rank()

        # Divide input dimension across TP ranks
        assert input_size % tp_size == 0, \
            f"input_size ({input_size}) must be divisible by tp_size ({tp_size})"
        self.input_size_per_partition = input_size // tp_size

        # Create weight: [output, input_per_partition]
        self.weight = nn.Parameter(
            torch.empty(output_size, self.input_size_per_partition)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
        else:
            self.register_parameter("bias", None)

        # Initialize weights
        self._init_weights(init_method)

    def _init_weights(self, init_method: Optional[callable] = None):
        """Initialize weights with proper scaling for tensor parallelism."""
        if init_method is not None:
            init_method(self.weight)
        else:
            # Default: Xavier uniform scaled for TP
            nn.init.xavier_uniform_(self.weight)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self, input_: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with row parallelism.

        Args:
            input_: Input tensor. If input_is_parallel=False, shape is
                [batch, seq, input_size]. If True, shape is
                [batch, seq, input_size_per_partition].

        Returns:
            If skip_bias_add: (output, bias) where output has no bias added
            Else: (output_with_bias, None)
        """
        # Handle input partitioning
        if self.input_is_parallel:
            input_parallel = input_
        else:
            # Split input across TP ranks
            input_parallel = scatter_to_model_parallel_region(input_)

        # Linear transformation: [batch, seq, output_size]
        output_parallel = F.linear(input_parallel, self.weight)

        # All-reduce to sum partial results
        output = reduce_from_model_parallel_region(output_parallel)

        # Handle bias (only after reduction to avoid duplication)
        if self.skip_bias_add:
            return output, self.bias
        else:
            if self.bias is not None:
                output = output + self.bias
            return output, None


# ============================================================================
# Tensor Parallel Attention
# ============================================================================

class ParallelAttention(nn.Module):
    """
    Multi-head attention with tensor parallelism.

    Attention heads are split across TP ranks:
        - Each rank handles (num_heads / tp_size) heads
        - Q, K, V projections use ColumnParallelLinear (output partitioned)
        - Output projection uses RowParallelLinear (input partitioned)

    This eliminates all-reduce between Q/K/V and output projections.

    Args:
        hidden_size: Model hidden dimension.
        num_attention_heads: Total number of attention heads.
        num_kv_heads: Number of key-value heads (for GQA). None = num_attention_heads.
        attention_dropout: Dropout probability for attention weights.
        use_rotary: Whether to use rotary position embeddings.
        max_seq_length: Maximum sequence length (for rotary cache).
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_kv_heads: Optional[int] = None,
        attention_dropout: float = 0.0,
        use_rotary: bool = True,
        max_seq_length: int = 2048,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads or num_attention_heads
        self.attention_dropout = attention_dropout
        self.use_rotary = use_rotary

        # Head dimensions
        self.head_dim = hidden_size // num_attention_heads

        # Get tensor parallel info
        tp_size = ParallelState.get_tensor_parallel_size()
        assert num_attention_heads % tp_size == 0, \
            f"num_attention_heads ({num_attention_heads}) must be divisible by tp_size ({tp_size})"
        assert self.num_kv_heads % tp_size == 0, \
            f"num_kv_heads ({self.num_kv_heads}) must be divisible by tp_size ({tp_size})"

        self.num_heads_per_partition = num_attention_heads // tp_size
        self.num_kv_heads_per_partition = self.num_kv_heads // tp_size

        # Q, K, V projections (column parallel - output partitioned by heads)
        # Q: [hidden_size] -> [num_heads * head_dim]
        # K, V: [hidden_size] -> [num_kv_heads * head_dim]
        self.q_proj = ColumnParallelLinear(
            hidden_size,
            num_attention_heads * self.head_dim,
            bias=False,
            gather_output=False,  # Keep partitioned for attention
        )

        # For GQA, K and V may have fewer heads
        self.k_proj = ColumnParallelLinear(
            hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            gather_output=False,
        )

        self.v_proj = ColumnParallelLinear(
            hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            gather_output=False,
        )

        # Output projection (row parallel - input partitioned by heads)
        self.o_proj = RowParallelLinear(
            num_attention_heads * self.head_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,  # Input is partitioned from attention output
        )

        # Attention dropout
        self.attn_dropout = nn.Dropout(attention_dropout)

        # Rotary embeddings (computed once, cached)
        if use_rotary:
            self._init_rotary_embeddings(max_seq_length)

    def _init_rotary_embeddings(self, max_seq_length: int):
        """Initialize rotary position embeddings."""
        # Compute inverse frequencies
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Pre-compute cos/sin for positions up to max_seq_length
        positions = torch.arange(max_seq_length).float()
        freqs = torch.outer(positions, inv_freq)  # [seq, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq, head_dim]

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _apply_rotary_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embeddings to Q and K.

        Args:
            q: Query tensor [batch, heads, seq, head_dim]
            k: Key tensor [batch, kv_heads, seq, head_dim]
            positions: Position indices [batch, seq] or None for 0..seq-1

        Returns:
            Rotated (q, k) tensors.
        """
        seq_len = q.size(2)

        if positions is None:
            cos = self.cos_cached[:seq_len]
            sin = self.sin_cached[:seq_len]
        else:
            cos = self.cos_cached[positions]
            sin = self.sin_cached[positions]

        # Rotate Q
        q_rot = self._rotate_half(q)
        q = q * cos + q_rot * sin

        # Rotate K
        k_rot = self._rotate_half(k)
        k = k * cos + k_rot * sin

        return q, k

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate half the hidden dims of input."""
        x1 = x[..., : x.size(-1) // 2]
        x2 = x[..., x.size(-1) // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for tensor parallel attention.

        Args:
            hidden_states: Input tensor [batch, seq, hidden_size]
            attention_mask: Attention mask [batch, 1, seq, seq] or None
            positions: Position indices for rotary embeddings

        Returns:
            Output tensor [batch, seq, hidden_size]
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Project Q, K, V (column parallel)
        q, _ = self.q_proj(hidden_states)  # [batch, seq, heads_per_part * head_dim]
        k, _ = self.k_proj(hidden_states)  # [batch, seq, kv_heads_per_part * head_dim]
        v, _ = self.v_proj(hidden_states)  # [batch, seq, kv_heads_per_part * head_dim]

        # Reshape to [batch, heads, seq, head_dim]
        q = q.view(batch_size, seq_len, self.num_heads_per_partition, self.head_dim)
        q = q.transpose(1, 2)  # [batch, heads, seq, head_dim]

        k = k.view(batch_size, seq_len, self.num_kv_heads_per_partition, self.head_dim)
        k = k.transpose(1, 2)

        v = v.view(batch_size, seq_len, self.num_kv_heads_per_partition, self.head_dim)
        v = v.transpose(1, 2)

        # Apply rotary embeddings
        if self.use_rotary:
            q, k = self._apply_rotary_emb(q, k, positions)

        # Expand K, V for grouped-query attention if needed
        if self.num_kv_heads_per_partition < self.num_heads_per_partition:
            repeat_factor = self.num_heads_per_partition // self.num_kv_heads_per_partition
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply attention mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Compute attention output
        attn_output = torch.matmul(attn_weights, v)  # [batch, heads, seq, head_dim]

        # Reshape back: [batch, seq, heads_per_partition * head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(
            batch_size, seq_len, self.num_heads_per_partition * self.head_dim
        )

        # Output projection (row parallel)
        output, _ = self.o_proj(attn_output)

        return output


# ============================================================================
# Tensor Parallel MLP
# ============================================================================

class ParallelMLP(nn.Module):
    """
    Feed-forward network with tensor parallelism.

    Uses the standard transformer FFN structure:
        FFN(x) = down_proj(activation(gate_proj(x)) * up_proj(x))

    Or for non-gated:
        FFN(x) = down_proj(activation(up_proj(x)))

    Tensor parallelism:
        - up_proj/gate_proj: ColumnParallelLinear (output partitioned)
        - down_proj: RowParallelLinear (input partitioned)

    This eliminates all-reduce between up and down projections.

    Args:
        hidden_size: Model hidden dimension.
        ffn_hidden_size: FFN intermediate dimension.
        activation: Activation function ('gelu', 'silu', 'relu').
        use_gated: Whether to use gated activation (SwiGLU/GeGLU).
        dropout: Dropout probability after FFN.
    """

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        activation: str = "silu",
        use_gated: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.ffn_hidden_size = ffn_hidden_size
        self.use_gated = use_gated

        # Activation function
        if activation == "gelu":
            self.activation = F.gelu
        elif activation == "silu":
            self.activation = F.silu
        elif activation == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"Unknown activation: {activation}")

        if use_gated:
            # Gated activation: need separate gate and up projections
            # Combined into single linear for efficiency
            self.gate_up_proj = ColumnParallelLinear(
                hidden_size,
                ffn_hidden_size * 2,  # gate + up combined
                bias=False,
                gather_output=False,
            )
        else:
            # Standard: single up projection
            self.up_proj = ColumnParallelLinear(
                hidden_size,
                ffn_hidden_size,
                bias=False,
                gather_output=False,
            )

        # Down projection (row parallel)
        self.down_proj = RowParallelLinear(
            ffn_hidden_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for tensor parallel MLP.

        Args:
            hidden_states: Input tensor [batch, seq, hidden_size]

        Returns:
            Output tensor [batch, seq, hidden_size]
        """
        if self.use_gated:
            # Gated activation (SwiGLU-style)
            gate_up, _ = self.gate_up_proj(hidden_states)

            # Split into gate and up
            gate, up = gate_up.chunk(2, dim=-1)

            # activation(gate) * up
            hidden = self.activation(gate) * up
        else:
            # Standard activation
            up, _ = self.up_proj(hidden_states)
            hidden = self.activation(up)

        # Down projection
        output, _ = self.down_proj(hidden)
        output = self.dropout(output)

        return output

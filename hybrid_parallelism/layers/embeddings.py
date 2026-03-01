"""
Parallel embedding layers for distributed training.

This module implements vocabulary parallel embeddings where the embedding
table is split across tensor parallel ranks.

Vocabulary Parallel Embedding:
    - Embedding table split by vocabulary: E = [E_0; E_1; ...; E_{tp-1}]
    - Each rank holds (vocab_size / tp_size) embeddings
    - Forward: mask tokens not in local range, lookup, all-reduce
    - This reduces memory per GPU for large vocabularies

Parallel Embedding (generic):
    - Can split by either vocabulary or embedding dimension
    - Used for position embeddings or other embedding tables

Reference: Megatron-LM paper (https://arxiv.org/abs/1909.08053)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist

from ..parallel_state import ParallelState


class VocabParallelEmbedding(nn.Module):
    """
    Embedding layer with vocabulary parallelism.

    The embedding table is split along the vocabulary dimension:
        E_full = [E_0; E_1; ...; E_{tp-1}]
        where E_i contains embeddings for tokens [i*chunk, (i+1)*chunk)

    Each GPU only stores its vocabulary partition, reducing memory by tp_size.

    Forward pass:
        1. Mask out tokens not in local vocabulary range
        2. Remap token indices to local range
        3. Lookup embeddings locally
        4. All-reduce to combine results from all ranks

    Args:
        num_embeddings: Total vocabulary size.
        embedding_dim: Embedding dimension.
        padding_idx: Token index for padding (receives zero embedding).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

        # Get tensor parallel info
        tp_size = ParallelState.get_tensor_parallel_size()
        tp_rank = ParallelState.get_tensor_parallel_rank()

        # Compute vocabulary partition for this rank
        # vocab_size may not divide evenly, so handle remainder
        self.vocab_start_idx = tp_rank * (num_embeddings // tp_size)
        self.vocab_end_idx = (tp_rank + 1) * (num_embeddings // tp_size)

        # Last rank gets any remainder
        if tp_rank == tp_size - 1:
            self.vocab_end_idx = num_embeddings

        self.num_embeddings_per_partition = self.vocab_end_idx - self.vocab_start_idx

        # Create local embedding table
        self.weight = nn.Parameter(
            torch.empty(self.num_embeddings_per_partition, embedding_dim)
        )

        # Initialize
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding weights."""
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        # Handle padding index
        if self.padding_idx is not None:
            # Check if padding_idx is in this rank's partition
            if self.vocab_start_idx <= self.padding_idx < self.vocab_end_idx:
                local_idx = self.padding_idx - self.vocab_start_idx
                with torch.no_grad():
                    self.weight[local_idx].zero_()

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for vocabulary parallel embedding.

        Args:
            input_: Token indices [batch, seq]

        Returns:
            Embeddings [batch, seq, embedding_dim]
        """
        # Identify which tokens are in this rank's vocabulary partition
        input_mask = (input_ >= self.vocab_start_idx) & (input_ < self.vocab_end_idx)

        # Remap token indices to local range (masked tokens get 0)
        input_local = input_ - self.vocab_start_idx
        input_local = input_local * input_mask  # Out-of-range -> 0

        # Lookup embeddings
        output_parallel = torch.nn.functional.embedding(
            input_local,
            self.weight,
            padding_idx=None,  # We handle padding separately
        )

        # Zero out embeddings for tokens not in this partition
        output_parallel = output_parallel * input_mask.unsqueeze(-1).float()

        # All-reduce to combine embeddings from all ranks
        tp_group = ParallelState.get_tensor_parallel_group()
        if tp_group is not None and ParallelState.get_tensor_parallel_size() > 1:
            dist.all_reduce(output_parallel, group=tp_group)

        return output_parallel


class ParallelEmbedding(nn.Module):
    """
    Generic parallel embedding that can split by vocab or embedding dimension.

    This is useful for embeddings other than the main vocabulary, such as
    position embeddings or segment embeddings.

    Args:
        num_embeddings: Number of embeddings.
        embedding_dim: Embedding dimension (will be divided by TP if split_embed_dim=True).
        split_embed_dim: If True, split embedding dimension across TP ranks.
            If False, replicate full embedding on each rank (no communication).
        padding_idx: Token index for padding.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        split_embed_dim: bool = False,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.split_embed_dim = split_embed_dim
        self.padding_idx = padding_idx

        if split_embed_dim:
            # Split embedding dimension across TP ranks
            tp_size = ParallelState.get_tensor_parallel_size()
            assert embedding_dim % tp_size == 0, \
                f"embedding_dim ({embedding_dim}) must be divisible by tp_size ({tp_size})"
            self.embedding_dim_per_partition = embedding_dim // tp_size
        else:
            # Full embedding replicated on each rank
            self.embedding_dim_per_partition = embedding_dim

        # Create embedding table
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, self.embedding_dim_per_partition)
        )

        # Initialize
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding weights."""
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if self.padding_idx is not None:
            with torch.no_grad():
                self.weight[self.padding_idx].zero_()

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for parallel embedding.

        Args:
            input_: Token/position indices [batch, seq] or [batch, seq, ...]

        Returns:
            Embeddings. Shape depends on split_embed_dim:
                If split: [batch, seq, embedding_dim_per_partition]
                If not split: [batch, seq, embedding_dim]
        """
        output = torch.nn.functional.embedding(
            input_,
            self.weight,
            padding_idx=self.padding_idx,
        )

        if self.split_embed_dim:
            # Output is already partitioned, caller may need to gather
            pass
        else:
            # Output is replicated, no communication needed
            pass

        return output


class ParallelLMHead(nn.Module):
    """
    Language model output head with vocabulary parallelism.

    Computes logits over vocabulary, split across tensor parallel ranks.
    Each rank computes logits for its vocabulary partition, then results
    are gathered for the final output.

    Often shares weights with the input embedding (weight tying).

    Args:
        hidden_size: Input hidden dimension.
        vocab_size: Total vocabulary size.
        bias: Whether to include bias term.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        bias: bool = False,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

        # Get tensor parallel info
        tp_size = ParallelState.get_tensor_parallel_size()
        tp_rank = ParallelState.get_tensor_parallel_rank()

        # Compute vocabulary partition
        self.vocab_start_idx = tp_rank * (vocab_size // tp_size)
        self.vocab_end_idx = (tp_rank + 1) * (vocab_size // tp_size)
        if tp_rank == tp_size - 1:
            self.vocab_end_idx = vocab_size

        self.vocab_size_per_partition = self.vocab_end_idx - self.vocab_start_idx

        # Weight: [vocab_per_partition, hidden_size]
        self.weight = nn.Parameter(
            torch.empty(self.vocab_size_per_partition, hidden_size)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(self.vocab_size_per_partition))
        else:
            self.register_parameter("bias", None)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        gather_output: bool = True,
    ) -> torch.Tensor:
        """
        Compute vocabulary logits.

        Args:
            hidden_states: [batch, seq, hidden_size]
            gather_output: If True, gather logits from all TP ranks.

        Returns:
            If gather_output: [batch, seq, vocab_size]
            Else: [batch, seq, vocab_size_per_partition]
        """
        # Compute logits for local vocabulary partition
        logits_parallel = torch.nn.functional.linear(
            hidden_states,
            self.weight,
            self.bias,
        )  # [batch, seq, vocab_per_partition]

        if gather_output:
            # Gather logits from all TP ranks
            tp_size = ParallelState.get_tensor_parallel_size()
            if tp_size > 1:
                tp_group = ParallelState.get_tensor_parallel_group()
                tensor_list = [torch.empty_like(logits_parallel) for _ in range(tp_size)]
                dist.all_gather(tensor_list, logits_parallel, group=tp_group)
                logits = torch.cat(tensor_list, dim=-1)
            else:
                logits = logits_parallel
        else:
            logits = logits_parallel

        return logits

    def tie_weights(self, embedding: VocabParallelEmbedding):
        """
        Tie weights with input embedding.

        Args:
            embedding: VocabParallelEmbedding to share weights with.
        """
        # Verify dimensions match
        assert self.vocab_size_per_partition == embedding.num_embeddings_per_partition
        assert self.hidden_size == embedding.embedding_dim

        # Share weight (embedding.weight is [vocab_per_part, hidden], need transpose for LM head)
        # Actually, for tied weights, we directly share the parameter
        self.weight = embedding.weight

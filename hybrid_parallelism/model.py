"""
Hybrid Parallel Transformer Model.

This module implements a GPT-style transformer model with full support for:
- Tensor Parallelism (TP): Attention and FFN layers split across GPUs
- Pipeline Parallelism (PP): Model layers distributed across stages
- Sequence Parallelism (SP): Sequence dimension partitioned for memory savings
- Expert Parallelism (EP): MoE layers with distributed experts

Architecture:
    - Decoder-only transformer (GPT-style)
    - Pre-norm architecture (LayerNorm before attention/FFN)
    - Optional MoE layers at configurable frequency
    - RoPE positional embeddings
    - Grouped-query attention support
"""

from typing import Optional, Tuple, List
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HybridParallelConfig, ModelConfig, ParallelConfig
from .parallel_state import ParallelState
from .layers.tensor_parallel import ParallelAttention, ParallelMLP
from .layers.embeddings import VocabParallelEmbedding, ParallelLMHead
from .layers.sequence_parallel import (
    SequenceParallelLayerNorm,
    all_gather_from_sequence_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from .layers.moe import MoELayer


class TransformerBlock(nn.Module):
    """
    Single transformer block with hybrid parallelism support.

    Architecture (Pre-norm):
        x = x + Attention(LayerNorm(x))
        x = x + FFN(LayerNorm(x))

    Parallelism:
        - LayerNorm: Sequence parallel (if enabled)
        - Attention: Tensor parallel
        - FFN/MoE: Tensor parallel / Expert parallel

    Args:
        config: Full hybrid parallel configuration.
        layer_idx: Index of this layer in the model.
        use_moe: Whether this layer uses MoE for FFN.
    """

    def __init__(
        self,
        config: HybridParallelConfig,
        layer_idx: int,
        use_moe: bool = False,
    ):
        super().__init__()

        self.config = config
        self.layer_idx = layer_idx
        self.use_moe = use_moe
        self.sequence_parallel = config.parallel.sequence_parallel

        hidden_size = config.model.hidden_size
        num_heads = config.model.num_attention_heads
        num_kv_heads = config.model.num_kv_heads
        ffn_hidden = config.model.ffn_hidden_size
        dropout = config.model.dropout

        # Layer norms (sequence parallel aware)
        self.ln1 = SequenceParallelLayerNorm(
            hidden_size,
            eps=config.model.layer_norm_epsilon,
            sequence_parallel=self.sequence_parallel,
        )
        self.ln2 = SequenceParallelLayerNorm(
            hidden_size,
            eps=config.model.layer_norm_epsilon,
            sequence_parallel=self.sequence_parallel,
        )

        # Attention (tensor parallel)
        self.attention = ParallelAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            attention_dropout=config.model.attention_dropout,
            use_rotary=config.model.use_rotary_embeddings,
            max_seq_length=config.model.max_seq_length,
        )

        # FFN: either MoE or standard (tensor parallel)
        if use_moe:
            self.ffn = MoELayer(
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden,
                num_experts=config.parallel.num_experts,
                top_k=config.parallel.top_k_experts,
                dropout=dropout,
            )
        else:
            self.ffn = ParallelMLP(
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden,
                dropout=dropout,
            )

        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for transformer block.

        Args:
            hidden_states: Input tensor
                If SP: [batch, seq/tp, hidden]
                Else: [batch, seq, hidden]
            attention_mask: Causal attention mask
            positions: Position indices for RoPE

        Returns:
            Tuple of (output, aux_loss) where aux_loss is MoE load balancing loss
        """
        # Pre-norm for attention
        residual = hidden_states
        hidden_states = self.ln1(hidden_states)

        # Handle sequence parallelism for attention
        if self.sequence_parallel:
            # All-gather sequence for attention (needs full sequence)
            hidden_states = all_gather_from_sequence_parallel_region(hidden_states)

        # Attention
        attn_output = self.attention(hidden_states, attention_mask, positions)

        # Handle sequence parallelism after attention
        if self.sequence_parallel:
            # Reduce-scatter back to SP layout
            attn_output = reduce_scatter_to_sequence_parallel_region(attn_output)

        # Residual connection
        hidden_states = residual + self.dropout1(attn_output)

        # Pre-norm for FFN
        residual = hidden_states
        hidden_states = self.ln2(hidden_states)

        # Handle sequence parallelism for FFN
        if self.sequence_parallel:
            hidden_states = all_gather_from_sequence_parallel_region(hidden_states)

        # FFN (MoE or standard)
        aux_loss = None
        if self.use_moe:
            ffn_output, aux_loss = self.ffn(hidden_states)
        else:
            ffn_output = self.ffn(hidden_states)

        # Handle sequence parallelism after FFN
        if self.sequence_parallel:
            ffn_output = reduce_scatter_to_sequence_parallel_region(ffn_output)

        # Residual connection
        hidden_states = residual + self.dropout2(ffn_output)

        return hidden_states, aux_loss


class HybridParallelTransformer(nn.Module):
    """
    Full transformer model with hybrid parallelism.

    Supports:
        - Data Parallelism (DP): via distributed optimizer
        - Tensor Parallelism (TP): via parallel layers
        - Pipeline Parallelism (PP): via layer partitioning
        - Sequence Parallelism (SP): via sequence partitioning
        - Expert Parallelism (EP): via MoE layers

    For pipeline parallelism, this class creates only the layers
    assigned to the current pipeline stage.

    Args:
        config: Full hybrid parallel configuration.
    """

    def __init__(self, config: HybridParallelConfig):
        super().__init__()

        self.config = config
        self.hidden_size = config.model.hidden_size
        self.num_layers = config.model.num_layers
        self.vocab_size = config.model.vocab_size
        self.max_seq_length = config.model.max_seq_length

        # Pipeline parallelism: determine which layers this stage owns
        self.pp_rank = ParallelState.get_pipeline_parallel_rank()
        self.pp_size = ParallelState.get_pipeline_parallel_size()

        self.layer_start, self.layer_end = ParallelState.get_layers_for_pipeline_stage(
            self.num_layers
        )
        self.num_local_layers = self.layer_end - self.layer_start

        # First stage: includes embedding
        # Last stage: includes output head
        self.is_first_stage = ParallelState.is_pipeline_first_stage()
        self.is_last_stage = ParallelState.is_pipeline_last_stage()

        # Embeddings (only on first stage)
        if self.is_first_stage:
            self.embedding = VocabParallelEmbedding(
                num_embeddings=self.vocab_size,
                embedding_dim=self.hidden_size,
            )
            self.embedding_dropout = nn.Dropout(config.model.dropout)

        # Transformer layers (only this stage's layers)
        self.layers = nn.ModuleList()
        for layer_idx in range(self.layer_start, self.layer_end):
            # Determine if this layer uses MoE
            use_moe = (
                config.model.use_moe and
                layer_idx % config.model.moe_layer_frequency == 0
            )

            self.layers.append(
                TransformerBlock(
                    config=config,
                    layer_idx=layer_idx,
                    use_moe=use_moe,
                )
            )

        # Output head (only on last stage)
        if self.is_last_stage:
            self.ln_f = SequenceParallelLayerNorm(
                self.hidden_size,
                eps=config.model.layer_norm_epsilon,
                sequence_parallel=config.parallel.sequence_parallel,
            )
            self.lm_head = ParallelLMHead(
                hidden_size=self.hidden_size,
                vocab_size=self.vocab_size,
            )

            # Optionally tie embedding weights
            if self.is_first_stage:  # Both first and last (no PP or PP=1)
                self.lm_head.tie_weights(self.embedding)

        # For activation checkpointing
        self.use_checkpointing = config.training.activation_checkpointing

    def _create_causal_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Create causal attention mask."""
        # Create causal mask: 0 for allowed, -inf for masked
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, seq]

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass through the model.

        For pipeline parallelism:
            - First stage: input_ids required, returns hidden_states
            - Middle stages: hidden_states required, returns hidden_states
            - Last stage: hidden_states required, returns logits and loss

        Args:
            input_ids: Token indices [batch, seq] (first stage only)
            hidden_states: Hidden states from previous stage [batch, seq, hidden]
            labels: Target token indices for loss [batch, seq] (last stage only)
            attention_mask: Optional attention mask

        Returns:
            Tuple of:
                - output: logits [batch, seq, vocab] (last stage) or hidden_states (other stages)
                - loss: Language modeling loss (last stage with labels) or None
                - aux_loss: Accumulated MoE auxiliary loss or None
        """
        # Get hidden states
        if self.is_first_stage:
            if input_ids is None:
                raise ValueError("First stage requires input_ids")

            batch_size, seq_len = input_ids.shape
            device = input_ids.device

            # Embed tokens
            hidden_states = self.embedding(input_ids)
            hidden_states = self.embedding_dropout(hidden_states)

            # Handle sequence parallelism
            if self.config.parallel.sequence_parallel:
                # Scatter sequence dimension across TP ranks
                hidden_states = reduce_scatter_to_sequence_parallel_region(hidden_states)

        else:
            if hidden_states is None:
                raise ValueError("Non-first stages require hidden_states")

            batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
            device = hidden_states.device

            # Adjust seq_len for SP
            if self.config.parallel.sequence_parallel:
                seq_len = seq_len * ParallelState.get_tensor_parallel_size()

        # Create causal mask
        if attention_mask is None:
            attention_mask = self._create_causal_mask(seq_len, device)

        # Process through layers
        total_aux_loss = torch.tensor(0.0, device=device)

        for layer in self.layers:
            if self.use_checkpointing and self.training:
                # Gradient checkpointing
                hidden_states, aux_loss = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    None,  # positions
                    use_reentrant=False,
                )
            else:
                hidden_states, aux_loss = layer(hidden_states, attention_mask)

            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss

        # Output processing (last stage only)
        loss = None
        if self.is_last_stage:
            # Handle sequence parallelism
            if self.config.parallel.sequence_parallel:
                hidden_states = all_gather_from_sequence_parallel_region(hidden_states)

            # Final layer norm
            hidden_states = self.ln_f(hidden_states)

            # Get logits
            logits = self.lm_head(hidden_states, gather_output=True)

            # Compute loss
            if labels is not None:
                # Shift logits and labels for next-token prediction
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()

                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

            output = logits
        else:
            output = hidden_states

        return output, loss, total_aux_loss if total_aux_loss > 0 else None

    def get_num_parameters(self, only_trainable: bool = True) -> int:
        """Count number of parameters."""
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def get_memory_footprint(self) -> dict:
        """Estimate memory footprint."""
        param_memory = sum(
            p.numel() * p.element_size() for p in self.parameters()
        )
        buffer_memory = sum(
            b.numel() * b.element_size() for b in self.buffers()
        )

        return {
            "parameters_mb": param_memory / (1024 ** 2),
            "buffers_mb": buffer_memory / (1024 ** 2),
            "total_mb": (param_memory + buffer_memory) / (1024 ** 2),
        }


def create_model(config: HybridParallelConfig) -> HybridParallelTransformer:
    """
    Factory function to create a hybrid parallel transformer.

    Args:
        config: Configuration for the model.

    Returns:
        Configured HybridParallelTransformer model.
    """
    model = HybridParallelTransformer(config)

    # Move to GPU
    device = torch.device(f"cuda:{ParallelState.get_local_rank()}")
    model = model.to(device)

    # Log model info
    if ParallelState.get_global_rank() == 0:
        print(f"Created model with config:")
        print(f"  Layers: {config.model.num_layers} total, "
              f"{model.num_local_layers} on this stage")
        print(f"  Parameters: {model.get_num_parameters() / 1e6:.2f}M on this stage")
        print(f"  Memory: {model.get_memory_footprint()['total_mb']:.2f} MB")

    return model

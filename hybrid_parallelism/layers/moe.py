"""
Mixture of Experts (MoE) layer with expert parallelism.

This module implements MoE with:
- Top-K gating mechanism (tokens routed to K experts)
- Expert parallelism (experts distributed across GPUs)
- All-to-all communication for token routing
- Load balancing auxiliary loss

Expert Parallelism:
    - Total experts split across EP ranks: each rank has (num_experts / ep_size) experts
    - Forward pass:
        1. Gate: compute routing probabilities for all experts
        2. Dispatch: all-to-all to send tokens to expert GPUs
        3. Compute: each GPU processes tokens for its local experts
        4. Combine: all-to-all to return results to original GPUs

Load Balancing:
    - Without balancing, some experts may receive most tokens (collapse)
    - Auxiliary loss encourages uniform distribution:
      L_aux = alpha * num_experts * sum(f_i * P_i)
      where f_i = fraction of tokens routed to expert i
            P_i = mean routing probability to expert i

Capacity Factor:
    - To handle load imbalance, allocate buffer larger than expected:
      capacity = (tokens_per_batch / num_experts) * capacity_factor
    - Tokens exceeding capacity are dropped (with capacity_factor > 1, rare)

Reference: GShard paper (https://arxiv.org/abs/2006.16668)
           Switch Transformer (https://arxiv.org/abs/2101.03961)
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from ..parallel_state import ParallelState


class TopKGate(nn.Module):
    """
    Top-K gating mechanism for MoE.

    Computes routing probabilities and selects top-K experts for each token.

    Args:
        hidden_size: Input hidden dimension.
        num_experts: Total number of experts.
        top_k: Number of experts each token is routed to.
        noise_std: Standard deviation of noise added during training (for exploration).
        capacity_factor: Factor to scale expert capacity (> 1 for headroom).
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int = 2,
        noise_std: float = 0.1,
        capacity_factor: float = 1.25,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.capacity_factor = capacity_factor

        # Gate projection: hidden -> num_experts
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute gating decisions for each token.

        Args:
            hidden_states: Input tensor [batch, seq, hidden]

        Returns:
            Tuple of:
                - router_probs: Softmax probabilities [batch, seq, num_experts]
                - top_k_indices: Expert indices for each token [batch, seq, top_k]
                - top_k_weights: Routing weights [batch, seq, top_k]
                - aux_loss: Load balancing auxiliary loss (scalar)
        """
        batch_size, seq_len, _ = hidden_states.shape
        num_tokens = batch_size * seq_len

        # Compute logits: [batch, seq, num_experts]
        logits = self.gate(hidden_states)

        # Add noise during training for exploration
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        # Softmax over experts
        router_probs = F.softmax(logits, dim=-1)

        # Select top-K experts
        top_k_weights, top_k_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )  # [batch, seq, top_k]

        # Normalize top-K weights to sum to 1
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # Compute auxiliary loss for load balancing
        aux_loss = self._compute_aux_loss(router_probs, top_k_indices)

        return router_probs, top_k_indices, top_k_weights, aux_loss

    def _compute_aux_loss(
        self,
        router_probs: torch.Tensor,
        top_k_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute load balancing auxiliary loss.

        L_aux = alpha * N * sum(f_i * P_i)
        where:
            N = num_experts
            f_i = fraction of tokens routed to expert i
            P_i = mean routing probability to expert i

        This loss encourages uniform token distribution across experts.

        Args:
            router_probs: [batch, seq, num_experts]
            top_k_indices: [batch, seq, top_k]

        Returns:
            Scalar loss value.
        """
        batch_size, seq_len, _ = router_probs.shape
        num_tokens = batch_size * seq_len

        # f_i: fraction of tokens routed to each expert
        # Count how many tokens are routed to each expert
        one_hot = F.one_hot(
            top_k_indices, num_classes=self.num_experts
        ).float()  # [batch, seq, top_k, num_experts]
        one_hot = one_hot.sum(dim=2)  # [batch, seq, num_experts]
        tokens_per_expert = one_hot.sum(dim=[0, 1])  # [num_experts]
        f = tokens_per_expert / (num_tokens * self.top_k)  # Fraction

        # P_i: mean routing probability to each expert
        P = router_probs.mean(dim=[0, 1])  # [num_experts]

        # Aux loss: N * sum(f_i * P_i)
        aux_loss = self.num_experts * (f * P).sum()

        return aux_loss


class ExpertParallelMLP(nn.Module):
    """
    Single expert MLP for MoE layer.

    Standard feed-forward network used as one expert.

    Args:
        hidden_size: Input/output dimension.
        ffn_hidden_size: Intermediate dimension.
        activation: Activation function.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        activation: str = "silu",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

        if activation == "silu":
            self.activation = F.silu
        elif activation == "gelu":
            self.activation = F.gelu
        elif activation == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for expert MLP.

        Args:
            x: Input [num_tokens, hidden_size]

        Returns:
            Output [num_tokens, hidden_size]
        """
        # SwiGLU-style gated activation
        gate = self.activation(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        output = self.down_proj(hidden)
        return self.dropout(output)


class MoELayer(nn.Module):
    """
    Mixture of Experts layer with expert parallelism.

    Each token is routed to top-K experts. Experts are distributed across
    EP ranks, requiring all-to-all communication for token routing.

    Architecture:
        1. Gate computes routing weights for all experts
        2. Tokens are dispatched to their assigned expert GPUs (all-to-all)
        3. Each GPU computes its local experts
        4. Results are combined back (all-to-all)

    Args:
        hidden_size: Input/output hidden dimension.
        ffn_hidden_size: Expert intermediate dimension.
        num_experts: Total number of experts.
        top_k: Number of experts each token is routed to.
        capacity_factor: Factor to scale expert capacity buffer.
        activation: Activation function for experts.
        dropout: Dropout probability in experts.
    """

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        activation: str = "silu",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

        # Get expert parallel info
        self.ep_size = ParallelState.get_expert_parallel_size()
        self.ep_rank = ParallelState.get_expert_parallel_rank()

        # Each EP rank holds a subset of experts
        assert num_experts % self.ep_size == 0, \
            f"num_experts ({num_experts}) must be divisible by ep_size ({self.ep_size})"
        self.num_local_experts = num_experts // self.ep_size

        # Create local experts
        self.experts = nn.ModuleList([
            ExpertParallelMLP(
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden_size,
                activation=activation,
                dropout=dropout,
            )
            for _ in range(self.num_local_experts)
        ])

        # Gating mechanism
        self.gate = TopKGate(
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            capacity_factor=capacity_factor,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for MoE layer.

        Args:
            hidden_states: Input tensor [batch, seq, hidden]

        Returns:
            Tuple of:
                - output: MoE output [batch, seq, hidden]
                - aux_loss: Load balancing auxiliary loss
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        num_tokens = batch_size * seq_len

        # Flatten for easier processing
        hidden_flat = hidden_states.view(num_tokens, hidden_size)

        # Compute gating
        router_probs, top_k_indices, top_k_weights, aux_loss = self.gate(hidden_states)
        # top_k_indices: [batch, seq, top_k]
        # top_k_weights: [batch, seq, top_k]

        top_k_indices_flat = top_k_indices.view(num_tokens, self.top_k)
        top_k_weights_flat = top_k_weights.view(num_tokens, self.top_k)

        # Compute capacity per expert
        # capacity = ceil((num_tokens * top_k / num_experts) * capacity_factor)
        capacity = int(
            (num_tokens * self.top_k / self.num_experts) * self.capacity_factor
        )
        capacity = max(capacity, 1)

        if self.ep_size == 1:
            # No expert parallelism - compute all experts locally
            output = self._compute_local_moe(
                hidden_flat,
                top_k_indices_flat,
                top_k_weights_flat,
                capacity,
            )
        else:
            # Expert parallelism - need all-to-all communication
            output = self._compute_parallel_moe(
                hidden_flat,
                top_k_indices_flat,
                top_k_weights_flat,
                capacity,
            )

        # Reshape output
        output = output.view(batch_size, seq_len, hidden_size)

        return output, aux_loss

    def _compute_local_moe(
        self,
        hidden_states: torch.Tensor,
        top_k_indices: torch.Tensor,
        top_k_weights: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        """
        Compute MoE without expert parallelism (all experts local).

        Args:
            hidden_states: [num_tokens, hidden]
            top_k_indices: [num_tokens, top_k]
            top_k_weights: [num_tokens, top_k]
            capacity: Maximum tokens per expert

        Returns:
            Output tensor [num_tokens, hidden]
        """
        num_tokens = hidden_states.shape[0]
        output = torch.zeros_like(hidden_states)

        # Process each expert
        for expert_idx in range(self.num_experts):
            # Find tokens routed to this expert
            # Check if expert_idx appears in any top_k position
            expert_mask = (top_k_indices == expert_idx).any(dim=-1)  # [num_tokens]
            token_indices = expert_mask.nonzero(as_tuple=True)[0]

            if len(token_indices) == 0:
                continue

            # Limit to capacity
            if len(token_indices) > capacity:
                token_indices = token_indices[:capacity]

            # Get tokens for this expert
            expert_input = hidden_states[token_indices]  # [selected, hidden]

            # Compute expert output
            expert_output = self.experts[expert_idx](expert_input)

            # Get routing weights for these tokens
            # Find which top_k slot contains this expert
            expert_match = (top_k_indices[token_indices] == expert_idx)  # [selected, top_k]
            # Get weight from the matching slot
            weights = (top_k_weights[token_indices] * expert_match.float()).sum(dim=-1, keepdim=True)

            # Add weighted output
            output[token_indices] += weights * expert_output

        return output

    def _compute_parallel_moe(
        self,
        hidden_states: torch.Tensor,
        top_k_indices: torch.Tensor,
        top_k_weights: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        """
        Compute MoE with expert parallelism using all-to-all.

        Steps:
        1. Dispatch: all-to-all to send tokens to expert GPUs
        2. Compute: each GPU processes tokens for its local experts
        3. Combine: all-to-all to return results

        Args:
            hidden_states: [num_tokens, hidden]
            top_k_indices: [num_tokens, top_k]
            top_k_weights: [num_tokens, top_k]
            capacity: Maximum tokens per expert per rank

        Returns:
            Output tensor [num_tokens, hidden]
        """
        num_tokens, hidden_size = hidden_states.shape
        ep_group = ParallelState.get_expert_parallel_group()

        # Compute which EP rank each expert belongs to
        # Expert i is on rank (i // num_local_experts)
        expert_to_rank = top_k_indices // self.num_local_experts  # [num_tokens, top_k]

        # ===== Step 1: Dispatch (all-to-all) =====
        # Count tokens to send to each rank
        tokens_to_send = [[] for _ in range(self.ep_size)]
        indices_to_send = [[] for _ in range(self.ep_size)]  # Original token indices
        weights_to_send = [[] for _ in range(self.ep_size)]
        local_expert_ids = [[] for _ in range(self.ep_size)]  # Expert index within rank

        for token_idx in range(num_tokens):
            for k in range(self.top_k):
                expert_idx = top_k_indices[token_idx, k].item()
                rank = expert_idx // self.num_local_experts
                local_expert = expert_idx % self.num_local_experts

                tokens_to_send[rank].append(hidden_states[token_idx])
                indices_to_send[rank].append(token_idx)
                weights_to_send[rank].append(top_k_weights[token_idx, k])
                local_expert_ids[rank].append(local_expert)

        # Pad to same size for all-to-all
        max_tokens = max(len(t) for t in tokens_to_send)
        if max_tokens == 0:
            max_tokens = 1  # Avoid empty tensor

        send_tensors = []
        send_counts = []
        for rank in range(self.ep_size):
            count = len(tokens_to_send[rank])
            send_counts.append(count)

            if count > 0:
                tensor = torch.stack(tokens_to_send[rank])
            else:
                tensor = torch.zeros(1, hidden_size, device=hidden_states.device)

            # Pad to max_tokens
            if tensor.shape[0] < max_tokens:
                padding = torch.zeros(
                    max_tokens - tensor.shape[0],
                    hidden_size,
                    device=hidden_states.device,
                )
                tensor = torch.cat([tensor, padding], dim=0)

            send_tensors.append(tensor)

        # Stack for all-to-all: [ep_size, max_tokens, hidden]
        send_buffer = torch.stack(send_tensors)

        # All-to-all
        recv_buffer = torch.empty_like(send_buffer)
        dist.all_to_all_single(recv_buffer, send_buffer, group=ep_group)

        # ===== Step 2: Compute local experts =====
        # Also need to exchange metadata (expert IDs, weights)
        # For simplicity, we'll exchange these separately

        # Exchange counts
        send_counts_tensor = torch.tensor(send_counts, device=hidden_states.device)
        recv_counts_tensor = torch.empty_like(send_counts_tensor)
        dist.all_to_all_single(
            recv_counts_tensor.unsqueeze(-1),
            send_counts_tensor.unsqueeze(-1),
            group=ep_group,
        )
        recv_counts = recv_counts_tensor.squeeze(-1).tolist()

        # Exchange expert IDs
        send_expert_ids = []
        for rank in range(self.ep_size):
            if len(local_expert_ids[rank]) > 0:
                tensor = torch.tensor(local_expert_ids[rank], device=hidden_states.device)
            else:
                tensor = torch.zeros(1, dtype=torch.long, device=hidden_states.device)
            if tensor.shape[0] < max_tokens:
                padding = torch.zeros(
                    max_tokens - tensor.shape[0],
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                tensor = torch.cat([tensor, padding])
            send_expert_ids.append(tensor)

        send_expert_buffer = torch.stack(send_expert_ids)
        recv_expert_buffer = torch.empty_like(send_expert_buffer)
        dist.all_to_all_single(recv_expert_buffer, send_expert_buffer, group=ep_group)

        # Exchange weights
        send_weights = []
        for rank in range(self.ep_size):
            if len(weights_to_send[rank]) > 0:
                tensor = torch.stack(weights_to_send[rank])
            else:
                tensor = torch.zeros(1, device=hidden_states.device)
            if tensor.shape[0] < max_tokens:
                padding = torch.zeros(
                    max_tokens - tensor.shape[0],
                    device=hidden_states.device,
                )
                tensor = torch.cat([tensor, padding])
            send_weights.append(tensor)

        send_weight_buffer = torch.stack(send_weights)
        recv_weight_buffer = torch.empty_like(send_weight_buffer)
        dist.all_to_all_single(recv_weight_buffer, send_weight_buffer, group=ep_group)

        # Process received tokens with local experts
        output_buffer = torch.zeros_like(recv_buffer)

        for src_rank in range(self.ep_size):
            count = int(recv_counts[src_rank])
            if count == 0:
                continue

            tokens = recv_buffer[src_rank, :count]  # [count, hidden]
            expert_ids = recv_expert_buffer[src_rank, :count]  # [count]
            weights = recv_weight_buffer[src_rank, :count]  # [count]

            # Process each local expert
            for local_exp in range(self.num_local_experts):
                mask = (expert_ids == local_exp)
                if not mask.any():
                    continue

                expert_input = tokens[mask]
                expert_output = self.experts[local_exp](expert_input)

                # Store weighted output
                output_buffer[src_rank, :count][mask] = (
                    weights[mask].unsqueeze(-1) * expert_output
                )

        # ===== Step 3: Combine (all-to-all back) =====
        result_buffer = torch.empty_like(output_buffer)
        dist.all_to_all_single(result_buffer, output_buffer, group=ep_group)

        # Reconstruct output
        output = torch.zeros_like(hidden_states)

        for rank in range(self.ep_size):
            count = send_counts[rank]
            if count == 0:
                continue

            results = result_buffer[rank, :count]
            for i, token_idx in enumerate(indices_to_send[rank]):
                if i < count:
                    output[token_idx] += results[i]

        return output


class MoETransformerLayer(nn.Module):
    """
    Transformer layer that optionally uses MoE for the FFN.

    This is a convenience wrapper that creates a transformer layer
    with either a standard FFN or MoE FFN.

    Args:
        hidden_size: Hidden dimension.
        num_attention_heads: Number of attention heads.
        ffn_hidden_size: FFN intermediate dimension.
        use_moe: Whether to use MoE for FFN.
        num_experts: Number of experts (if use_moe=True).
        top_k: Top-K experts per token (if use_moe=True).
        dropout: Dropout probability.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        ffn_hidden_size: int,
        use_moe: bool = False,
        num_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        from .tensor_parallel import ParallelAttention, ParallelMLP

        self.use_moe = use_moe

        # Layer norms
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)

        # Attention (always tensor parallel)
        self.attention = ParallelAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_dropout=dropout,
        )

        # FFN: either MoE or standard
        if use_moe:
            self.ffn = MoELayer(
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden_size,
                num_experts=num_experts,
                top_k=top_k,
                dropout=dropout,
            )
        else:
            self.ffn = ParallelMLP(
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden_size,
                dropout=dropout,
            )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            hidden_states: [batch, seq, hidden]
            attention_mask: Attention mask

        Returns:
            Tuple of:
                - output: [batch, seq, hidden]
                - aux_loss: MoE auxiliary loss (None if not using MoE)
        """
        # Attention block
        residual = hidden_states
        hidden_states = self.ln1(hidden_states)
        hidden_states = self.attention(hidden_states, attention_mask)
        hidden_states = residual + self.dropout(hidden_states)

        # FFN block
        residual = hidden_states
        hidden_states = self.ln2(hidden_states)

        if self.use_moe:
            hidden_states, aux_loss = self.ffn(hidden_states)
        else:
            hidden_states = self.ffn(hidden_states)
            aux_loss = None

        hidden_states = residual + self.dropout(hidden_states)

        return hidden_states, aux_loss

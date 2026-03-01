"""
Pipeline schedules for parallel execution.

This module implements pipeline scheduling strategies:
- GPipe: All forwards then all backwards (simpler, more memory)
- 1F1B: Interleaved forward/backward (lower memory, more efficient)

Pipeline Terminology:
    - Micro-batch: Small batch processed atomically through pipeline
    - Stage: One chunk of the model (on one GPU)
    - Forward pass (F): Compute activations for a micro-batch
    - Backward pass (B): Compute gradients for a micro-batch
    - Warm-up: Initial phase filling the pipeline
    - Steady-state: Phase where all stages are active
    - Cool-down: Final phase draining the pipeline

GPipe Schedule:
    Stage 0: F0 F1 F2 F3 | B3 B2 B1 B0
    Stage 1: -- F0 F1 F2 F3 | B3 B2 B1 B0
    Stage 2: -- -- F0 F1 F2 F3 | B3 B2 B1 B0
    Stage 3: -- -- -- F0 F1 F2 F3 | B3 B2 B1 B0

    - Simple to implement
    - High memory: stores activations for all micro-batches
    - Pipeline bubble = (pp_size - 1) / num_micro_batches

1F1B Schedule (One Forward One Backward):
    Stage 0: F0 F1 F2 F3 B0 B1 B2 B3
    Stage 1: -- F0 F1 F2 B0 F3 B1 B2 B3
    Stage 2: -- -- F0 F1 B0 F2 B1 F3 B2 B3
    Stage 3: -- -- -- F0 B0 F1 B1 F2 B2 F3 B3

    - Lower memory: only keeps pp_size activations in memory
    - Same bubble as GPipe but better memory efficiency

Reference: GPipe (https://arxiv.org/abs/1811.06965)
           PipeDream (https://arxiv.org/abs/1806.03377)
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Callable, Any
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist

from ..parallel_state import ParallelState
from .stage import PipelineStage


@dataclass
class MicroBatchState:
    """State for a micro-batch being processed in the pipeline."""
    micro_batch_id: int
    input_tensor: Optional[torch.Tensor] = None
    output_tensor: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None


class PipelineSchedule(ABC):
    """
    Abstract base class for pipeline schedules.

    Subclasses implement specific scheduling strategies (GPipe, 1F1B, etc.).
    """

    def __init__(
        self,
        num_micro_batches: int,
        stage: PipelineStage,
        loss_fn: Optional[Callable] = None,
    ):
        """
        Initialize pipeline schedule.

        Args:
            num_micro_batches: Number of micro-batches per batch.
            stage: The pipeline stage module.
            loss_fn: Loss function (only used on last stage).
        """
        self.num_micro_batches = num_micro_batches
        self.stage = stage
        self.loss_fn = loss_fn

        self.pp_rank = ParallelState.get_pipeline_parallel_rank()
        self.pp_size = ParallelState.get_pipeline_parallel_size()
        self.pp_group = ParallelState.get_pipeline_parallel_group()

    @abstractmethod
    def run(
        self,
        micro_batches: Optional[List[torch.Tensor]] = None,
        labels: Optional[List[torch.Tensor]] = None,
        tensor_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Execute the pipeline schedule.

        Args:
            micro_batches: List of micro-batch inputs (only for first stage).
            labels: List of labels for loss computation (only for last stage).
            tensor_shape: Shape of tensors for P2P communication.

        Returns:
            Tuple of:
                - outputs: List of output tensors (one per micro-batch)
                - total_loss: Accumulated loss across micro-batches
        """
        pass


class GPipeSchedule(PipelineSchedule):
    """
    GPipe schedule: all forwards, then all backwards.

    Simple but memory-intensive schedule. All forward passes complete
    before any backward passes begin.

    Memory: O(num_micro_batches) activations stored per stage
    Bubble: (pp_size - 1) / num_micro_batches
    """

    def run(
        self,
        micro_batches: Optional[List[torch.Tensor]] = None,
        labels: Optional[List[torch.Tensor]] = None,
        tensor_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Execute GPipe schedule.

        Phase 1 (Forward): All stages process all micro-batches forward
        Phase 2 (Backward): All stages process all micro-batches backward

        Args:
            micro_batches: Inputs for first stage [num_micro_batches x tensor]
            labels: Labels for last stage [num_micro_batches x tensor]
            tensor_shape: Shape for receiving tensors

        Returns:
            (outputs, total_loss)
        """
        is_first_stage = self.stage.is_first_stage
        is_last_stage = self.stage.is_last_stage

        # Storage for activations (needed for backward)
        input_tensors: List[torch.Tensor] = []
        output_tensors: List[torch.Tensor] = []

        total_loss = torch.tensor(0.0, device=torch.cuda.current_device())

        # ===== Phase 1: All Forwards =====
        for micro_batch_id in range(self.num_micro_batches):
            if is_first_stage:
                # First stage: use provided input
                input_tensor = micro_batches[micro_batch_id]
            else:
                # Other stages: receive from previous stage
                input_tensor = self.stage.recv_forward(
                    tensor_shape,
                    dtype=torch.float32,
                )

            # Store input for backward
            input_tensors.append(input_tensor)

            # Forward through stage
            output_tensor = self.stage.module(input_tensor)

            # Store output for backward
            output_tensors.append(output_tensor)

            # Send to next stage (if not last)
            if not is_last_stage:
                self.stage.send_forward(output_tensor)

            # Compute loss on last stage
            if is_last_stage and self.loss_fn is not None and labels is not None:
                loss = self.loss_fn(output_tensor, labels[micro_batch_id])
                total_loss = total_loss + loss

        # ===== Synchronize before backward =====
        dist.barrier(group=self.pp_group)

        # ===== Phase 2: All Backwards =====
        for micro_batch_id in reversed(range(self.num_micro_batches)):
            input_tensor = input_tensors[micro_batch_id]
            output_tensor = output_tensors[micro_batch_id]

            if is_last_stage:
                # Last stage: backward from loss
                if self.loss_fn is not None and labels is not None:
                    loss = self.loss_fn(output_tensor, labels[micro_batch_id])
                    loss.backward()
                    output_grad = input_tensor.grad
                else:
                    # If no loss function, receive gradient from "outside"
                    # This shouldn't happen in normal training
                    output_grad = None
            else:
                # Other stages: receive gradient from next stage
                output_grad = self.stage.recv_backward(
                    output_tensor.shape,
                    dtype=torch.float32,
                )

                # Backward through this stage
                output_tensor.backward(output_grad)

            # Send gradient to previous stage (if not first)
            if not is_first_stage:
                if input_tensor.grad is not None:
                    self.stage.send_backward(input_tensor.grad)
                else:
                    # Send zeros if no gradient
                    self.stage.send_backward(torch.zeros_like(input_tensor))

        return output_tensors, total_loss


class OneFOneBSchedule(PipelineSchedule):
    """
    1F1B (One Forward One Backward) schedule.

    Memory-efficient schedule that interleaves forward and backward passes.
    After warm-up, each stage alternates between forward and backward.

    Memory: O(pp_size) activations stored per stage
    Bubble: Same as GPipe but constant memory usage

    Schedule pattern for 4 stages, 8 micro-batches:
        Stage 0: F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7
        Stage 1:    F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 F6 B4 F7 B5 B6 B7
        Stage 2:       F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 B7
        Stage 3:          F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7
    """

    def run(
        self,
        micro_batches: Optional[List[torch.Tensor]] = None,
        labels: Optional[List[torch.Tensor]] = None,
        tensor_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Execute 1F1B schedule.

        Three phases:
        1. Warm-up: Fill pipeline with forward passes
        2. Steady-state: Alternate forward and backward
        3. Cool-down: Drain pipeline with backward passes

        Args:
            micro_batches: Inputs for first stage
            labels: Labels for last stage
            tensor_shape: Shape for receiving tensors

        Returns:
            (outputs, total_loss)
        """
        is_first_stage = self.stage.is_first_stage
        is_last_stage = self.stage.is_last_stage

        # Number of warm-up micro-batches (depends on pipeline position)
        # First stage does most warm-up, last stage does least
        num_warmup = self.pp_size - self.pp_rank - 1
        num_warmup = min(num_warmup, self.num_micro_batches)

        # Storage for activations
        input_tensors: List[torch.Tensor] = []
        output_tensors: List[torch.Tensor] = []
        losses: List[torch.Tensor] = []

        total_loss = torch.tensor(0.0, device=torch.cuda.current_device())

        # Track which micro-batch we're working on
        forward_micro_batch_id = 0
        backward_micro_batch_id = 0

        # ===== Phase 1: Warm-up (forward only) =====
        for _ in range(num_warmup):
            input_tensor, output_tensor, loss = self._forward_step(
                forward_micro_batch_id,
                micro_batches,
                labels,
                tensor_shape,
            )

            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            if loss is not None:
                losses.append(loss)
                total_loss = total_loss + loss

            forward_micro_batch_id += 1

        # ===== Phase 2: Steady-state (1F1B) =====
        num_steady = self.num_micro_batches - num_warmup

        for _ in range(num_steady):
            # Forward step
            if forward_micro_batch_id < self.num_micro_batches:
                input_tensor, output_tensor, loss = self._forward_step(
                    forward_micro_batch_id,
                    micro_batches,
                    labels,
                    tensor_shape,
                )

                input_tensors.append(input_tensor)
                output_tensors.append(output_tensor)
                if loss is not None:
                    losses.append(loss)
                    total_loss = total_loss + loss

                forward_micro_batch_id += 1

            # Backward step
            self._backward_step(
                backward_micro_batch_id,
                input_tensors,
                output_tensors,
                labels,
            )
            backward_micro_batch_id += 1

        # ===== Phase 3: Cool-down (backward only) =====
        while backward_micro_batch_id < self.num_micro_batches:
            self._backward_step(
                backward_micro_batch_id,
                input_tensors,
                output_tensors,
                labels,
            )
            backward_micro_batch_id += 1

        return output_tensors, total_loss

    def _forward_step(
        self,
        micro_batch_id: int,
        micro_batches: Optional[List[torch.Tensor]],
        labels: Optional[List[torch.Tensor]],
        tensor_shape: Optional[Tuple[int, ...]],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Execute one forward micro-batch.

        Returns:
            (input_tensor, output_tensor, loss)
        """
        is_first_stage = self.stage.is_first_stage
        is_last_stage = self.stage.is_last_stage

        # Get input
        if is_first_stage:
            input_tensor = micro_batches[micro_batch_id]
        else:
            input_tensor = self.stage.recv_forward(
                tensor_shape,
                dtype=torch.float32,
            )

        # Forward
        output_tensor = self.stage.module(input_tensor)

        # Send to next stage
        if not is_last_stage:
            self.stage.send_forward(output_tensor)

        # Compute loss on last stage
        loss = None
        if is_last_stage and self.loss_fn is not None and labels is not None:
            loss = self.loss_fn(output_tensor, labels[micro_batch_id])

        return input_tensor, output_tensor, loss

    def _backward_step(
        self,
        micro_batch_id: int,
        input_tensors: List[torch.Tensor],
        output_tensors: List[torch.Tensor],
        labels: Optional[List[torch.Tensor]],
    ):
        """Execute one backward micro-batch."""
        is_first_stage = self.stage.is_first_stage
        is_last_stage = self.stage.is_last_stage

        input_tensor = input_tensors[micro_batch_id]
        output_tensor = output_tensors[micro_batch_id]

        if is_last_stage:
            # Backward from loss
            if self.loss_fn is not None and labels is not None:
                loss = self.loss_fn(output_tensor, labels[micro_batch_id])
                loss.backward(retain_graph=True)
        else:
            # Receive gradient from next stage
            output_grad = self.stage.recv_backward(
                output_tensor.shape,
                dtype=torch.float32,
            )

            # Backward
            output_tensor.backward(output_grad, retain_graph=True)

        # Send gradient to previous stage
        if not is_first_stage:
            if input_tensor.grad is not None:
                self.stage.send_backward(input_tensor.grad)
            else:
                self.stage.send_backward(torch.zeros_like(input_tensor))


class InterleavedSchedule(PipelineSchedule):
    """
    Interleaved 1F1B schedule with virtual pipeline stages.

    Each device holds multiple virtual stages, reducing pipeline bubble.
    This is the most efficient schedule but most complex to implement.

    Example: 4 physical devices, 2 virtual stages each = 8 total stages
        Device 0: stages 0, 4
        Device 1: stages 1, 5
        Device 2: stages 2, 6
        Device 3: stages 3, 7

    Reference: Efficient Large-Scale Language Model Training on GPU Clusters
               (https://arxiv.org/abs/2104.04473)
    """

    def __init__(
        self,
        num_micro_batches: int,
        stages: List[PipelineStage],  # Multiple stages per device
        loss_fn: Optional[Callable] = None,
    ):
        """
        Initialize interleaved schedule.

        Args:
            num_micro_batches: Number of micro-batches.
            stages: List of virtual pipeline stages on this device.
            loss_fn: Loss function.
        """
        self.num_micro_batches = num_micro_batches
        self.stages = stages
        self.loss_fn = loss_fn
        self.num_virtual_stages = len(stages)

        self.pp_rank = ParallelState.get_pipeline_parallel_rank()
        self.pp_size = ParallelState.get_pipeline_parallel_size()

    def run(
        self,
        micro_batches: Optional[List[torch.Tensor]] = None,
        labels: Optional[List[torch.Tensor]] = None,
        tensor_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Execute interleaved schedule.

        This is a simplified implementation. Full interleaved scheduling
        is complex and requires careful coordination of virtual stages.
        """
        # For simplicity, fall back to 1F1B on first virtual stage
        # Full implementation would interleave across virtual stages
        outputs = []
        total_loss = torch.tensor(0.0, device=torch.cuda.current_device())

        for stage in self.stages:
            schedule = OneFOneBSchedule(
                num_micro_batches=self.num_micro_batches,
                stage=stage,
                loss_fn=self.loss_fn if stage.is_last_stage else None,
            )

            stage_outputs, stage_loss = schedule.run(
                micro_batches=micro_batches,
                labels=labels,
                tensor_shape=tensor_shape,
            )

            outputs.extend(stage_outputs)
            total_loss = total_loss + stage_loss

        return outputs, total_loss


def get_pipeline_schedule(
    schedule_type: str,
    num_micro_batches: int,
    stage: PipelineStage,
    loss_fn: Optional[Callable] = None,
) -> PipelineSchedule:
    """
    Factory function to create pipeline schedule.

    Args:
        schedule_type: 'gpipe' or '1f1b'
        num_micro_batches: Number of micro-batches
        stage: Pipeline stage module
        loss_fn: Loss function for last stage

    Returns:
        Configured pipeline schedule.
    """
    if schedule_type == "gpipe":
        return GPipeSchedule(num_micro_batches, stage, loss_fn)
    elif schedule_type == "1f1b":
        return OneFOneBSchedule(num_micro_batches, stage, loss_fn)
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")

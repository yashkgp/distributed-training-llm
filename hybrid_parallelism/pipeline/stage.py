"""
Pipeline stage wrapper for model partitioning.

This module provides utilities for:
- Partitioning a model into pipeline stages
- Managing stage-specific layers
- P2P communication between stages

Pipeline Parallelism Overview:
    - Model is split vertically into stages (e.g., layers 0-11, 12-23)
    - Each stage runs on a different GPU
    - Activations flow from stage to stage via point-to-point communication
    - Gradients flow backward during the backward pass

P2P Communication:
    - Forward: stage i sends activations to stage i+1
    - Backward: stage i+1 sends gradients to stage i
    - Uses torch.distributed.send/recv for direct communication

Reference: GPipe paper (https://arxiv.org/abs/1811.06965)
           PipeDream paper (https://arxiv.org/abs/1806.03377)
"""

from typing import Optional, List, Callable, Any, Tuple
import torch
import torch.nn as nn
import torch.distributed as dist

from ..parallel_state import ParallelState


class PipelineStage(nn.Module):
    """
    Wrapper for a pipeline stage.

    A pipeline stage contains a subset of the model's layers and handles
    P2P communication with adjacent stages.

    Usage:
        # Create stage for layers 0-11 on pipeline rank 0
        stage = PipelineStage(
            module=nn.Sequential(layers[0:12]),
            stage_id=0,
            num_stages=2,
        )

        # Forward pass (receives input from prev stage if not first)
        output = stage.forward(input_tensor)

    Args:
        module: The nn.Module containing this stage's layers.
        stage_id: Index of this stage (0 to num_stages-1).
        num_stages: Total number of pipeline stages.
        input_shape: Expected input shape (for receiving from prev stage).
    """

    def __init__(
        self,
        module: nn.Module,
        stage_id: int,
        num_stages: int,
        input_shape: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()

        self.module = module
        self.stage_id = stage_id
        self.num_stages = num_stages
        self.input_shape = input_shape

        # Get pipeline parallel info
        self.pp_group = ParallelState.get_pipeline_parallel_group()
        self.prev_rank = ParallelState.get_pipeline_prev_rank()
        self.next_rank = ParallelState.get_pipeline_next_rank()

        # Check stage alignment
        pp_rank = ParallelState.get_pipeline_parallel_rank()
        assert pp_rank == stage_id, \
            f"Stage {stage_id} should be on PP rank {stage_id}, but running on {pp_rank}"

    @property
    def is_first_stage(self) -> bool:
        """Check if this is the first pipeline stage."""
        return self.stage_id == 0

    @property
    def is_last_stage(self) -> bool:
        """Check if this is the last pipeline stage."""
        return self.stage_id == self.num_stages - 1

    def recv_forward(
        self,
        tensor_shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Receive activation tensor from previous stage.

        Args:
            tensor_shape: Shape of tensor to receive.
            dtype: Data type of tensor.

        Returns:
            Received tensor.
        """
        if self.is_first_stage:
            raise RuntimeError("First stage cannot receive forward activations")

        tensor = torch.empty(
            tensor_shape,
            dtype=dtype,
            device=torch.cuda.current_device(),
            requires_grad=True,
        )

        dist.recv(tensor, src=self.prev_rank, group=self.pp_group)

        return tensor

    def send_forward(self, tensor: torch.Tensor):
        """
        Send activation tensor to next stage.

        Args:
            tensor: Activation tensor to send.
        """
        if self.is_last_stage:
            raise RuntimeError("Last stage cannot send forward activations")

        dist.send(tensor, dst=self.next_rank, group=self.pp_group)

    def recv_backward(
        self,
        tensor_shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Receive gradient tensor from next stage.

        Args:
            tensor_shape: Shape of tensor to receive.
            dtype: Data type of tensor.

        Returns:
            Received gradient tensor.
        """
        if self.is_last_stage:
            raise RuntimeError("Last stage cannot receive backward gradients")

        tensor = torch.empty(
            tensor_shape,
            dtype=dtype,
            device=torch.cuda.current_device(),
        )

        dist.recv(tensor, src=self.next_rank, group=self.pp_group)

        return tensor

    def send_backward(self, tensor: torch.Tensor):
        """
        Send gradient tensor to previous stage.

        Args:
            tensor: Gradient tensor to send.
        """
        if self.is_first_stage:
            raise RuntimeError("First stage cannot send backward gradients")

        dist.send(tensor, dst=self.prev_rank, group=self.pp_group)

    def forward(
        self,
        input_tensor: Optional[torch.Tensor] = None,
        recv_tensor_shape: Optional[Tuple[int, ...]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Forward pass for this pipeline stage.

        For the first stage, input_tensor must be provided.
        For other stages, receives from previous stage.

        Args:
            input_tensor: Input for first stage (ignored for other stages).
            recv_tensor_shape: Shape for receiving (if not first stage).
            dtype: Data type for communication.

        Returns:
            Output tensor from this stage.
        """
        # Get input
        if self.is_first_stage:
            if input_tensor is None:
                raise ValueError("First stage requires input_tensor")
            x = input_tensor
        else:
            if recv_tensor_shape is None:
                recv_tensor_shape = self.input_shape
            if recv_tensor_shape is None:
                raise ValueError("recv_tensor_shape required for non-first stage")
            x = self.recv_forward(recv_tensor_shape, dtype)

        # Compute stage
        output = self.module(x)

        # Send output to next stage (if not last)
        if not self.is_last_stage:
            self.send_forward(output)

        return output


class PipelineModel(nn.Module):
    """
    Model wrapper that partitions layers across pipeline stages.

    Automatically creates pipeline stages from a list of layers.

    Usage:
        layers = [TransformerBlock(i) for i in range(24)]
        model = PipelineModel(layers, num_stages=4)
        # Creates 4 stages with 6 layers each

    Args:
        layers: List of nn.Module layers to partition.
        num_stages: Number of pipeline stages.
    """

    def __init__(
        self,
        layers: List[nn.Module],
        num_stages: int,
    ):
        super().__init__()

        self.num_stages = num_stages
        self.num_layers = len(layers)

        # Validate
        assert self.num_layers % num_stages == 0, \
            f"num_layers ({self.num_layers}) must be divisible by num_stages ({num_stages})"

        layers_per_stage = self.num_layers // num_stages

        # Get this rank's stage
        self.stage_id = ParallelState.get_pipeline_parallel_rank()

        # Get layers for this stage
        start_layer = self.stage_id * layers_per_stage
        end_layer = start_layer + layers_per_stage

        # Create stage module
        self.stage_layers = nn.ModuleList(layers[start_layer:end_layer])

        # Create pipeline stage wrapper
        self.stage = PipelineStage(
            module=nn.Sequential(*self.stage_layers),
            stage_id=self.stage_id,
            num_stages=num_stages,
        )

    def forward(
        self,
        input_tensor: Optional[torch.Tensor] = None,
        recv_tensor_shape: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        """Forward through this stage."""
        return self.stage(input_tensor, recv_tensor_shape)

    def set_input_shape(self, shape: Tuple[int, ...]):
        """Set expected input shape for receiving."""
        self.stage.input_shape = shape


def partition_model_for_pipeline(
    model_layers: List[nn.Module],
    pp_size: int,
    balance: Optional[List[int]] = None,
) -> List[nn.Module]:
    """
    Partition model layers for pipeline parallelism.

    Args:
        model_layers: List of layers to partition.
        pp_size: Number of pipeline stages.
        balance: Optional list specifying layers per stage.
            If None, divides evenly.

    Returns:
        List of layers for the current pipeline rank.
    """
    pp_rank = ParallelState.get_pipeline_parallel_rank()
    num_layers = len(model_layers)

    if balance is None:
        # Even partition
        assert num_layers % pp_size == 0, \
            f"Cannot evenly partition {num_layers} layers into {pp_size} stages"
        layers_per_stage = num_layers // pp_size
        balance = [layers_per_stage] * pp_size

    # Validate balance
    assert len(balance) == pp_size
    assert sum(balance) == num_layers

    # Find start and end for this rank
    start = sum(balance[:pp_rank])
    end = start + balance[pp_rank]

    return model_layers[start:end]


class PipelineP2PComm:
    """
    Point-to-point communication utilities for pipeline parallelism.

    Provides batched send/recv operations for efficient communication.
    """

    @staticmethod
    def send_forward(
        tensors: List[torch.Tensor],
        dst_rank: int,
        group: Optional[dist.ProcessGroup] = None,
    ):
        """Send multiple tensors forward to next stage."""
        for tensor in tensors:
            dist.send(tensor, dst=dst_rank, group=group)

    @staticmethod
    def recv_forward(
        shapes: List[Tuple[int, ...]],
        src_rank: int,
        dtype: torch.dtype = torch.float32,
        group: Optional[dist.ProcessGroup] = None,
    ) -> List[torch.Tensor]:
        """Receive multiple tensors from previous stage."""
        tensors = []
        for shape in shapes:
            tensor = torch.empty(
                shape,
                dtype=dtype,
                device=torch.cuda.current_device(),
                requires_grad=True,
            )
            dist.recv(tensor, src=src_rank, group=group)
            tensors.append(tensor)
        return tensors

    @staticmethod
    def send_backward(
        tensors: List[torch.Tensor],
        dst_rank: int,
        group: Optional[dist.ProcessGroup] = None,
    ):
        """Send gradients backward to previous stage."""
        for tensor in tensors:
            if tensor.grad is not None:
                dist.send(tensor.grad, dst=dst_rank, group=group)
            else:
                # Send zeros if no gradient
                dist.send(torch.zeros_like(tensor), dst=dst_rank, group=group)

    @staticmethod
    def recv_backward(
        shapes: List[Tuple[int, ...]],
        src_rank: int,
        dtype: torch.dtype = torch.float32,
        group: Optional[dist.ProcessGroup] = None,
    ) -> List[torch.Tensor]:
        """Receive gradients from next stage."""
        grads = []
        for shape in shapes:
            grad = torch.empty(
                shape,
                dtype=dtype,
                device=torch.cuda.current_device(),
            )
            dist.recv(grad, src=src_rank, group=group)
            grads.append(grad)
        return grads

"""
Parallel state management for hybrid parallelism.

This module provides a singleton class that manages the distributed process groups
for all parallelism strategies. It handles:
- 3D parallelism mesh initialization (DP x TP x PP)
- Process group creation for each parallelism type
- Rank and group accessors for communication primitives

Process Group Organization:
--------------------------
For a configuration with DP=2, TP=2, PP=2 (8 GPUs total):

Global Rank Layout (DP major, then PP, then TP):
    DP0: [0, 1, 2, 3]  (PP0-TP0, PP0-TP1, PP1-TP0, PP1-TP1)
    DP1: [4, 5, 6, 7]  (PP0-TP0, PP0-TP1, PP1-TP0, PP1-TP1)

Data Parallel Groups (same TP rank, same PP stage):
    Group 0: [0, 4]  (DP ranks at PP=0, TP=0)
    Group 1: [1, 5]  (DP ranks at PP=0, TP=1)
    Group 2: [2, 6]  (DP ranks at PP=1, TP=0)
    Group 3: [3, 7]  (DP ranks at PP=1, TP=1)

Tensor Parallel Groups (same DP rank, same PP stage):
    Group 0: [0, 1]  (TP ranks at DP=0, PP=0)
    Group 1: [2, 3]  (TP ranks at DP=0, PP=1)
    Group 2: [4, 5]  (TP ranks at DP=1, PP=0)
    Group 3: [6, 7]  (TP ranks at DP=1, PP=1)

Pipeline Parallel Groups (same DP rank, same TP rank):
    Group 0: [0, 2]  (PP stages at DP=0, TP=0)
    Group 1: [1, 3]  (PP stages at DP=0, TP=1)
    Group 2: [4, 6]  (PP stages at DP=1, TP=0)
    Group 3: [5, 7]  (PP stages at DP=1, TP=1)
"""

import os
from typing import Optional, List
import torch
import torch.distributed as dist

from .logging_utils import get_logger

log = get_logger(__name__)


class ParallelState:
    """
    Singleton class for managing distributed parallel state.

    This class must be initialized once at the start of training.
    All other components access parallel state through class methods.

    Usage:
        # At start of training
        ParallelState.initialize(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            data_parallel_size=2,
        )

        # Anywhere in code
        tp_rank = ParallelState.get_tensor_parallel_rank()
        tp_group = ParallelState.get_tensor_parallel_group()
    """

    # Singleton state
    _initialized: bool = False

    # Parallelism sizes
    _tensor_parallel_size: int = 1
    _pipeline_parallel_size: int = 1
    _data_parallel_size: int = 1
    _expert_parallel_size: int = 1

    # Process groups
    _tensor_parallel_group: Optional[dist.ProcessGroup] = None
    _pipeline_parallel_group: Optional[dist.ProcessGroup] = None
    _data_parallel_group: Optional[dist.ProcessGroup] = None
    _expert_parallel_group: Optional[dist.ProcessGroup] = None
    _model_parallel_group: Optional[dist.ProcessGroup] = None  # TP x PP combined

    # Ranks within each group
    _tensor_parallel_rank: int = 0
    _pipeline_parallel_rank: int = 0
    _data_parallel_rank: int = 0
    _expert_parallel_rank: int = 0

    # Global rank info
    _global_rank: int = 0
    _world_size: int = 1
    _local_rank: int = 0

    # For pipeline parallelism
    _pipeline_prev_rank: Optional[int] = None
    _pipeline_next_rank: Optional[int] = None

    @classmethod
    def initialize(
        cls,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        data_parallel_size: int = 1,
        expert_parallel_size: int = 1,
        backend: str = "nccl",
    ):
        """
        Initialize parallel state and create all process groups.

        This must be called once at the start of training before any
        distributed operations.

        Args:
            tensor_parallel_size: Number of GPUs for tensor parallelism.
            pipeline_parallel_size: Number of pipeline stages.
            data_parallel_size: Number of data parallel replicas.
            expert_parallel_size: Number of GPUs for expert parallelism.
            backend: Distributed backend ('nccl' for GPU, 'gloo' for CPU).

        Raises:
            RuntimeError: If already initialized or if configuration is invalid.
        """
        if cls._initialized:
            raise RuntimeError(
                "ParallelState already initialized. "
                "Call ParallelState.destroy() before reinitializing."
            )

        # Initialize torch.distributed if not already done
        if not dist.is_initialized():
            # Get rank from environment (set by torchrun/launch)
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            local_rank = int(os.environ.get("LOCAL_RANK", 0))

            # Initialize process group
            dist.init_process_group(
                backend=backend,
                rank=rank,
                world_size=world_size,
            )

            # Set device
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)

        cls._global_rank = dist.get_rank()
        cls._world_size = dist.get_world_size()
        cls._local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Validate configuration
        expected_world_size = tensor_parallel_size * pipeline_parallel_size * data_parallel_size
        if cls._world_size != expected_world_size:
            raise ValueError(
                f"World size ({cls._world_size}) must equal "
                f"TP ({tensor_parallel_size}) x PP ({pipeline_parallel_size}) x "
                f"DP ({data_parallel_size}) = {expected_world_size}"
            )

        # Store sizes
        cls._tensor_parallel_size = tensor_parallel_size
        cls._pipeline_parallel_size = pipeline_parallel_size
        cls._data_parallel_size = data_parallel_size
        cls._expert_parallel_size = expert_parallel_size

        # Create process groups
        cls._create_tensor_parallel_groups()
        cls._create_pipeline_parallel_groups()
        cls._create_data_parallel_groups()
        cls._create_model_parallel_groups()

        if expert_parallel_size > 1:
            cls._create_expert_parallel_groups()

        cls._initialized = True

        # Log initialization (rank-0 filter is applied inside the logger).
        log.info(
            "ParallelState initialized: world=%d TP=%d PP=%d DP=%d EP=%d",
            cls._world_size,
            tensor_parallel_size,
            pipeline_parallel_size,
            data_parallel_size,
            expert_parallel_size,
        )

    @classmethod
    def _create_tensor_parallel_groups(cls):
        """
        Create tensor parallel groups.

        TP groups contain ranks that have the same DP rank and same PP stage.
        These ranks collaborate to compute a single layer with tensor parallelism.
        """
        tp_size = cls._tensor_parallel_size
        pp_size = cls._pipeline_parallel_size
        dp_size = cls._data_parallel_size

        # Create groups for all DP x PP combinations
        for dp_rank in range(dp_size):
            for pp_rank in range(pp_size):
                # Ranks in this TP group
                start_rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size
                ranks = list(range(start_rank, start_rank + tp_size))

                # Create the group
                group = dist.new_group(ranks)

                # Check if current rank is in this group
                if cls._global_rank in ranks:
                    cls._tensor_parallel_group = group
                    cls._tensor_parallel_rank = ranks.index(cls._global_rank)

    @classmethod
    def _create_pipeline_parallel_groups(cls):
        """
        Create pipeline parallel groups.

        PP groups contain ranks that have the same DP rank and same TP rank.
        These ranks form a pipeline where tensors flow from stage to stage.
        """
        tp_size = cls._tensor_parallel_size
        pp_size = cls._pipeline_parallel_size
        dp_size = cls._data_parallel_size

        # Create groups for all DP x TP combinations
        for dp_rank in range(dp_size):
            for tp_rank in range(tp_size):
                # Ranks in this PP group (one rank per pipeline stage)
                ranks = []
                for pp_rank in range(pp_size):
                    rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank
                    ranks.append(rank)

                # Create the group
                group = dist.new_group(ranks)

                # Check if current rank is in this group
                if cls._global_rank in ranks:
                    cls._pipeline_parallel_group = group
                    cls._pipeline_parallel_rank = ranks.index(cls._global_rank)

                    # Set prev/next ranks for P2P communication
                    stage_idx = cls._pipeline_parallel_rank
                    if stage_idx > 0:
                        cls._pipeline_prev_rank = ranks[stage_idx - 1]
                    if stage_idx < pp_size - 1:
                        cls._pipeline_next_rank = ranks[stage_idx + 1]

    @classmethod
    def _create_data_parallel_groups(cls):
        """
        Create data parallel groups.

        DP groups contain ranks that have the same PP stage and same TP rank.
        These ranks process different batches but have identical model parameters.
        """
        tp_size = cls._tensor_parallel_size
        pp_size = cls._pipeline_parallel_size
        dp_size = cls._data_parallel_size

        # Create groups for all PP x TP combinations
        for pp_rank in range(pp_size):
            for tp_rank in range(tp_size):
                # Ranks in this DP group (one rank per data parallel replica)
                ranks = []
                for dp_rank in range(dp_size):
                    rank = dp_rank * (pp_size * tp_size) + pp_rank * tp_size + tp_rank
                    ranks.append(rank)

                # Create the group
                group = dist.new_group(ranks)

                # Check if current rank is in this group
                if cls._global_rank in ranks:
                    cls._data_parallel_group = group
                    cls._data_parallel_rank = ranks.index(cls._global_rank)

    @classmethod
    def _create_model_parallel_groups(cls):
        """
        Create model parallel groups (TP x PP combined).

        Model parallel groups contain all ranks that collaborate on the same
        model replica. Used for some collective operations.
        """
        tp_size = cls._tensor_parallel_size
        pp_size = cls._pipeline_parallel_size
        dp_size = cls._data_parallel_size
        model_parallel_size = tp_size * pp_size

        for dp_rank in range(dp_size):
            start_rank = dp_rank * model_parallel_size
            ranks = list(range(start_rank, start_rank + model_parallel_size))

            group = dist.new_group(ranks)

            if cls._global_rank in ranks:
                cls._model_parallel_group = group

    @classmethod
    def _create_expert_parallel_groups(cls):
        """
        Create expert parallel groups.

        EP groups are used for MoE all-to-all communication.
        Typically aligned with TP groups but can be configured separately.
        """
        ep_size = cls._expert_parallel_size

        # For simplicity, we create EP groups that span TP ranks
        # This means EP is within the TP dimension
        # More complex configurations possible but this is common

        # Number of EP groups = world_size / ep_size
        num_groups = cls._world_size // ep_size

        for i in range(num_groups):
            ranks = list(range(i * ep_size, (i + 1) * ep_size))
            group = dist.new_group(ranks)

            if cls._global_rank in ranks:
                cls._expert_parallel_group = group
                cls._expert_parallel_rank = ranks.index(cls._global_rank)

    @classmethod
    def destroy(cls):
        """Clean up parallel state and destroy process groups."""
        if dist.is_initialized():
            dist.destroy_process_group()

        cls._initialized = False
        cls._tensor_parallel_group = None
        cls._pipeline_parallel_group = None
        cls._data_parallel_group = None
        cls._expert_parallel_group = None
        cls._model_parallel_group = None

    # ========== Accessors ==========

    @classmethod
    def is_initialized(cls) -> bool:
        """Check if parallel state has been initialized."""
        return cls._initialized

    @classmethod
    def get_global_rank(cls) -> int:
        """Get global rank across all processes."""
        return cls._global_rank

    @classmethod
    def get_world_size(cls) -> int:
        """Get total number of processes."""
        return cls._world_size

    @classmethod
    def get_local_rank(cls) -> int:
        """Get local rank within the node."""
        return cls._local_rank

    # ----- Tensor Parallel -----

    @classmethod
    def get_tensor_parallel_rank(cls) -> int:
        """Get rank within tensor parallel group."""
        return cls._tensor_parallel_rank

    @classmethod
    def get_tensor_parallel_size(cls) -> int:
        """Get tensor parallel group size."""
        return cls._tensor_parallel_size

    @classmethod
    def get_tensor_parallel_group(cls) -> Optional[dist.ProcessGroup]:
        """Get tensor parallel process group."""
        return cls._tensor_parallel_group

    # ----- Pipeline Parallel -----

    @classmethod
    def get_pipeline_parallel_rank(cls) -> int:
        """Get rank within pipeline parallel group (i.e., pipeline stage index)."""
        return cls._pipeline_parallel_rank

    @classmethod
    def get_pipeline_parallel_size(cls) -> int:
        """Get pipeline parallel group size (i.e., number of stages)."""
        return cls._pipeline_parallel_size

    @classmethod
    def get_pipeline_parallel_group(cls) -> Optional[dist.ProcessGroup]:
        """Get pipeline parallel process group."""
        return cls._pipeline_parallel_group

    @classmethod
    def get_pipeline_prev_rank(cls) -> Optional[int]:
        """Get global rank of previous pipeline stage (None if first stage)."""
        return cls._pipeline_prev_rank

    @classmethod
    def get_pipeline_next_rank(cls) -> Optional[int]:
        """Get global rank of next pipeline stage (None if last stage)."""
        return cls._pipeline_next_rank

    @classmethod
    def is_pipeline_first_stage(cls) -> bool:
        """Check if current rank is the first pipeline stage."""
        return cls._pipeline_parallel_rank == 0

    @classmethod
    def is_pipeline_last_stage(cls) -> bool:
        """Check if current rank is the last pipeline stage."""
        return cls._pipeline_parallel_rank == cls._pipeline_parallel_size - 1

    # ----- Data Parallel -----

    @classmethod
    def get_data_parallel_rank(cls) -> int:
        """Get rank within data parallel group."""
        return cls._data_parallel_rank

    @classmethod
    def get_data_parallel_size(cls) -> int:
        """Get data parallel group size."""
        return cls._data_parallel_size

    @classmethod
    def get_data_parallel_group(cls) -> Optional[dist.ProcessGroup]:
        """Get data parallel process group."""
        return cls._data_parallel_group

    # ----- Expert Parallel -----

    @classmethod
    def get_expert_parallel_rank(cls) -> int:
        """Get rank within expert parallel group."""
        return cls._expert_parallel_rank

    @classmethod
    def get_expert_parallel_size(cls) -> int:
        """Get expert parallel group size."""
        return cls._expert_parallel_size

    @classmethod
    def get_expert_parallel_group(cls) -> Optional[dist.ProcessGroup]:
        """Get expert parallel process group."""
        return cls._expert_parallel_group

    # ----- Model Parallel -----

    @classmethod
    def get_model_parallel_group(cls) -> Optional[dist.ProcessGroup]:
        """Get model parallel (TP x PP) process group."""
        return cls._model_parallel_group

    @classmethod
    def get_model_parallel_size(cls) -> int:
        """Get model parallel group size (TP x PP)."""
        return cls._tensor_parallel_size * cls._pipeline_parallel_size

    # ========== Utility Methods ==========

    @classmethod
    def get_layers_for_pipeline_stage(
        cls,
        num_layers: int,
        stage: Optional[int] = None,
    ) -> tuple:
        """
        Get the range of layers for a pipeline stage.

        Args:
            num_layers: Total number of layers in the model.
            stage: Pipeline stage index. If None, uses current rank's stage.

        Returns:
            Tuple of (start_layer_idx, end_layer_idx) exclusive.
        """
        if stage is None:
            stage = cls._pipeline_parallel_rank

        pp_size = cls._pipeline_parallel_size
        layers_per_stage = num_layers // pp_size

        start = stage * layers_per_stage
        end = start + layers_per_stage

        # Last stage gets any remaining layers
        if stage == pp_size - 1:
            end = num_layers

        return (start, end)

    @classmethod
    def print_parallel_info(cls):
        """Log parallel configuration info for debugging (every rank)."""
        if not cls._initialized:
            log.warning("ParallelState not initialized")
            return

        info = [
            f"Global {cls._global_rank}/{cls._world_size}",
            f"Local {cls._local_rank}",
            f"TP {cls._tensor_parallel_rank}/{cls._tensor_parallel_size}",
            f"PP {cls._pipeline_parallel_rank}/{cls._pipeline_parallel_size}",
            f"DP {cls._data_parallel_rank}/{cls._data_parallel_size}",
            f"EP {cls._expert_parallel_rank}/{cls._expert_parallel_size}",
            f"pp_prev={cls._pipeline_prev_rank} pp_next={cls._pipeline_next_rank}",
        ]

        # Bypass rank-0 filter so every rank reports itself during debugging.
        log.warning(" | ".join(info))

    @classmethod
    def barrier(cls, group: Optional[str] = None):
        """
        Synchronize processes in a group.

        Args:
            group: Which group to sync ('dp', 'tp', 'pp', 'ep', 'model', or None for world).
        """
        if group is None:
            dist.barrier()
        elif group == "dp":
            dist.barrier(group=cls._data_parallel_group)
        elif group == "tp":
            dist.barrier(group=cls._tensor_parallel_group)
        elif group == "pp":
            dist.barrier(group=cls._pipeline_parallel_group)
        elif group == "ep":
            dist.barrier(group=cls._expert_parallel_group)
        elif group == "model":
            dist.barrier(group=cls._model_parallel_group)
        else:
            raise ValueError(f"Unknown group: {group}")

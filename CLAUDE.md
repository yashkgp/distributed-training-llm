# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an educational implementation of hybrid 3D parallelism for large language model training, combining five parallelism strategies: Data Parallelism (DP), Tensor Parallelism (TP), Pipeline Parallelism (PP), Sequence Parallelism (SP), and Expert Parallelism (EP). Supports 4-8 GPUs locally or multi-node AWS deployment.

## Common Commands

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
# Single GPU test
python hybrid_parallelism/train.py --config configs/dev_4gpu.yaml --dp 1 --tp 1 --pp 1

# Multi-GPU (4 GPUs)
torchrun --nproc_per_node=4 hybrid_parallelism/train.py --config configs/dev_4gpu.yaml

# Multi-Node (8 GPUs across 2 nodes)
torchrun --nnodes=2 --nproc_per_node=4 --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=29500 \
    hybrid_parallelism/train.py --config configs/hybrid_8gpu.yaml
```

### Testing
```bash
# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_tensor_parallel.py -v

# Run a specific test
pytest tests/test_tensor_parallel.py::test_column_parallel_linear -v
```

### Benchmarking
```bash
torchrun --nproc_per_node=8 scripts/benchmark.py --ablation-study
```

## Architecture

### Core Components

**ParallelState** (`hybrid_parallelism/parallel_state.py`): Singleton managing process groups and rank information. Initialized once at training start, accessed globally via class methods. Creates 5 process groups: `tensor_parallel_group`, `pipeline_parallel_group`, `data_parallel_group`, `expert_parallel_group`, `model_parallel_group`.

**Configuration System** (`hybrid_parallelism/config.py`): Four nested dataclasses - `ParallelConfig`, `ModelConfig`, `TrainingConfig`, `HybridParallelConfig`. Loads from YAML via `from_yaml()`. Validates cross-config constraints (e.g., num_layers divisible by PP size).

**Layer Implementations** (`hybrid_parallelism/layers/`):
- `tensor_parallel.py`: Megatron-LM style `ColumnParallelLinear`, `RowParallelLinear`, `ParallelAttention`, `ParallelMLP`
- `sequence_parallel.py`: `SequenceParallelLayerNorm` with all-gather/reduce-scatter
- `embeddings.py`: `VocabParallelEmbedding`, `ParallelLMHead`
- `moe.py`: `TopKGate`, `ExpertMLP`, `MoELayer` with all-to-all dispatch

**Pipeline Parallelism** (`hybrid_parallelism/pipeline/`):
- `schedule.py`: `GPipeSchedule` (all F then all B) and `OneForwardOneBackwardSchedule` (interleaved, lower memory)
- `stage.py`: `PipelineStage` wrapper with P2P communication

**Training** (`hybrid_parallelism/trainer.py`): `HybridParallelTrainer` handles micro-batching, pipeline scheduling, gradient all-reduce across DP groups, gradient clipping with TP awareness, mixed precision (BF16/FP16).

### Key Patterns

**Autograd Function Pattern**: Custom `torch.autograd.Function` subclasses (`_CopyToModelParallelRegion`, `_ReduceFromModelParallelRegion`) handle collective operations (all-reduce, all-gather, reduce-scatter) in forward/backward passes.

**Process Group Organization**: 3D mesh with DP × TP × PP dimensions. Each rank belongs to multiple process groups simultaneously. Rank mapping requires understanding global rank → (dp_rank, tp_rank, pp_rank) decomposition.

**Gradient Synchronization**: All-reduce happens after pipeline backward pass, across data parallel groups only. Gradient clipping accounts for tensor parallel partitioning.

### Configuration Files

- `configs/dev_4gpu.yaml`: 2D parallelism (DP=2, TP=2) for development
- `configs/hybrid_8gpu.yaml`: Full 5D parallelism (DP=2, TP=2, PP=2, SP, EP) with MoE

## Entry Points

- **Training**: `hybrid_parallelism/train.py` - main entry, parses CLI/config, initializes ParallelState
- **Benchmarking**: `scripts/benchmark.py` - ablation study comparing parallelism strategies
- **AWS Launcher**: `scripts/launch_aws.py` - EC2 provisioning, EFA networking, cost estimation

## Testing Notes

- Tests require CUDA (skip on non-GPU systems)
- Tests mock ParallelState for single-GPU unit testing
- See `tests/test_tensor_parallel.py` for patterns on testing distributed layers

# Hybrid Parallelism Training Pipeline for LLMs

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/yashkgp/distributed-training-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/yashkgp/distributed-training-llm/actions/workflows/ci.yml)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

An educational-quality implementation of five-way hybrid parallelism (DP / TP / PP / SP / EP) for Large Language Model training, built from scratch on top of PyTorch and `torch.distributed`. Runs on 4-8 local GPUs or multi-node AWS.

> **Blog post**: [*Building hybrid parallelism from scratch*](blog/hybrid-parallelism.md) — a walk-through of the trickiest parts (Column→Row tensor-parallel, 1F1B pipeline bubbles, sequence-parallel LayerNorm).

## Overview

This project implements a hybrid parallelism training pipeline that combines:

- **Data Parallelism (DP)**: Replicate model across GPUs, split batches
- **Tensor Parallelism (TP)**: Split individual layers across GPUs (Megatron-LM style)
- **Pipeline Parallelism (PP)**: Split model vertically across stages (GPipe/1F1B)
- **Sequence Parallelism (SP)**: Split sequence dimension for activation memory savings
- **Expert Parallelism (EP)**: Distribute MoE experts across GPUs

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │        Hybrid Parallel Training         │
                    └─────────────────────────────────────────┘
                                       │
        ┌──────────────────────────────┼──────────────────────────────┐
        │                              │                              │
   ┌────▼────┐                   ┌────▼────┐                   ┌────▼────┐
   │   DP    │                   │   TP    │                   │   PP    │
   │ Replica │                   │  Split  │                   │  Stage  │
   │    0    │                   │  Layer  │                   │    0    │
   └─────────┘                   └─────────┘                   └─────────┘
        │                              │                              │
   Gradient                    Column/Row                        P2P
   AllReduce                   Parallel                      Communication
```

## Project Structure

```
hybrid_parallelism/
├── __init__.py
├── config.py              # Configuration dataclasses
├── parallel_state.py      # Process group management
├── model.py               # Hybrid parallel transformer
├── trainer.py             # Training loop with all parallelism
├── data.py                # Distributed data loading
├── train.py               # Main training script
├── layers/
│   ├── tensor_parallel.py # ColumnParallel, RowParallel, TP Attention/MLP
│   ├── sequence_parallel.py # SP LayerNorm, all-gather/reduce-scatter
│   ├── embeddings.py      # Vocab parallel embeddings
│   └── moe.py             # MoE with expert parallelism
└── pipeline/
    ├── stage.py           # Pipeline stage wrapper
    └── schedule.py        # GPipe and 1F1B schedules

scripts/
├── launch_aws.py          # AWS multi-node launcher
└── benchmark.py           # Performance benchmarking

configs/
├── dev_4gpu.yaml          # Development config (4 GPUs)
└── hybrid_8gpu.yaml       # Full hybrid config (8 GPUs)

tests/
├── test_tensor_parallel.py
├── test_moe.py
└── test_pipeline.py
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Local Training (Single Node)

```bash
# 4 GPU setup
torchrun --nproc_per_node=4 hybrid_parallelism/train.py \
    --config configs/dev_4gpu.yaml

# 8 GPU full hybrid
torchrun --nproc_per_node=8 hybrid_parallelism/train.py \
    --config configs/hybrid_8gpu.yaml
```

### Multi-Node Training (AWS)

```bash
# On each node:
torchrun \
    --nnodes=2 \
    --nproc_per_node=4 \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=29500 \
    hybrid_parallelism/train.py --config configs/hybrid_8gpu.yaml
```

### Run Benchmarks

```bash
# Single configuration
torchrun --nproc_per_node=4 scripts/benchmark.py \
    --dp 2 --tp 2 --seq-len 1024

# Ablation study (all configurations)
torchrun --nproc_per_node=8 scripts/benchmark.py --ablation-study
```

## Configuration

### Parallelism Configuration

```yaml
parallel:
  data_parallel_size: 2      # Number of data parallel replicas
  tensor_parallel_size: 2    # GPUs per layer split
  pipeline_parallel_size: 2  # Number of pipeline stages
  sequence_parallel: true    # Enable sequence parallelism
  expert_parallel_size: 2    # GPUs for expert distribution
  num_experts: 8             # Total MoE experts
  top_k_experts: 2           # Experts per token
  num_micro_batches: 8       # Micro-batches for pipeline
  pipeline_schedule: "1f1b"  # "gpipe" or "1f1b"
```

### Model Configuration

```yaml
model:
  hidden_size: 1024
  num_layers: 24
  num_attention_heads: 16
  vocab_size: 50257
  max_seq_length: 2048
  ffn_hidden_size: 4096
  use_moe: true
  moe_layer_frequency: 2     # MoE every 2 layers
```

## Parallelism Strategies Explained

### Data Parallelism (DP)
Each GPU holds a complete model replica. Batches are split across replicas, and gradients are synchronized via all-reduce after each step.

```
GPU 0: Model replica → Batch 0 → Grad 0 ─┐
GPU 1: Model replica → Batch 1 → Grad 1 ─┼→ AllReduce → Update
GPU 2: Model replica → Batch 2 → Grad 2 ─┤
GPU 3: Model replica → Batch 3 → Grad 3 ─┘
```

### Tensor Parallelism (TP)
Individual layers are split across GPUs. Uses Column-parallel and Row-parallel linear layers to minimize communication.

```
Column Parallel:         Row Parallel:
Y = [X @ W_0^T | X @ W_1^T]  →  Y = sum(X_i @ W_i^T)
     (no comm)                    (all-reduce)
```

### Pipeline Parallelism (PP)
Model layers are distributed across stages. Micro-batches flow through the pipeline.

**GPipe Schedule**: All forwards, then all backwards
**1F1B Schedule**: Interleaved for lower memory

```
1F1B Example (4 stages, 8 micro-batches):
Stage 0: F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7
Stage 1:    F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 F6 B4 F7 B5 B6 B7
Stage 2:       F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 B7
Stage 3:          F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7
```

### Sequence Parallelism (SP)
Partitions the sequence dimension in LayerNorm and Dropout to reduce activation memory.

```
Memory savings: activations reduced by 1/TP_size
Communication: all-gather before attention, reduce-scatter after
```

### Expert Parallelism (EP)
MoE experts are distributed across GPUs. Uses all-to-all for token routing.

```
GPU 0: Experts 0-3  ┐
GPU 1: Experts 4-7  ┼→ All-to-All dispatch → Compute → All-to-All combine
```

## AWS Deployment

### Instance Recommendations

| Use Case | Instance | GPUs | Memory | Cost (spot) |
|----------|----------|------|--------|-------------|
| Development | g5.xlarge | 1 A10G | 24GB | ~$0.30/hr |
| Training | p3.2xlarge | 1 V100 | 16GB | ~$0.92/hr |
| Multi-GPU | p3.8xlarge | 4 V100 | 64GB | ~$3.68/hr |
| Production | p4d.24xlarge | 8 A100 | 320GB | ~$9.83/hr |

### EFA Networking

For optimal multi-node performance:

```bash
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1
export NCCL_DEBUG=INFO
export NCCL_PROTO=simple
```

### Cost Estimation

```bash
python scripts/launch_aws.py --estimate-cost \
    --instance-type p3.2xlarge \
    --num-nodes 4 \
    --hours 8 \
    --use-spot
```

## Benchmarking

Run ablation study to compare parallelism strategies:

```bash
torchrun --nproc_per_node=8 scripts/benchmark.py --ablation-study
```

Expected output:
```
Config          Tok/s     Step(ms)    Mem(GB)     Efficiency
----------------------------------------------------------------
dp_only         45000       22.2        8.5          100%
dp_tp           42000       23.8        4.8           93%
dp_pp           40000       25.0        5.2           89%
dp_tp_pp        38000       26.3        3.2           84%
dp_tp_sp        44000       22.7        3.0           98%
```

## Success Criteria

- [x] Train toy model on 4-8 GPUs with all parallelism types
- [x] Demonstrate memory savings from SP and PP
- [x] Show near-linear scaling with DP and TP
- [x] Educational comments explaining parallelism decisions
- [x] Ablation configs to test each strategy

## Testing

```bash
pytest tests/ -v
```

## Key Formulas

**Gradient All-Reduce (DP)**:
```
g_global = (1/N) * Σ g_i
```

**Load Balancing Loss (MoE)**:
```
L_aux = α * N * Σ(f_i * P_i)
where f_i = tokens_routed_to_expert_i / total_tokens
      P_i = mean(routing_probability_to_expert_i)
```

**Pipeline Bubble Ratio**:
```
GPipe:  bubble = (pp_size - 1) / num_micro_batches
1F1B:   bubble = (pp_size - 1) / (num_micro_batches + pp_size - 1)
```

## References

- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
- [GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism](https://arxiv.org/abs/1811.06965)
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
- [Switch Transformers: Scaling to Trillion Parameter Models](https://arxiv.org/abs/2101.03961)

## Citation

If you use this code in your research or coursework, please cite:

```bibtex
@misc{jain2026hybridparallelism,
  author       = {Yash Jain},
  title        = {Hybrid Parallelism Training Pipeline for LLMs},
  year         = {2026},
  howpublished = {\url{https://github.com/yashkgp/distributed-training-llm}},
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). You may not use this project except in compliance with that license.

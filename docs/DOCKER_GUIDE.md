# Docker Guide

## Prerequisites

- Docker Engine 20.10+
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- NVIDIA GPU with CUDA 12.1+ compatible drivers

Verify GPU access:
```bash
docker run --gpus all nvidia/cuda:12.1.1-runtime-ubuntu22.04 nvidia-smi
```

## Building

```bash
docker build -t hybrid-parallelism .
```

## Running

### Single-GPU Development
```bash
docker compose run --rm dev
```

### Run Tests
```bash
docker compose run --rm test
```

### 4-GPU Training
```bash
docker compose run --rm train-4gpu
```

### 8-GPU Full Hybrid Parallelism
```bash
docker compose run --rm train-8gpu
```

### Benchmarking
```bash
docker compose run --rm benchmark
```

### Custom Configuration
```bash
docker run --gpus all -v $(pwd)/configs:/workspace/configs:ro \
    hybrid-parallelism train --config configs/my_config.yaml
```

### Interactive Shell
```bash
docker run --gpus all -it hybrid-parallelism shell
```

## Volumes

| Mount | Purpose |
|-------|---------|
| `./configs` | Configuration YAML files (read-only) |
| `./outputs` | Training outputs and logs |
| `./checkpoints` | Model checkpoints |
| `./profiling` | Profiling results |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MASTER_ADDR` | `localhost` | Distributed training master address |
| `MASTER_PORT` | `29500` | Distributed training master port |
| `NCCL_DEBUG` | `WARN` | NCCL logging level (WARN/INFO) |
| `NCCL_SHM_DISABLE` | `0` | Disable shared memory transport |

## Troubleshooting

**NCCL errors**: Set `NCCL_DEBUG=INFO` for detailed logs:
```bash
docker run --gpus all -e NCCL_DEBUG=INFO hybrid-parallelism train
```

**Out of memory**: Reduce `micro_batch_size` in your config YAML.

**Permission denied**: Ensure the NVIDIA Container Toolkit is installed and the Docker daemon has GPU access.

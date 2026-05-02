#!/bin/bash
set -euo pipefail

# Detect available GPUs
NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
echo "[entrypoint] Detected ${NUM_GPUS} GPU(s)"

# Set NCCL environment based on GPU count
if [ "$NUM_GPUS" -gt 1 ]; then
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
fi

# Graceful shutdown
cleanup() {
    echo "[entrypoint] Shutting down..."
    kill -TERM "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    exit 0
}
trap cleanup SIGTERM SIGINT

MODE="${1:-train}"
shift || true

case "$MODE" in
    train)
        if [ "$NUM_GPUS" -gt 1 ]; then
            echo "[entrypoint] Launching distributed training on ${NUM_GPUS} GPUs"
            torchrun --nproc_per_node="$NUM_GPUS" \
                --master_addr="${MASTER_ADDR:-localhost}" \
                --master_port="${MASTER_PORT:-29500}" \
                hybrid_parallelism/train.py "$@" &
        else
            echo "[entrypoint] Launching single-GPU training"
            python hybrid_parallelism/train.py "$@" &
        fi
        ;;
    test)
        echo "[entrypoint] Running tests"
        python -m pytest tests/ -v "$@" &
        ;;
    benchmark)
        echo "[entrypoint] Running benchmark"
        torchrun --nproc_per_node="$NUM_GPUS" scripts/benchmark.py "$@" &
        ;;
    shell)
        exec /bin/bash
        ;;
    *)
        echo "[entrypoint] Unknown mode: $MODE"
        echo "Usage: <train|test|benchmark|shell> [args...]"
        exit 1
        ;;
esac

PID=$!
wait "$PID"

# ==============================================================================
# Multi-stage Dockerfile for Hybrid 3D Parallelism LLM Training
# Build:  docker build -t hybrid-parallelism .
# Run:    docker run --gpus all hybrid-parallelism train --config configs/dev_4gpu.yaml
# ==============================================================================

# Stage 1: Builder
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3.10-venv python3-pip build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir torch>=2.0.0 --index-url https://download.pytorch.org/whl/cu121

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Stage 2: Runtime
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# NCCL tuning
ENV NCCL_SHM_DISABLE=0 NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=eth0 \
    NCCL_BUFFSIZE=8388608 NCCL_P2P_DISABLE=0 NCCL_IB_DISABLE=0

# PyTorch distributed defaults
ENV MASTER_ADDR=localhost MASTER_PORT=29500 PYTHONUNBUFFERED=1

# Non-root user
RUN groupadd --gid 1000 trainer && \
    useradd --uid 1000 --gid trainer --shell /bin/bash --create-home trainer

WORKDIR /workspace

COPY --chown=trainer:trainer . /workspace/
COPY --chown=trainer:trainer docker/entrypoint.sh /workspace/docker/entrypoint.sh
RUN chmod +x /workspace/docker/entrypoint.sh

RUN mkdir -p outputs checkpoints logs profiling && \
    chown -R trainer:trainer outputs checkpoints logs profiling

USER trainer

LABEL maintainer="Hybrid Parallelism" \
      description="Hybrid 3D Parallel LLM Training (DP+TP+PP+SP+EP)" \
      cuda.version="12.1" python.version="3.10"

HEALTHCHECK --interval=60s --timeout=10s --retries=3 \
    CMD python -c "import torch; assert torch.cuda.is_available()" || exit 1

ENTRYPOINT ["/workspace/docker/entrypoint.sh"]
CMD ["train", "--config", "configs/dev_4gpu.yaml"]

#!/usr/bin/env python3
"""
AWS Multi-Node Launcher for Distributed Training.

This script handles:
- EC2 instance provisioning (spot or on-demand)
- EFA network optimization for NCCL
- Security group configuration
- S3 checkpoint storage setup
- torchrun invocation across nodes

Usage:
    python scripts/launch_aws.py --config configs/hybrid_8gpu.yaml \\
        --instance-type p3.2xlarge \\
        --num-nodes 4 \\
        --use-spot

For local testing (without AWS):
    python scripts/launch_aws.py --local --num-gpus 4 \\
        --config configs/dev_4gpu.yaml
"""

import argparse
import os
import subprocess
import json
from typing import Optional, List, Dict
from dataclasses import dataclass


@dataclass
class AWSInstancePricing:
    """AWS instance pricing information (approximate)."""
    on_demand: float
    spot: float
    gpu_count: int
    gpu_type: str
    gpu_memory_gb: int


# Pricing as of 2024 (us-east-1, approximate)
INSTANCE_PRICING = {
    "g5.xlarge": AWSInstancePricing(1.006, 0.30, 1, "A10G", 24),
    "g5.2xlarge": AWSInstancePricing(1.212, 0.36, 1, "A10G", 24),
    "g5.4xlarge": AWSInstancePricing(1.624, 0.49, 1, "A10G", 24),
    "g5.12xlarge": AWSInstancePricing(5.672, 1.70, 4, "A10G", 96),
    "g5.48xlarge": AWSInstancePricing(16.288, 4.89, 8, "A10G", 192),
    "p3.2xlarge": AWSInstancePricing(3.06, 0.92, 1, "V100", 16),
    "p3.8xlarge": AWSInstancePricing(12.24, 3.67, 4, "V100", 64),
    "p3.16xlarge": AWSInstancePricing(24.48, 7.34, 8, "V100", 128),
    "p4d.24xlarge": AWSInstancePricing(32.77, 9.83, 8, "A100", 320),
}

# EFA-enabled instance families
EFA_ENABLED = {"p3.16xlarge", "p4d.24xlarge", "p4de.24xlarge", "p5.48xlarge"}


def estimate_cost(
    instance_type: str,
    num_nodes: int,
    hours: float,
    use_spot: bool = True,
) -> Dict[str, float]:
    """
    Estimate AWS cost for a training run.

    Args:
        instance_type: EC2 instance type.
        num_nodes: Number of instances.
        hours: Expected duration in hours.
        use_spot: Whether to use spot instances.

    Returns:
        Dictionary with cost breakdown.
    """
    if instance_type not in INSTANCE_PRICING:
        return {"error": f"Unknown instance type: {instance_type}"}

    pricing = INSTANCE_PRICING[instance_type]
    hourly_rate = pricing.spot if use_spot else pricing.on_demand

    total_cost = hourly_rate * num_nodes * hours
    total_gpus = pricing.gpu_count * num_nodes
    total_gpu_memory = pricing.gpu_memory_gb * num_nodes

    return {
        "instance_type": instance_type,
        "num_nodes": num_nodes,
        "hours": hours,
        "price_type": "spot" if use_spot else "on_demand",
        "hourly_per_node": hourly_rate,
        "total_hourly": hourly_rate * num_nodes,
        "total_estimated_cost": round(total_cost, 2),
        "total_gpus": total_gpus,
        "total_gpu_memory_gb": total_gpu_memory,
        "gpu_type": pricing.gpu_type,
    }


def get_efa_env_vars() -> Dict[str, str]:
    """
    Get environment variables for optimal EFA/NCCL performance.

    These settings optimize NCCL communication over EFA networking.
    """
    return {
        # EFA provider settings
        "FI_PROVIDER": "efa",
        "FI_EFA_USE_DEVICE_RDMA": "1",

        # NCCL settings
        "NCCL_DEBUG": "INFO",
        "NCCL_PROTO": "simple",  # Better for small messages
        "NCCL_TREE_THRESHOLD": "0",  # Use ring for all sizes

        # Timeout settings (important for large clusters)
        "NCCL_TIMEOUT": "3600",  # 1 hour timeout

        # Memory settings
        "NCCL_BUFFSIZE": "8388608",  # 8MB buffer

        # IB settings (for older instances)
        "NCCL_IB_DISABLE": "0",
    }


def generate_torchrun_command(
    script_path: str,
    config_path: str,
    num_nodes: int,
    gpus_per_node: int,
    master_addr: str,
    master_port: int = 29500,
    node_rank: int = 0,
) -> str:
    """
    Generate torchrun command for distributed training.

    Args:
        script_path: Path to training script.
        config_path: Path to config YAML.
        num_nodes: Total number of nodes.
        gpus_per_node: GPUs per node.
        master_addr: Master node address.
        master_port: Master port for rendezvous.
        node_rank: This node's rank.

    Returns:
        Torchrun command string.
    """
    cmd = f"""torchrun \\
    --nnodes={num_nodes} \\
    --nproc_per_node={gpus_per_node} \\
    --node_rank={node_rank} \\
    --master_addr={master_addr} \\
    --master_port={master_port} \\
    {script_path} --config {config_path}"""

    return cmd


def generate_setup_script(
    repo_url: str = "https://github.com/yashkgp/distributed-training-llm.git",
    branch: str = "main",
) -> str:
    """
    Generate node setup script for fresh EC2 instances.

    Returns:
        Bash script to set up a node.
    """
    efa_vars = get_efa_env_vars()
    efa_exports = "\n".join([f'export {k}="{v}"' for k, v in efa_vars.items()])

    script = f"""#!/bin/bash
set -ex

# System updates
sudo yum update -y
sudo yum install -y git python3-pip

# Install PyTorch with CUDA 11.8
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install EFA drivers (if not pre-installed)
if ! command -v fi_info &> /dev/null; then
    echo "Installing EFA..."
    curl -O https://efa-installer.amazonaws.com/aws-efa-installer-latest.tar.gz
    tar -xf aws-efa-installer-latest.tar.gz
    cd aws-efa-installer && sudo ./efa_installer.sh -y
    cd ..
fi

# Set NCCL/EFA environment variables
{efa_exports}

# Clone repository
if [ ! -d "hybrid_parallelism" ]; then
    git clone {repo_url} -b {branch}
fi
cd hybrid_parallelism

# Install Python dependencies
pip3 install -r requirements.txt

echo "Setup complete!"
"""

    return script


def launch_local(
    config_path: str,
    num_gpus: int = 4,
    extra_args: str = "",
):
    """
    Launch training locally for testing.

    Args:
        config_path: Path to config YAML.
        num_gpus: Number of local GPUs to use.
        extra_args: Additional command line arguments.
    """
    script_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "hybrid_parallelism",
        "train.py",
    )

    cmd = f"""torchrun \\
    --standalone \\
    --nproc_per_node={num_gpus} \\
    {script_path} --config {config_path} {extra_args}"""

    print(f"Launching local training with command:\n{cmd}")
    subprocess.run(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="AWS Training Launcher")

    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--instance-type", type=str, default="p3.2xlarge")
    parser.add_argument("--num-nodes", type=int, default=2)
    parser.add_argument("--use-spot", action="store_true")
    parser.add_argument("--estimate-cost", action="store_true", help="Only estimate cost")
    parser.add_argument("--hours", type=float, default=8.0, help="Expected hours for cost")
    parser.add_argument("--local", action="store_true", help="Run locally instead of AWS")
    parser.add_argument("--num-gpus", type=int, default=4, help="GPUs for local run")
    parser.add_argument("--extra-args", type=str, default="", help="Extra training args")

    args = parser.parse_args()

    if args.estimate_cost:
        # Just print cost estimate
        cost = estimate_cost(
            args.instance_type,
            args.num_nodes,
            args.hours,
            args.use_spot,
        )
        print("\nCost Estimate:")
        for k, v in cost.items():
            print(f"  {k}: {v}")
        return

    if args.local:
        # Local training
        launch_local(args.config, args.num_gpus, args.extra_args)
        return

    # AWS launch would go here
    # For now, print instructions
    gpus_per_node = INSTANCE_PRICING.get(args.instance_type, AWSInstancePricing(0, 0, 1, "", 0)).gpu_count

    print("\n" + "=" * 60)
    print("AWS Training Launch Instructions")
    print("=" * 60)

    cost = estimate_cost(args.instance_type, args.num_nodes, args.hours, args.use_spot)
    print(f"\nEstimated Cost: ${cost['total_estimated_cost']:.2f}")
    print(f"  {args.num_nodes} x {args.instance_type}")
    print(f"  {cost['total_gpus']} total GPUs ({cost['gpu_type']})")
    print(f"  {cost['total_gpu_memory_gb']} GB total GPU memory")

    print("\n1. Launch EC2 instances with these specs:")
    print(f"   - Instance type: {args.instance_type}")
    print(f"   - Count: {args.num_nodes}")
    print(f"   - AMI: Deep Learning AMI (Ubuntu) or Amazon Linux 2")
    print(f"   - Spot: {'Yes' if args.use_spot else 'No'}")
    if args.instance_type in EFA_ENABLED:
        print("   - EFA enabled: Yes (recommended for this instance)")

    print("\n2. Run setup script on each node:")
    print("-" * 40)
    print(generate_setup_script()[:500] + "\n...")

    print("\n3. Run torchrun on each node:")
    print("-" * 40)
    cmd = generate_torchrun_command(
        "hybrid_parallelism/train.py",
        args.config,
        args.num_nodes,
        gpus_per_node,
        "<MASTER_NODE_IP>",
    )
    print(cmd)

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()

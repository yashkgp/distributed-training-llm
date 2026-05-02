#!/usr/bin/env python3
"""
CLI tool for automatic parallelism configuration.

Usage:
    python scripts/auto_configure.py --num-gpus 8 --gpu-type A100-80GB
    python scripts/auto_configure.py --config configs/hybrid_8gpu.yaml --num-gpus 8
    python scripts/auto_configure.py --num-gpus 4 --gpu-type RTX4090-24GB --output configs/auto.yaml
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hybrid_parallelism.config import ModelConfig, TrainingConfig, HybridParallelConfig, ParallelConfig
from hybrid_parallelism.auto_parallel import AutoParallelConfigurator, ClusterInfo, GPU_PRESETS


def print_header(text: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")


def print_table(headers: list, rows: list) -> None:
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def main():
    parser = argparse.ArgumentParser(description="Auto-configure parallelism for hybrid training")
    parser.add_argument("--config", type=str, help="Path to existing config YAML (for model/training settings)")
    parser.add_argument("--num-gpus", type=int, required=True, help="Number of available GPUs")
    parser.add_argument("--gpu-type", type=str, default="A100-80GB",
                        choices=list(GPU_PRESETS.keys()), help="GPU type preset")
    parser.add_argument("--gpus-per-node", type=int, default=8, help="GPUs per node")
    parser.add_argument("--top-k", type=int, default=3, help="Number of recommendations")
    parser.add_argument("--output", type=str, help="Save best config to YAML file")
    args = parser.parse_args()

    # Load model/training config
    if args.config:
        config = HybridParallelConfig.from_yaml(args.config)
        model_config = config.model
        training_config = config.training
    else:
        model_config = ModelConfig()
        training_config = TrainingConfig()

    cluster = ClusterInfo.from_preset(args.gpu_type, args.num_gpus, args.gpus_per_node)
    configurator = AutoParallelConfigurator(model_config, training_config)

    # Print info
    print_header("Cluster Info")
    print(f"  GPUs:       {cluster.num_gpus}x {cluster.gpu_type} ({cluster.gpu_memory_gb}GB each)")
    print(f"  Intra-node: {cluster.intra_node_bandwidth_gbps} Gbps")
    print(f"  Inter-node: {cluster.inter_node_bandwidth_gbps} Gbps")

    print_header("Model Info")
    print(f"  Layers:     {model_config.num_layers}")
    print(f"  Hidden:     {model_config.hidden_size}")
    print(f"  Heads:      {model_config.num_attention_heads}")
    print(f"  Parameters: ~{model_config.num_parameters() / 1e6:.1f}M")
    print(f"  MoE:        {'Yes' if model_config.use_moe else 'No'}")

    # Get recommendations
    recs = configurator.recommend(cluster, top_k=args.top_k)

    if not recs:
        print("\nNo valid configurations found. Model may be too large for available GPU memory.")
        sys.exit(1)

    print_header(f"Top {len(recs)} Configurations")
    headers = ["Rank", "DP", "TP", "PP", "SP", "Memory (GB)", "Throughput (tok/s)", "Bubble %"]
    rows = [
        [f"#{r.rank}", r.dp, r.tp, r.pp, "Yes" if r.sp else "No",
         f"{r.estimated_memory_gb:.1f}", f"{r.estimated_throughput_tps:,.0f}",
         f"{r.bubble_ratio * 100:.1f}%"]
        for r in recs
    ]
    print_table(headers, rows)

    for r in recs:
        print(f"\n  #{r.rank}: {r.explanation}")

    # Save best config
    if args.output and recs:
        best = recs[0]
        out_config = HybridParallelConfig(
            parallel=ParallelConfig(
                data_parallel_size=best.dp, tensor_parallel_size=best.tp,
                pipeline_parallel_size=best.pp, sequence_parallel=best.sp,
            ),
            model=model_config,
            training=training_config,
        )
        out_config.to_yaml(args.output)
        print(f"\nSaved best configuration to: {args.output}")


if __name__ == "__main__":
    main()

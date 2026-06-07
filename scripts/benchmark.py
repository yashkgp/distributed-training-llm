#!/usr/bin/env python3
"""
Benchmarking script for hybrid parallel training.

Measures:
- Throughput (tokens/second)
- Memory usage per GPU
- Communication overhead
- Scaling efficiency

Ablation configurations:
- DP only (baseline)
- DP + TP
- DP + PP
- DP + TP + PP
- Full hybrid (DP + TP + PP + SP + EP)

Usage:
    # Run single benchmark
    torchrun --nproc_per_node=4 scripts/benchmark.py \\
        --dp 2 --tp 2 --pp 1

    # Run ablation study
    torchrun --nproc_per_node=8 scripts/benchmark.py \\
        --ablation-study

    # Estimate cost for benchmark
    python scripts/benchmark.py --estimate-only
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from hybrid_parallelism.config import HybridParallelConfig, ParallelConfig, ModelConfig, TrainingConfig
from hybrid_parallelism.parallel_state import ParallelState
from hybrid_parallelism.model import create_model
from hybrid_parallelism.trainer import create_optimizer
from hybrid_parallelism.communication import make_grad_reducer


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    config_name: str
    world_size: int
    dp_size: int
    tp_size: int
    pp_size: int
    sequence_parallel: bool
    expert_parallel_size: int

    # Performance metrics
    tokens_per_second: float
    samples_per_second: float
    step_time_ms: float

    # Memory metrics
    memory_allocated_gb: float
    memory_reserved_gb: float
    peak_memory_gb: float

    # Scaling metrics
    scaling_efficiency: float = 1.0

    # Communication metrics
    grad_reduce_strategy: str = "naive"
    gradient_sync_ms: float = 0.0  # mean per-step time spent finalizing DP grad sync

    def __str__(self) -> str:
        return (
            f"{self.config_name}: "
            f"{self.tokens_per_second:.0f} tok/s, "
            f"{self.step_time_ms:.1f} ms/step, "
            f"grad_sync={self.gradient_sync_ms:.1f}ms, "
            f"mem={self.memory_allocated_gb:.2f}GB, "
            f"efficiency={self.scaling_efficiency:.2%}"
        )


def run_benchmark(
    config: HybridParallelConfig,
    num_steps: int = 50,
    warmup_steps: int = 10,
    config_name: str = "benchmark",
) -> BenchmarkResult:
    """
    Run benchmark for a given configuration.

    Args:
        config: Configuration to benchmark.
        num_steps: Number of benchmark steps.
        warmup_steps: Number of warmup steps.
        config_name: Name for this configuration.

    Returns:
        BenchmarkResult with metrics.
    """
    rank = ParallelState.get_global_rank()

    # Create model
    model = create_model(config)
    optimizer = create_optimizer(model, config)

    # Create dummy batch
    device = torch.cuda.current_device()
    batch_size = config.training.global_batch_size // config.parallel.data_parallel_size
    seq_len = config.model.max_seq_length

    dummy_input = torch.randint(
        0, config.model.vocab_size,
        (batch_size, seq_len),
        device=device,
    )
    dummy_labels = torch.randint(
        0, config.model.vocab_size,
        (batch_size, seq_len),
        device=device,
    )

    # Determine autocast dtype
    if config.training.bf16:
        autocast_dtype = torch.bfloat16
    elif config.training.fp16:
        autocast_dtype = torch.float16
    else:
        autocast_dtype = torch.float32

    # Data-parallel gradient reducer (the thing we're benchmarking). The raw
    # loop below otherwise never synchronizes gradients across DP ranks, so we
    # drive the reducer explicitly to make the DP all-reduce cost visible.
    dp_size = config.parallel.data_parallel_size
    grad_reducer = None
    if dp_size > 1 and config.parallel.pipeline_parallel_size == 1:
        grad_reducer = make_grad_reducer(
            strategy=config.training.grad_reduce_strategy,
            model=model,
            dp_group=ParallelState.get_data_parallel_group(),
            dp_size=dp_size,
            bucket_size_mb=config.training.grad_bucket_size_mb,
        )

    def _step():
        """One optimizer step; returns time (s) spent finalizing grad sync."""
        optimizer.zero_grad()
        if grad_reducer is not None:
            grad_reducer.start_step()
            grad_reducer.set_require_sync(True)  # single "micro-batch" per step here
        with torch.cuda.amp.autocast(dtype=autocast_dtype):
            output, loss, aux_loss = model(input_ids=dummy_input, labels=dummy_labels)
            if loss is not None:
                loss.backward()
        sync_s = 0.0
        if grad_reducer is not None:
            # For 'overlapped', the all-reduces were launched during backward;
            # this just waits + scatters, so its measured cost is small. For
            # 'naive'/'bucketed' the whole reduction happens here.
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            grad_reducer.reduce_gradients()
            torch.cuda.synchronize()
            sync_s = time.perf_counter() - t0
        optimizer.step()
        return sync_s

    # Warmup
    model.train()
    for _ in range(warmup_steps):
        _step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Benchmark
    grad_sync_total = 0.0
    start_time = time.perf_counter()

    for _ in range(num_steps):
        grad_sync_total += _step()

    torch.cuda.synchronize()
    end_time = time.perf_counter()

    # Compute metrics
    total_time = end_time - start_time
    step_time_ms = (total_time / num_steps) * 1000

    # Tokens processed (accounting for all DP ranks)
    total_tokens = batch_size * seq_len * num_steps * config.parallel.data_parallel_size
    tokens_per_second = total_tokens / total_time

    samples_per_second = (batch_size * num_steps * config.parallel.data_parallel_size) / total_time

    # Memory metrics
    memory_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
    memory_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
    peak_memory = memory_allocated  # Simplified

    result = BenchmarkResult(
        config_name=config_name,
        world_size=config.parallel.world_size,
        dp_size=config.parallel.data_parallel_size,
        tp_size=config.parallel.tensor_parallel_size,
        pp_size=config.parallel.pipeline_parallel_size,
        sequence_parallel=config.parallel.sequence_parallel,
        expert_parallel_size=config.parallel.expert_parallel_size,
        tokens_per_second=tokens_per_second,
        samples_per_second=samples_per_second,
        step_time_ms=step_time_ms,
        memory_allocated_gb=memory_allocated,
        memory_reserved_gb=memory_reserved,
        peak_memory_gb=peak_memory,
        grad_reduce_strategy=config.training.grad_reduce_strategy,
        gradient_sync_ms=(grad_sync_total / num_steps) * 1000,
    )

    if rank == 0:
        print(f"  {result}")

    return result


def run_ablation_study(
    world_size: int,
    base_batch_size: int = 4,
    seq_len: int = 1024,
    hidden_size: int = 512,
    num_layers: int = 12,
    num_steps: int = 30,
) -> Dict[str, BenchmarkResult]:
    """
    Run benchmarks for different parallelism configurations.

    Tests various combinations to show effectiveness of each strategy.

    Args:
        world_size: Total number of GPUs available.
        base_batch_size: Batch size per GPU.
        seq_len: Sequence length.
        hidden_size: Model hidden size.
        num_layers: Number of transformer layers.
        num_steps: Benchmark steps per config.

    Returns:
        Dictionary of configuration name -> BenchmarkResult
    """
    results = {}
    rank = ParallelState.get_global_rank()

    # Define configurations based on world size
    configs = {}

    if world_size >= 8:
        configs = {
            "dp_only": ParallelConfig(
                data_parallel_size=8,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            "dp_tp": ParallelConfig(
                data_parallel_size=4,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
            "dp_pp": ParallelConfig(
                data_parallel_size=4,
                tensor_parallel_size=1,
                pipeline_parallel_size=2,
            ),
            "dp_tp_pp": ParallelConfig(
                data_parallel_size=2,
                tensor_parallel_size=2,
                pipeline_parallel_size=2,
            ),
            "dp_tp_sp": ParallelConfig(
                data_parallel_size=4,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                sequence_parallel=True,
            ),
        }
    elif world_size >= 4:
        configs = {
            "dp_only": ParallelConfig(
                data_parallel_size=4,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            "dp_tp": ParallelConfig(
                data_parallel_size=2,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
            "dp_pp": ParallelConfig(
                data_parallel_size=2,
                tensor_parallel_size=1,
                pipeline_parallel_size=2,
            ),
            "dp_tp_sp": ParallelConfig(
                data_parallel_size=2,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                sequence_parallel=True,
            ),
        }
    elif world_size >= 2:
        configs = {
            "dp_only": ParallelConfig(
                data_parallel_size=2,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
            ),
            "tp_only": ParallelConfig(
                data_parallel_size=1,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
            ),
        }

    if rank == 0:
        print(f"\nRunning ablation study with {world_size} GPUs")
        print(f"Model: {num_layers}L, {hidden_size}H, seq_len={seq_len}")
        print("=" * 60)

    # Run each configuration
    baseline_throughput = None

    for name, parallel_config in configs.items():
        if rank == 0:
            print(f"\n{name}:")
            print(f"  DP={parallel_config.data_parallel_size}, "
                  f"TP={parallel_config.tensor_parallel_size}, "
                  f"PP={parallel_config.pipeline_parallel_size}, "
                  f"SP={parallel_config.sequence_parallel}")

        # Create model config
        model_config = ModelConfig(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_attention_heads=hidden_size // 64,  # 64 head dim
            vocab_size=32000,
            max_seq_length=seq_len,
            ffn_hidden_size=hidden_size * 4,
        )

        training_config = TrainingConfig(
            global_batch_size=base_batch_size * parallel_config.data_parallel_size,
            micro_batch_size=base_batch_size,
            bf16=True,
        )

        config = HybridParallelConfig(
            parallel=parallel_config,
            model=model_config,
            training=training_config,
        )

        # Need to reinitialize ParallelState for each config
        # (In practice, you'd run separate processes)
        # For now, skip configs that don't match current world size
        if parallel_config.world_size != world_size:
            if rank == 0:
                print(f"  Skipping (requires {parallel_config.world_size} GPUs)")
            continue

        try:
            result = run_benchmark(config, num_steps, config_name=name)

            if baseline_throughput is None:
                baseline_throughput = result.tokens_per_second

            result.scaling_efficiency = result.tokens_per_second / baseline_throughput
            results[name] = result

        except Exception as e:
            if rank == 0:
                print(f"  Error: {e}")

    # Print summary
    if rank == 0:
        print("\n" + "=" * 60)
        print("Ablation Study Summary")
        print("=" * 60)

        print(f"\n{'Config':<15} {'Tok/s':>10} {'Step(ms)':>10} {'Mem(GB)':>10} {'Efficiency':>12}")
        print("-" * 60)

        for name, result in results.items():
            print(f"{name:<15} {result.tokens_per_second:>10.0f} "
                  f"{result.step_time_ms:>10.1f} "
                  f"{result.memory_allocated_gb:>10.2f} "
                  f"{result.scaling_efficiency:>11.2%}")

    return results


def run_grad_reduce_ablation(
    parallel_config: ParallelConfig,
    base_batch_size: int = 4,
    seq_len: int = 1024,
    hidden_size: int = 512,
    num_layers: int = 12,
    num_steps: int = 30,
) -> Dict[str, BenchmarkResult]:
    """Compare naive vs bucketed vs overlapped DP gradient reduction.

    Runs the *same* parallel config three times, varying only
    ``grad_reduce_strategy``, so the difference in ``gradient_sync_ms`` and
    ``step_time_ms`` is attributable to the communication protocol alone.

    Requires DP>1, PP=1 (the path where the reducer is active).
    """
    rank = ParallelState.get_global_rank()
    results: Dict[str, BenchmarkResult] = {}

    if parallel_config.data_parallel_size <= 1 or parallel_config.pipeline_parallel_size > 1:
        if rank == 0:
            print("grad-reduce ablation needs data_parallel_size>1 and "
                  "pipeline_parallel_size==1; nothing to compare.")
        return results

    if rank == 0:
        print(f"\nGradient-reduction ablation (DP={parallel_config.data_parallel_size}, "
              f"TP={parallel_config.tensor_parallel_size})")
        print("=" * 60)

    for strategy in ("naive", "bucketed", "overlapped"):
        model_config = ModelConfig(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_attention_heads=hidden_size // 64,
            vocab_size=32000,
            max_seq_length=seq_len,
            ffn_hidden_size=hidden_size * 4,
        )
        training_config = TrainingConfig(
            global_batch_size=base_batch_size * parallel_config.data_parallel_size,
            micro_batch_size=base_batch_size,
            bf16=True,
            grad_reduce_strategy=strategy,
        )
        config = HybridParallelConfig(
            parallel=parallel_config,
            model=model_config,
            training=training_config,
        )
        if rank == 0:
            print(f"\n{strategy}:")
        try:
            results[strategy] = run_benchmark(config, num_steps, config_name=strategy)
        except Exception as e:  # pragma: no cover - GPU-only path
            if rank == 0:
                print(f"  Error: {e}")

    if rank == 0 and results:
        print("\n" + "=" * 60)
        print("Gradient-Reduction Ablation Summary")
        print("=" * 60)
        print(f"\n{'Strategy':<12} {'Tok/s':>10} {'Step(ms)':>10} {'GradSync(ms)':>14}")
        print("-" * 60)
        for name, result in results.items():
            print(f"{name:<12} {result.tokens_per_second:>10.0f} "
                  f"{result.step_time_ms:>10.1f} {result.gradient_sync_ms:>14.2f}")
        print("\nExpect grad-sync time to fall: naive >= bucketed >= overlapped.")

    return results


def print_memory_breakdown(model, config):
    """Print detailed memory breakdown."""
    rank = ParallelState.get_global_rank()
    if rank != 0:
        return

    # Parameter memory
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_gb = param_bytes / (1024 ** 3)

    # Gradient memory (same as params)
    grad_gb = param_gb

    # Optimizer state (AdamW: 2 momentum buffers)
    optim_gb = param_gb * 2

    # Activation memory (estimate)
    batch = config.training.global_batch_size // config.parallel.data_parallel_size
    seq = config.model.max_seq_length
    hidden = config.model.hidden_size
    layers = config.model.num_layers // config.parallel.pipeline_parallel_size

    # Rough estimate: 2 activations per layer (input and output)
    activation_bytes = 2 * layers * batch * seq * hidden * 2  # FP16
    activation_gb = activation_bytes / (1024 ** 3)

    # Sequence parallel reduction
    if config.parallel.sequence_parallel:
        activation_gb /= config.parallel.tensor_parallel_size

    print("\nMemory Breakdown (estimated):")
    print(f"  Parameters:  {param_gb:.2f} GB")
    print(f"  Gradients:   {grad_gb:.2f} GB")
    print(f"  Optimizer:   {optim_gb:.2f} GB")
    print(f"  Activations: {activation_gb:.2f} GB")
    print(f"  Total:       {param_gb + grad_gb + optim_gb + activation_gb:.2f} GB")


def main():
    parser = argparse.ArgumentParser(description="Benchmark hybrid parallelism")

    parser.add_argument("--dp", type=int, default=None)
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--pp", type=int, default=None)
    parser.add_argument("--sp", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--ablation-study", action="store_true")
    parser.add_argument("--grad-reduce-ablation", action="store_true",
                        help="compare naive/bucketed/overlapped DP gradient reduction")
    parser.add_argument("--grad-reduce-strategy", default="naive",
                        choices=("naive", "bucketed", "overlapped"),
                        help="strategy for single-run benchmark")
    parser.add_argument("--estimate-only", action="store_true")

    args = parser.parse_args()

    if args.estimate_only:
        # Just print estimates without running
        from scripts.launch_aws import estimate_cost
        print("Cost estimates for benchmark runs:")
        for instance in ["g5.xlarge", "p3.2xlarge", "p3.8xlarge"]:
            cost = estimate_cost(instance, 4, 1.0, use_spot=True)
            print(f"  {instance}: ${cost['total_estimated_cost']:.2f}/hr")
        return

    # Initialize distributed
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if args.dp is None:
        args.dp = world_size
    if args.tp is None:
        args.tp = 1
    if args.pp is None:
        args.pp = 1

    # Initialize parallel state
    ParallelState.initialize(
        tensor_parallel_size=args.tp,
        pipeline_parallel_size=args.pp,
        data_parallel_size=args.dp,
    )

    rank = ParallelState.get_global_rank()

    if args.ablation_study:
        results = run_ablation_study(
            world_size=world_size,
            base_batch_size=args.batch_size,
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_steps=args.num_steps,
        )
    elif args.grad_reduce_ablation:
        parallel_config = ParallelConfig(
            data_parallel_size=args.dp,
            tensor_parallel_size=args.tp,
            pipeline_parallel_size=args.pp,
            sequence_parallel=args.sp,
        )
        run_grad_reduce_ablation(
            parallel_config=parallel_config,
            base_batch_size=args.batch_size,
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_steps=args.num_steps,
        )
    else:
        # Single configuration benchmark
        parallel_config = ParallelConfig(
            data_parallel_size=args.dp,
            tensor_parallel_size=args.tp,
            pipeline_parallel_size=args.pp,
            sequence_parallel=args.sp,
        )

        model_config = ModelConfig(
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_attention_heads=args.hidden_size // 64,
            vocab_size=32000,
            max_seq_length=args.seq_len,
            ffn_hidden_size=args.hidden_size * 4,
        )

        training_config = TrainingConfig(
            global_batch_size=args.batch_size * args.dp,
            micro_batch_size=args.batch_size,
            bf16=True,
            grad_reduce_strategy=args.grad_reduce_strategy,
        )

        config = HybridParallelConfig(
            parallel=parallel_config,
            model=model_config,
            training=training_config,
        )

        if rank == 0:
            print(config)
            print()

        result = run_benchmark(
            config,
            num_steps=args.num_steps,
            warmup_steps=args.warmup_steps,
            config_name="single_run",
        )

        if rank == 0:
            print("\n" + "=" * 60)
            print("Benchmark Complete")
            print("=" * 60)
            print(f"\nResults:")
            print(f"  Throughput: {result.tokens_per_second:.0f} tokens/sec")
            print(f"  Step time:  {result.step_time_ms:.1f} ms")
            print(f"  Memory:     {result.memory_allocated_gb:.2f} GB allocated")

    # Cleanup
    ParallelState.destroy()


if __name__ == "__main__":
    main()

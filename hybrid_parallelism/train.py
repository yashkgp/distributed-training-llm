#!/usr/bin/env python3
"""
Main training script for hybrid parallel transformer.

Usage:
    # Single GPU
    python train.py --config configs/dev_4gpu.yaml

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 train.py --config configs/dev_4gpu.yaml

    # Multi-node
    torchrun --nnodes=2 --nproc_per_node=4 \\
        --rdzv_id=training --rdzv_backend=c10d \\
        --rdzv_endpoint=$MASTER_ADDR:29500 \\
        train.py --config configs/hybrid_8gpu.yaml
"""

import argparse
import os
import time
from typing import Optional

import torch

from config import HybridParallelConfig
from parallel_state import ParallelState
from model import create_model
from data import create_dataloader, DummyDataset
from trainer import HybridParallelTrainer, create_optimizer, create_lr_scheduler


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Hybrid Parallel LLM Training")

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file",
    )

    # Override config values
    parser.add_argument("--dp", type=int, default=None, help="Data parallel size")
    parser.add_argument("--tp", type=int, default=None, help="Tensor parallel size")
    parser.add_argument("--pp", type=int, default=None, help="Pipeline parallel size")
    parser.add_argument("--ep", type=int, default=None, help="Expert parallel size")
    parser.add_argument("--sp", action="store_true", help="Enable sequence parallelism")
    parser.add_argument("--micro-batches", type=int, default=None, help="Num micro batches")
    parser.add_argument("--batch-size", type=int, default=None, help="Global batch size")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length")
    parser.add_argument("--num-layers", type=int, default=None, help="Number of layers")
    parser.add_argument("--hidden-size", type=int, default=None, help="Hidden size")
    parser.add_argument("--max-steps", type=int, default=None, help="Max training steps")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--use-moe", action="store_true", help="Use MoE layers")
    parser.add_argument("--num-experts", type=int, default=None, help="Number of experts")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--wandb", type=str, default=None, help="Wandb project name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Profiling arguments
    parser.add_argument("--profile", action="store_true", help="Enable GPU profiling")
    parser.add_argument("--no-profile", action="store_true", help="Disable GPU profiling")
    parser.add_argument("--profile-gpu-interval", type=float, default=100.0,
                       help="GPU sampling interval in ms")
    parser.add_argument("--profile-export-format", type=str, default="json",
                       choices=["json", "tensorboard"], help="Profiling export format")
    parser.add_argument("--profile-summary-every", type=int, default=0,
                       help="Print profiling summary every N steps (0=disabled)")

    return parser.parse_args()


def setup_config(args) -> HybridParallelConfig:
    """Create configuration from args and/or config file."""
    if args.config:
        config = HybridParallelConfig.from_yaml(args.config)
    else:
        config = HybridParallelConfig()

    # Override with command line args
    if args.dp is not None:
        config.parallel.data_parallel_size = args.dp
    if args.tp is not None:
        config.parallel.tensor_parallel_size = args.tp
    if args.pp is not None:
        config.parallel.pipeline_parallel_size = args.pp
    if args.ep is not None:
        config.parallel.expert_parallel_size = args.ep
    if args.sp:
        config.parallel.sequence_parallel = True
    if args.micro_batches is not None:
        config.parallel.num_micro_batches = args.micro_batches
    if args.batch_size is not None:
        config.training.global_batch_size = args.batch_size
    if args.seq_len is not None:
        config.model.max_seq_length = args.seq_len
    if args.num_layers is not None:
        config.model.num_layers = args.num_layers
    if args.hidden_size is not None:
        config.model.hidden_size = args.hidden_size
        config.model.ffn_hidden_size = args.hidden_size * 4
    if args.max_steps is not None:
        config.training.max_steps = args.max_steps
    if args.lr is not None:
        config.training.learning_rate = args.lr
    if args.use_moe:
        config.model.use_moe = True
    if args.num_experts is not None:
        config.parallel.num_experts = args.num_experts
    if args.checkpoint_dir:
        config.output_dir = args.checkpoint_dir
    if args.wandb:
        config.wandb_project = args.wandb

    config.training.seed = args.seed

    # Profiling configuration
    if args.profile:
        config.profiling.enabled = True
    if args.no_profile:
        config.profiling.enabled = False
    if args.profile_gpu_interval:
        config.profiling.gpu_sample_interval_ms = args.profile_gpu_interval
    if args.profile_export_format:
        config.profiling.export_format = args.profile_export_format

    return config


def setup_distributed(config: HybridParallelConfig):
    """Initialize distributed environment and parallel state."""
    # Initialize ParallelState (handles torch.distributed initialization)
    ParallelState.initialize(
        tensor_parallel_size=config.parallel.tensor_parallel_size,
        pipeline_parallel_size=config.parallel.pipeline_parallel_size,
        data_parallel_size=config.parallel.data_parallel_size,
        expert_parallel_size=config.parallel.expert_parallel_size,
    )

    # Set random seeds for reproducibility
    seed = config.training.seed
    torch.manual_seed(seed + ParallelState.get_global_rank())
    torch.cuda.manual_seed(seed + ParallelState.get_global_rank())

    if ParallelState.get_global_rank() == 0:
        print(config)


def train(
    config: HybridParallelConfig,
    resume_path: Optional[str] = None,
    profile_summary_every: int = 0,
):
    """
    Main training loop.

    Args:
        config: Training configuration.
        resume_path: Optional path to resume from checkpoint.
        profile_summary_every: Print profiling summary every N steps (0=disabled).
    """
    rank = ParallelState.get_global_rank()

    # Create model
    if rank == 0:
        print("Creating model...")
    model = create_model(config)

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    lr_scheduler = create_lr_scheduler(optimizer, config)

    # Create trainer
    trainer = HybridParallelTrainer(
        config=config,
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
    )

    # Resume from checkpoint if specified
    if resume_path:
        trainer.load_checkpoint(resume_path)
        if rank == 0:
            print(f"Resumed from step {trainer.global_step}")

    # Create data loader
    if rank == 0:
        print("Creating data loader...")
    dataset = DummyDataset(
        num_samples=config.training.max_steps * config.training.global_batch_size * 2,
        seq_length=config.model.max_seq_length,
        vocab_size=config.model.vocab_size,
    )
    dataloader = create_dataloader(config, dataset)

    # Initialize wandb if configured
    if config.wandb_project and rank == 0:
        try:
            import wandb
            wandb.init(
                project=config.wandb_project,
                name=config.run_name,
                config={
                    "parallel": config.parallel.__dict__,
                    "model": config.model.__dict__,
                    "training": config.training.__dict__,
                },
            )
        except ImportError:
            print("wandb not installed, skipping logging")

    # Training loop
    if rank == 0:
        print(f"Starting training for {config.training.max_steps} steps...")

    start_time = time.time()
    step_times = []

    data_iter = iter(dataloader)

    while trainer.global_step < config.training.max_steps:
        # Get next batch
        try:
            batch = next(data_iter)
        except StopIteration:
            trainer.epoch += 1
            dataloader.set_epoch(trainer.epoch)
            data_iter = iter(dataloader)
            batch = next(data_iter)

        # Training step
        step_start = time.time()
        metrics = trainer.train_step(batch)
        step_time = time.time() - step_start
        step_times.append(step_time)

        # Logging
        if trainer.global_step % config.training.log_every_n_steps == 0:
            # Compute throughput
            avg_step_time = sum(step_times[-10:]) / len(step_times[-10:])
            tokens_per_sec = (
                config.training.global_batch_size *
                config.model.max_seq_length /
                avg_step_time
            )

            if rank == 0:
                log_str = (
                    f"Step {trainer.global_step}: "
                    f"loss={metrics['loss']:.4f}, "
                    f"lr={metrics['learning_rate']:.2e}, "
                    f"grad_norm={metrics['grad_norm']:.2f}, "
                    f"tokens/s={tokens_per_sec:.0f}, "
                    f"step_time={avg_step_time:.2f}s"
                )

                if "aux_loss" in metrics:
                    log_str += f", aux_loss={metrics['aux_loss']:.4f}"

                # Add profiling metrics to log string
                if "gpu_0_util" in metrics:
                    log_str += f", gpu_util={metrics['gpu_0_util']:.0f}%"
                if "bubble_ratio_pct" in metrics:
                    log_str += f", bubble={metrics['bubble_ratio_pct']:.1f}%"

                print(log_str)

                # Wandb logging
                if config.wandb_project:
                    try:
                        import wandb
                        wandb.log({
                            "loss": metrics["loss"],
                            "learning_rate": metrics["learning_rate"],
                            "grad_norm": metrics["grad_norm"],
                            "tokens_per_sec": tokens_per_sec,
                            "step_time": avg_step_time,
                            **({k: v for k, v in metrics.items() if k not in ["loss", "learning_rate", "grad_norm"]}),
                        }, step=trainer.global_step)
                    except ImportError:
                        pass

        # Checkpointing
        if (
            config.training.checkpoint_every_n_steps > 0 and
            trainer.global_step % config.training.checkpoint_every_n_steps == 0
        ):
            checkpoint_path = os.path.join(
                config.output_dir,
                f"checkpoint_step{trainer.global_step}.pt",
            )
            trainer.save_checkpoint(checkpoint_path)

        # Periodic profiling summary
        if (
            profile_summary_every > 0 and
            trainer.global_step % profile_summary_every == 0 and
            config.profiling.enabled
        ):
            trainer.print_profiling_summary()

    # Final checkpoint
    final_path = os.path.join(config.output_dir, "checkpoint_final.pt")
    trainer.save_checkpoint(final_path)

    # Training complete
    total_time = time.time() - start_time

    if rank == 0:
        print(f"\nTraining complete!")
        print(f"  Total steps: {trainer.global_step}")
        print(f"  Total tokens: {trainer.tokens_seen:,}")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Average tokens/s: {trainer.tokens_seen / total_time:.0f}")

    # Export and print profiling results
    if config.profiling.enabled:
        trainer.print_profiling_summary()
        if config.profiling.export_on_completion:
            trainer.export_profiling_results(format=config.profiling.export_format)

    # Shutdown profiler
    trainer.shutdown_profiler()

    # Cleanup
    ParallelState.destroy()


def main():
    """Main entry point."""
    args = parse_args()
    config = setup_config(args)
    setup_distributed(config)
    train(
        config,
        resume_path=args.resume,
        profile_summary_every=args.profile_summary_every,
    )


if __name__ == "__main__":
    main()

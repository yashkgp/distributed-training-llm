"""
Hybrid parallel training loop.

This module implements the main training loop with support for:
- Gradient all-reduce across data parallel groups
- Pipeline scheduling (GPipe or 1F1B)
- Mixed precision training (BF16/FP16)
- Gradient clipping across all parallel dimensions
- Checkpointing with proper distributed state handling
- Learning rate scheduling
- Comprehensive GPU profiling and performance monitoring

Training Flow:
    1. Split batch into micro-batches for pipeline
    2. Execute pipeline schedule (forward/backward)
    3. All-reduce gradients across DP groups
    4. Clip gradients (considering TP partitioning)
    5. Optimizer step
    6. Learning rate schedule step
"""

from typing import Optional, Dict, Any, Tuple
import os
import time
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .config import HybridParallelConfig
from .model import HybridParallelTransformer
from .parallel_state import ParallelState
from .pipeline.schedule import get_pipeline_schedule, PipelineSchedule
from .pipeline.stage import PipelineStage
from .data import split_batch_for_pipeline
from .profiling import ProfilerManager
from .profiling.manager import ProfilerConfig
from .profiling.communication import CommOperation, CommContext
from .communication import make_grad_reducer


class HybridParallelTrainer:
    """
    Training loop for hybrid parallel training.

    Orchestrates all parallelism strategies during training:
    - Data parallelism: gradient synchronization
    - Tensor parallelism: handled by parallel layers
    - Pipeline parallelism: micro-batch scheduling
    - Sequence parallelism: handled by model
    - Expert parallelism: handled by MoE layers

    Args:
        config: Hybrid parallel configuration.
        model: The hybrid parallel transformer model.
        optimizer: PyTorch optimizer.
        lr_scheduler: Learning rate scheduler.
    """

    def __init__(
        self,
        config: HybridParallelConfig,
        model: HybridParallelTransformer,
        optimizer: Optimizer,
        lr_scheduler: Optional[LambdaLR] = None,
    ):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        # Get parallel info
        self.dp_size = config.parallel.data_parallel_size
        self.tp_size = config.parallel.tensor_parallel_size
        self.pp_size = config.parallel.pipeline_parallel_size
        self.num_micro_batches = config.parallel.num_micro_batches

        # Mixed precision setup
        if config.training.bf16:
            self.autocast_dtype = torch.bfloat16
            self.scaler = None  # BF16 doesn't need loss scaling
        elif config.training.fp16:
            self.autocast_dtype = torch.float16
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.autocast_dtype = torch.float32
            self.scaler = None

        # Pipeline schedule (if using PP)
        self.pipeline_schedule = None
        if self.pp_size > 1:
            # Create pipeline stage wrapper
            self.pipeline_stage = PipelineStage(
                module=model,
                stage_id=ParallelState.get_pipeline_parallel_rank(),
                num_stages=self.pp_size,
            )

            # Create schedule
            self.pipeline_schedule = get_pipeline_schedule(
                schedule_type=config.parallel.pipeline_schedule,
                num_micro_batches=self.num_micro_batches,
                stage=self.pipeline_stage,
                loss_fn=self._compute_loss if model.is_last_stage else None,
            )

        # Data-parallel gradient reducer (naive / bucketed / overlapped).
        # Only built when there is actually DP work to do and we are on the
        # non-pipeline path; otherwise the legacy per-parameter all-reduce in
        # _allreduce_gradients() is used unchanged. See
        # hybrid_parallelism/communication/grad_overlap.py for the lesson.
        self.grad_reducer = None
        if self.dp_size > 1 and self.pp_size == 1:
            self.grad_reducer = make_grad_reducer(
                strategy=config.training.grad_reduce_strategy,
                model=self.model,
                dp_group=ParallelState.get_data_parallel_group(),
                dp_size=self.dp_size,
                bucket_size_mb=config.training.grad_bucket_size_mb,
            )

        # Training state
        self.global_step = 0
        self.tokens_seen = 0
        self.epoch = 0

        # Metrics tracking
        self.metrics_history = []

        # Initialize profiler
        self.profiler = ProfilerManager.get_instance()
        if config.profiling.enabled:
            profiler_config = ProfilerConfig(
                enabled=config.profiling.enabled,
                gpu_metrics_enabled=config.profiling.gpu_metrics_enabled,
                gpu_sample_interval_ms=config.profiling.gpu_sample_interval_ms,
                communication_enabled=config.profiling.communication_enabled,
                pipeline_enabled=config.profiling.pipeline_enabled,
                training_enabled=config.profiling.training_enabled,
                use_cuda_events=config.profiling.use_cuda_events,
                auto_export=config.profiling.export_on_completion,
                export_format=config.profiling.export_format,
                export_path=os.path.join(config.output_dir, config.profiling.export_path),
            )
            self.profiler.initialize(
                config=profiler_config,
                rank=ParallelState.get_global_rank(),
                world_size=config.parallel.world_size,
                num_stages=self.pp_size,
                stage_id=ParallelState.get_pipeline_parallel_rank() if self.pp_size > 1 else 0,
                num_micro_batches=self.num_micro_batches,
                pipeline_schedule=config.parallel.pipeline_schedule,
            )

    def _compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute language modeling loss."""
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        Execute single training step.

        Handles:
        - Micro-batch splitting for pipeline
        - Pipeline schedule execution
        - DP gradient all-reduce
        - Gradient clipping
        - Optimizer step

        Args:
            batch: Dictionary with 'input_ids' and 'labels' tensors.

        Returns:
            Dictionary of metrics (loss, lr, etc.)
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Move batch to device
        device = torch.cuda.current_device()
        batch = {k: v.to(device) for k, v in batch.items()}

        input_ids = batch["input_ids"]
        labels = batch["labels"]

        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)

        # Start profiling step
        self.profiler.start_step(
            step=self.global_step,
            batch_size=batch_size,
            seq_length=seq_len,
        )

        # Split into micro-batches
        micro_batches = split_batch_for_pipeline(batch, self.num_micro_batches)

        # Execute training based on parallelism config
        if self.pp_size > 1:
            total_loss, aux_loss = self._pipeline_train_step(micro_batches)
        else:
            total_loss, aux_loss = self._simple_train_step(micro_batches)

        # All-reduce gradients across DP groups (with profiling)
        with self.profiler.track_gradient_sync(dp_size=self.dp_size):
            self._allreduce_gradients()

        # Clip gradients (with proper TP handling and profiling)
        with self.profiler.track_gradient_clip():
            grad_norm = self._clip_gradients()

        # Optimizer step (with profiling)
        with self.profiler.track_optimizer():
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

        # LR scheduler step
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        # Update tracking
        self.global_step += 1
        self.tokens_seen += batch_size * seq_len * self.dp_size

        # Compute metrics
        loss_value = total_loss.item() if total_loss is not None else 0.0
        metrics = {
            "loss": loss_value,
            "grad_norm": grad_norm,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "tokens_seen": self.tokens_seen,
        }

        if aux_loss is not None and aux_loss > 0:
            metrics["aux_loss"] = aux_loss.item()

        # End profiling step and collect profiler metrics
        profiler_metrics = self.profiler.end_step(
            loss=loss_value,
            aux_loss=aux_loss.item() if aux_loss is not None else 0.0,
            learning_rate=self.optimizer.param_groups[0]["lr"],
            gradient_norm=grad_norm,
            tokens_seen=self.tokens_seen,
        )

        # Add profiler metrics to output
        if profiler_metrics:
            if "timing" in profiler_metrics:
                metrics["step_time_ms"] = profiler_metrics["timing"].get("total_time_ms", 0)
            if "pipeline" in profiler_metrics:
                metrics["bubble_ratio_pct"] = profiler_metrics["pipeline"].get("bubble_ratio_pct", 0)
            for key, value in profiler_metrics.items():
                if key.startswith("gpu_"):
                    if isinstance(value, dict):
                        metrics[f"{key}_util"] = value.get("utilization_pct", 0)
                        metrics[f"{key}_mem_gb"] = value.get("memory_used_gb", 0)

        return metrics

    def _simple_train_step(
        self,
        micro_batches: list,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Training step without pipeline parallelism.

        Processes micro-batches with gradient accumulation.
        """
        total_loss = torch.tensor(0.0, device=torch.cuda.current_device())
        total_aux_loss = torch.tensor(0.0, device=torch.cuda.current_device())

        # Reset the gradient reducer's per-step state before this step's backward
        # passes begin (no-op for the synchronous strategies).
        if self.grad_reducer is not None:
            self.grad_reducer.start_step()

        num_micro_batches = len(micro_batches)
        for micro_batch_id, micro_batch in enumerate(micro_batches):
            input_ids = micro_batch["input_ids"]
            labels = micro_batch["labels"]

            # Only sync gradients on the final micro-batch: earlier micro-batches
            # just accumulate into .grad (the equivalent of DDP's no_sync()). The
            # overlapped reducer uses this to avoid reducing partial gradients.
            if self.grad_reducer is not None:
                self.grad_reducer.set_require_sync(micro_batch_id == num_micro_batches - 1)

            # Forward with mixed precision (with profiling)
            with self.profiler.track_forward(micro_batch_id=micro_batch_id):
                with torch.cuda.amp.autocast(dtype=self.autocast_dtype):
                    output, loss, aux_loss = self.model(
                        input_ids=input_ids,
                        labels=labels,
                    )

                    if aux_loss is not None:
                        loss = loss + self.config.training.moe_aux_loss_coef * aux_loss
                        total_aux_loss = total_aux_loss + aux_loss

            # Backward (with profiling)
            scaled_loss = loss / self.num_micro_batches

            with self.profiler.track_backward(micro_batch_id=micro_batch_id):
                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            total_loss = total_loss + loss.detach()

        return total_loss / self.num_micro_batches, total_aux_loss

    def _pipeline_train_step(
        self,
        micro_batches: list,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Training step with pipeline parallelism.

        Uses pipeline schedule to coordinate forward/backward passes.
        """
        # Prepare inputs for first stage
        if ParallelState.is_pipeline_first_stage():
            inputs = [mb["input_ids"] for mb in micro_batches]
        else:
            inputs = None

        # Prepare labels for last stage
        if ParallelState.is_pipeline_last_stage():
            labels = [mb["labels"] for mb in micro_batches]
        else:
            labels = None

        # Determine tensor shape for P2P communication
        sample_shape = micro_batches[0]["input_ids"].shape
        tensor_shape = (
            sample_shape[0],  # micro batch size
            sample_shape[1],  # seq len
            self.config.model.hidden_size,
        )

        # Run pipeline schedule
        with torch.cuda.amp.autocast(dtype=self.autocast_dtype):
            outputs, total_loss = self.pipeline_schedule.run(
                micro_batches=inputs,
                labels=labels,
                tensor_shape=tensor_shape,
            )

        # Aux loss tracking would need to be gathered from all stages
        aux_loss = None

        return total_loss / self.num_micro_batches, aux_loss

    def _allreduce_gradients(self):
        """
        All-reduce gradients across data parallel group.

        Only reduces across DP dimension - TP/PP dimensions are handled
        by their respective communication patterns.

        When a gradient reducer is configured (the non-pipeline path), this
        delegates to it: for 'overlapped' most of the all-reduce already ran
        asynchronously during backward and this just waits + scatters; for
        'naive'/'bucketed' it performs the reduction here. Otherwise the legacy
        per-parameter all-reduce below runs unchanged.
        """
        if self.dp_size <= 1:
            return

        if self.grad_reducer is not None:
            self.grad_reducer.reduce_gradients()
            return

        # Legacy fallback (used under pipeline parallelism): one collective per parameter.
        dp_group = ParallelState.get_data_parallel_group()

        for param in self.model.parameters():
            if param.grad is not None:
                # All-reduce gradient
                dist.all_reduce(param.grad, group=dp_group)
                # Average by DP size
                param.grad.div_(self.dp_size)

    def _clip_gradients(self) -> float:
        """
        Clip gradients with proper handling of tensor parallelism.

        For TP, parameters are partitioned across ranks, so we need to
        compute the global gradient norm by all-reducing local norms.

        Returns:
            Total gradient norm (before clipping).
        """
        max_norm = self.config.training.gradient_clipping
        if max_norm <= 0:
            return 0.0

        # Unscale gradients if using FP16
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        # Compute local gradient norm squared
        local_norm_sq = 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                local_norm_sq += param.grad.data.norm(2).item() ** 2

        # All-reduce norm across TP group (parameters are partitioned)
        if self.tp_size > 1:
            tp_group = ParallelState.get_tensor_parallel_group()
            total_norm_sq = torch.tensor([local_norm_sq], device="cuda")
            dist.all_reduce(total_norm_sq, group=tp_group)
            total_norm = total_norm_sq.item() ** 0.5
        else:
            total_norm = local_norm_sq ** 0.5

        # Clip
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)

        return total_norm

    def save_checkpoint(self, path: str):
        """
        Save checkpoint with proper distributed state handling.

        Only one DP rank saves (rank 0). TP/PP ranks save their
        respective partitions.

        Args:
            path: Path to save checkpoint.
        """
        # Only DP rank 0 saves
        if ParallelState.get_data_parallel_rank() != 0:
            return

        # Add rank suffix for TP/PP
        tp_rank = ParallelState.get_tensor_parallel_rank()
        pp_rank = ParallelState.get_pipeline_parallel_rank()

        if self.tp_size > 1 or self.pp_size > 1:
            base, ext = os.path.splitext(path)
            path = f"{base}_tp{tp_rank}_pp{pp_rank}{ext}"

        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "tokens_seen": self.tokens_seen,
            "epoch": self.epoch,
            "config": self.config,
        }

        if self.lr_scheduler is not None:
            state["scheduler"] = self.lr_scheduler.state_dict()

        if self.scaler is not None:
            state["scaler"] = self.scaler.state_dict()

        # Save to local path or S3
        if path.startswith("s3://"):
            self._save_to_s3(state, path)
        else:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(state, path)

        if ParallelState.get_global_rank() == 0:
            print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """
        Load checkpoint with proper distributed state handling.

        Args:
            path: Path to load checkpoint from.
        """
        # Get correct path for this rank
        tp_rank = ParallelState.get_tensor_parallel_rank()
        pp_rank = ParallelState.get_pipeline_parallel_rank()

        if self.tp_size > 1 or self.pp_size > 1:
            base, ext = os.path.splitext(path)
            path = f"{base}_tp{tp_rank}_pp{pp_rank}{ext}"

        # Load from local path or S3
        if path.startswith("s3://"):
            state = self._load_from_s3(path)
        else:
            state = torch.load(path, map_location="cuda")

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step = state["global_step"]
        self.tokens_seen = state["tokens_seen"]
        self.epoch = state.get("epoch", 0)

        if self.lr_scheduler is not None and "scheduler" in state:
            self.lr_scheduler.load_state_dict(state["scheduler"])

        if self.scaler is not None and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])

        if ParallelState.get_global_rank() == 0:
            print(f"Loaded checkpoint from {path}")

    def _save_to_s3(self, state: dict, path: str):
        """Save checkpoint to S3."""
        import io
        import boto3

        buffer = io.BytesIO()
        torch.save(state, buffer)
        buffer.seek(0)

        # Parse S3 path
        parts = path.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else "checkpoint.pt"

        s3 = boto3.client("s3")
        s3.upload_fileobj(buffer, bucket, key)

    def _load_from_s3(self, path: str) -> dict:
        """Load checkpoint from S3."""
        import io
        import boto3

        # Parse S3 path
        parts = path.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else "checkpoint.pt"

        s3 = boto3.client("s3")
        buffer = io.BytesIO()
        s3.download_fileobj(bucket, key, buffer)
        buffer.seek(0)

        return torch.load(buffer, map_location="cuda")

    def get_profiling_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive profiling summary.

        Returns:
            Dictionary with GPU metrics, communication stats,
            pipeline analysis, and training performance.
        """
        return {
            "gpu_metrics": self.profiler.get_gpu_summary(),
            "communication": self.profiler.get_communication_summary(),
            "pipeline": self.profiler.get_pipeline_summary(),
            "training": self.profiler.get_training_summary(),
            "throughput": self.profiler.get_throughput(),
        }

    def export_profiling_results(self, path: Optional[str] = None, format: str = "json"):
        """
        Export profiling results to file.

        Args:
            path: Output path. If None, uses config output_dir.
            format: Export format ('json' or 'tensorboard').
        """
        if path is None:
            path = os.path.join(
                self.config.output_dir,
                self.config.profiling.export_path,
                f"profiling_step_{self.global_step}"
            )
        self.profiler.export(path, format=format)

    def print_profiling_summary(self):
        """Print a formatted profiling summary to console."""
        if ParallelState.get_global_rank() != 0:
            return

        summary = self.get_profiling_summary()

        print("\n" + "=" * 70)
        print("PROFILING SUMMARY")
        print("=" * 70)

        # Throughput
        throughput = summary.get("throughput", {})
        if throughput:
            print(f"\nThroughput (last {throughput.get('window_size', 0)} steps):")
            print(f"  Tokens/sec:  {throughput.get('tokens_per_second', 0):,.0f}")
            print(f"  Samples/sec: {throughput.get('samples_per_second', 0):,.2f}")
            print(f"  Steps/sec:   {throughput.get('steps_per_second', 0):,.2f}")
            print(f"  Avg step:    {throughput.get('avg_step_time_ms', 0):.1f} ms")

        # GPU metrics
        gpu_metrics = summary.get("gpu_metrics", {})
        if gpu_metrics:
            print("\nGPU Metrics:")
            for gpu_id, metrics in gpu_metrics.items():
                util = metrics.get("utilization", {})
                mem = metrics.get("memory", {})
                thermal = metrics.get("thermal", {})
                print(f"  GPU {gpu_id}:")
                print(f"    Utilization: {util.get('gpu_avg_pct', 0):.1f}% avg, "
                      f"{util.get('gpu_max_pct', 0):.1f}% max")
                print(f"    Memory:      {mem.get('avg_used_gb', 0):.2f} GB avg, "
                      f"{mem.get('peak_gb', 0):.2f} GB peak")
                print(f"    Temperature: {thermal.get('avg_temp_c', 0):.0f}°C avg, "
                      f"{thermal.get('max_temp_c', 0):.0f}°C max")

        # Pipeline metrics
        pipeline = summary.get("pipeline", {})
        if pipeline and pipeline.get("num_stages", 1) > 1:
            bubble = pipeline.get("bubble_analysis", {})
            print("\nPipeline Analysis:")
            print(f"  Schedule:     {pipeline.get('schedule_type', 'unknown')}")
            print(f"  Num stages:   {pipeline.get('num_stages', 0)}")
            print(f"  Micro-batches:{pipeline.get('num_micro_batches', 0)}")
            print(f"  Bubble ratio: {bubble.get('avg_bubble_ratio_pct', 0):.1f}% avg")
            print(f"  Bubble time:  {bubble.get('avg_bubble_time_ms', 0):.1f} ms avg")

        # Communication metrics
        comm = summary.get("communication", {})
        if comm:
            print("\nCommunication Overhead:")
            print(f"  Total time:   {comm.get('total_time_s', 0):.2f} s")
            print(f"  Total data:   {comm.get('total_data_gb', 0):.2f} GB")
            time_by_ctx = comm.get("time_by_context_pct", {})
            if time_by_ctx:
                print("  Time breakdown:")
                for ctx, pct in sorted(time_by_ctx.items(), key=lambda x: -x[1]):
                    if pct > 0.1:  # Only show > 0.1%
                        print(f"    {ctx}: {pct:.1f}%")

        # Training metrics
        training = summary.get("training", {})
        if training:
            timing = training.get("timing_breakdown", {})
            if timing:
                print("\nStep Timing Breakdown:")
                print(f"  Forward:      {timing.get('forward_time_ms', 0):.1f} ms "
                      f"({timing.get('forward_pct', 0):.1f}%)")
                print(f"  Backward:     {timing.get('backward_time_ms', 0):.1f} ms "
                      f"({timing.get('backward_pct', 0):.1f}%)")
                print(f"  Optimizer:    {timing.get('optimizer_time_ms', 0):.1f} ms "
                      f"({timing.get('optimizer_pct', 0):.1f}%)")
                print(f"  Grad sync:    {timing.get('gradient_sync_time_ms', 0):.1f} ms "
                      f"({timing.get('gradient_sync_pct', 0):.1f}%)")
                print(f"  Compute:      {timing.get('compute_pct', 0):.1f}%")

        print("=" * 70 + "\n")

    def shutdown_profiler(self):
        """Shutdown the profiler and export final results."""
        self.profiler.shutdown()


def create_optimizer(
    model: nn.Module,
    config: HybridParallelConfig,
) -> AdamW:
    """
    Create AdamW optimizer with weight decay.

    Separates parameters into those with and without weight decay.

    Args:
        model: Model to optimize.
        config: Configuration with optimizer settings.

    Returns:
        Configured AdamW optimizer.
    """
    # Separate parameters: no weight decay for bias and layer norm
    no_decay = ["bias", "ln", "layernorm", "layer_norm"]

    param_groups = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n.lower() for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": config.training.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n.lower() for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]

    return AdamW(
        param_groups,
        lr=config.training.learning_rate,
        betas=(0.9, 0.95),
    )


def create_lr_scheduler(
    optimizer: Optimizer,
    config: HybridParallelConfig,
) -> LambdaLR:
    """
    Create learning rate scheduler with warmup and decay.

    Supports:
    - Linear warmup
    - Cosine decay to min_lr
    - Linear decay
    - Constant

    Args:
        optimizer: Optimizer to schedule.
        config: Configuration with scheduler settings.

    Returns:
        Configured LambdaLR scheduler.
    """
    warmup_steps = config.training.warmup_steps
    max_steps = config.training.max_steps
    min_lr = config.training.min_learning_rate
    max_lr = config.training.learning_rate

    def lr_lambda(step: int) -> float:
        # Warmup
        if step < warmup_steps:
            return step / max(1, warmup_steps)

        # Decay phase
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(1.0, progress)

        if config.training.lr_scheduler == "cosine":
            # Cosine decay to min_lr
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return (min_lr + (max_lr - min_lr) * decay) / max_lr

        elif config.training.lr_scheduler == "linear":
            # Linear decay to min_lr
            decay = 1.0 - progress
            return (min_lr + (max_lr - min_lr) * decay) / max_lr

        else:  # constant
            return 1.0

    return LambdaLR(optimizer, lr_lambda)

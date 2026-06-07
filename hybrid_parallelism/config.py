"""
Configuration dataclasses for hybrid parallelism training.

This module defines all configuration options for:
- Parallelism settings (DP, TP, PP, SP, EP degrees)
- Model architecture (transformer dimensions, MoE settings)
- Training hyperparameters (batch size, learning rate, etc.)
"""

from dataclasses import dataclass, field
from typing import Optional, Literal
import yaml


@dataclass
class ParallelConfig:
    """
    Configuration for parallelism strategy.

    The total number of GPUs (world_size) must equal:
        data_parallel_size * tensor_parallel_size * pipeline_parallel_size

    Example for 8 GPUs:
        - DP=4, TP=2, PP=1: 4 data parallel groups, each with 2 TP ranks
        - DP=2, TP=2, PP=2: 2 data parallel, 2 tensor parallel, 2 pipeline stages

    Attributes:
        data_parallel_size: Number of data parallel replicas. Each replica
            processes different batches with synchronized gradients.
        tensor_parallel_size: Number of GPUs to split each layer across.
            Higher values reduce per-GPU memory but increase communication.
        pipeline_parallel_size: Number of pipeline stages. Each stage holds
            a subset of model layers.
        sequence_parallel: Whether to enable sequence parallelism. Splits
            sequence dimension in LayerNorm/Dropout for memory savings.
        expert_parallel_size: Number of GPUs to distribute experts across.
            Must divide num_experts evenly.
        num_experts: Total number of experts in MoE layers.
        top_k_experts: Number of experts each token is routed to.
        num_micro_batches: Number of micro-batches for pipeline parallelism.
            Higher values reduce pipeline bubble but increase memory.
        pipeline_schedule: Pipeline schedule type ('gpipe' or '1f1b').
            1F1B has lower memory but more complex implementation.
    """
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    sequence_parallel: bool = False
    expert_parallel_size: int = 1
    num_experts: int = 8
    top_k_experts: int = 2
    num_micro_batches: int = 4
    pipeline_schedule: Literal["gpipe", "1f1b"] = "1f1b"

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate()

    def _validate(self):
        """Validate parallelism configuration."""
        # All sizes must be positive
        assert self.data_parallel_size >= 1, "data_parallel_size must be >= 1"
        assert self.tensor_parallel_size >= 1, "tensor_parallel_size must be >= 1"
        assert self.pipeline_parallel_size >= 1, "pipeline_parallel_size must be >= 1"
        assert self.expert_parallel_size >= 1, "expert_parallel_size must be >= 1"

        # Sequence parallelism requires tensor parallelism
        if self.sequence_parallel and self.tensor_parallel_size == 1:
            raise ValueError(
                "Sequence parallelism requires tensor_parallel_size > 1. "
                "SP works by partitioning sequence dimension across TP ranks."
            )

        # Expert parallelism constraints
        if self.expert_parallel_size > 1:
            if self.num_experts % self.expert_parallel_size != 0:
                raise ValueError(
                    f"num_experts ({self.num_experts}) must be divisible by "
                    f"expert_parallel_size ({self.expert_parallel_size})"
                )

        # Micro-batches for pipeline parallelism
        if self.pipeline_parallel_size > 1:
            if self.num_micro_batches < self.pipeline_parallel_size:
                raise ValueError(
                    f"num_micro_batches ({self.num_micro_batches}) should be >= "
                    f"pipeline_parallel_size ({self.pipeline_parallel_size}) "
                    "to reduce pipeline bubble overhead"
                )

    @property
    def world_size(self) -> int:
        """Total number of GPUs required."""
        return self.data_parallel_size * self.tensor_parallel_size * self.pipeline_parallel_size


@dataclass
class ModelConfig:
    """
    Configuration for transformer model architecture.

    Defines a GPT-style decoder-only transformer with optional MoE layers.

    Attributes:
        hidden_size: Dimension of hidden states (d_model).
        num_layers: Number of transformer layers.
        num_attention_heads: Number of attention heads. Must divide hidden_size.
        vocab_size: Size of vocabulary for embeddings.
        max_seq_length: Maximum sequence length for positional embeddings.
        ffn_hidden_size: Hidden dimension of feed-forward network.
            Typically 4 * hidden_size.
        dropout: Dropout probability for attention and FFN.
        attention_dropout: Dropout probability specifically for attention weights.
        use_moe: Whether to use Mixture-of-Experts in some FFN layers.
        moe_layer_frequency: Apply MoE every N layers (e.g., 2 = every other layer).
        num_kv_heads: Number of key-value heads for grouped-query attention.
            If None, uses num_attention_heads (standard MHA).
        use_rotary_embeddings: Whether to use RoPE positional embeddings.
        layer_norm_epsilon: Epsilon for layer normalization numerical stability.
        use_bias: Whether to use bias in linear layers.
    """
    hidden_size: int = 1024
    num_layers: int = 24
    num_attention_heads: int = 16
    vocab_size: int = 50257  # GPT-2 vocabulary size
    max_seq_length: int = 2048
    ffn_hidden_size: Optional[int] = None  # Defaults to 4 * hidden_size
    dropout: float = 0.1
    attention_dropout: float = 0.1
    use_moe: bool = False
    moe_layer_frequency: int = 2  # MoE every 2 layers
    num_kv_heads: Optional[int] = None  # For grouped-query attention
    use_rotary_embeddings: bool = True
    layer_norm_epsilon: float = 1e-5
    use_bias: bool = True

    def __post_init__(self):
        """Set defaults and validate configuration."""
        # Default FFN hidden size to 4x hidden size
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size

        # Default KV heads to attention heads (standard MHA)
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_attention_heads

        self._validate()

    def _validate(self):
        """Validate model configuration."""
        # Hidden size must be divisible by number of heads
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )

        # Grouped-query attention constraints
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be "
                f"divisible by num_kv_heads ({self.num_kv_heads})"
            )

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.hidden_size // self.num_attention_heads

    def num_parameters(self) -> int:
        """Estimate total number of parameters (approximate)."""
        # Embedding parameters
        embed_params = self.vocab_size * self.hidden_size

        # Per-layer parameters (approximate for dense model)
        attention_params = 4 * self.hidden_size * self.hidden_size  # Q, K, V, O projections
        ffn_params = 2 * self.hidden_size * self.ffn_hidden_size  # Up and down projections
        layer_norm_params = 4 * self.hidden_size  # 2 layer norms per layer

        layer_params = attention_params + ffn_params + layer_norm_params
        total_layer_params = self.num_layers * layer_params

        # Output projection (tied with embedding typically)
        output_params = self.vocab_size * self.hidden_size

        return embed_params + total_layer_params + output_params


@dataclass
class TrainingConfig:
    """
    Configuration for training hyperparameters.

    Attributes:
        global_batch_size: Total batch size across all data parallel ranks.
        micro_batch_size: Batch size per micro-batch (for gradient accumulation).
        learning_rate: Peak learning rate for optimizer.
        min_learning_rate: Minimum learning rate after decay.
        weight_decay: Weight decay coefficient for AdamW.
        max_steps: Maximum number of training steps.
        warmup_steps: Number of warmup steps for learning rate schedule.
        gradient_clipping: Maximum gradient norm for clipping.
        bf16: Use bfloat16 mixed precision (preferred on A100/H100).
        fp16: Use float16 mixed precision (use on older GPUs).
        activation_checkpointing: Enable gradient checkpointing to save memory.
        checkpoint_every_n_steps: Save checkpoint every N steps.
        eval_every_n_steps: Run evaluation every N steps.
        log_every_n_steps: Log metrics every N steps.
        seed: Random seed for reproducibility.
        moe_aux_loss_coef: Coefficient for MoE load balancing auxiliary loss.
        optimizer: Optimizer type ('adamw' or 'sgd').
        lr_scheduler: Learning rate scheduler type.
        grad_reduce_strategy: How to all-reduce gradients across the data
            parallel group. 'naive' = one collective per parameter (baseline);
            'bucketed' = coalesce gradients into a few large collectives;
            'overlapped' = launch each bucket asynchronously during the backward
            pass so communication overlaps compute. See
            ``hybrid_parallelism/communication/grad_overlap.py``.
        grad_bucket_size_mb: Bucket cap (MiB) for the bucketed/overlapped
            strategies. Smaller -> more, earlier-launching collectives.
    """
    global_batch_size: int = 64
    micro_batch_size: int = 4
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 0.1
    max_steps: int = 10000
    warmup_steps: int = 1000
    gradient_clipping: float = 1.0
    bf16: bool = True
    fp16: bool = False
    activation_checkpointing: bool = False
    checkpoint_every_n_steps: int = 1000
    eval_every_n_steps: int = 500
    log_every_n_steps: int = 10
    seed: int = 42
    moe_aux_loss_coef: float = 0.01
    optimizer: Literal["adamw", "sgd"] = "adamw"
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    grad_reduce_strategy: Literal["naive", "bucketed", "overlapped"] = "naive"
    grad_bucket_size_mb: float = 25

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate()

    def _validate(self):
        """Validate training configuration."""
        # Cannot use both bf16 and fp16
        if self.bf16 and self.fp16:
            raise ValueError("Cannot use both bf16 and fp16. Choose one.")

        # Batch size constraints
        if self.global_batch_size < self.micro_batch_size:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be >= "
                f"micro_batch_size ({self.micro_batch_size})"
            )

        # Gradient reduction strategy
        valid_strategies = ("naive", "bucketed", "overlapped")
        if self.grad_reduce_strategy not in valid_strategies:
            raise ValueError(
                f"grad_reduce_strategy ({self.grad_reduce_strategy!r}) must be "
                f"one of {valid_strategies}"
            )
        if self.grad_bucket_size_mb <= 0:
            raise ValueError(
                f"grad_bucket_size_mb ({self.grad_bucket_size_mb}) must be > 0"
            )


@dataclass
class ProfilingConfig:
    """
    Configuration for GPU profiling and performance monitoring.

    Attributes:
        enabled: Master switch for all profiling.
        gpu_metrics_enabled: Enable GPU hardware metrics (utilization, memory, temp).
        gpu_sample_interval_ms: Interval for GPU metric sampling in milliseconds.
        communication_enabled: Enable communication profiling (all-reduce timing etc).
        pipeline_enabled: Enable pipeline profiling (bubble analysis, stage timing).
        training_enabled: Enable training profiling (throughput, step breakdown).
        use_cuda_events: Use CUDA events for accurate GPU timing.
        export_on_completion: Export profiling results when training completes.
        export_format: Export format ('json' or 'tensorboard').
        export_path: Path for profiling export (relative to output_dir).
        profile_memory_timeline: Enable detailed memory timeline tracking.
        profile_communication_breakdown: Track detailed communication breakdown.
        trace_enabled: Enable PyTorch profiler tracing (high overhead).
        trace_steps: Steps to trace when trace_enabled (e.g., [10, 11, 12]).
    """
    enabled: bool = True
    gpu_metrics_enabled: bool = True
    gpu_sample_interval_ms: float = 100.0
    communication_enabled: bool = True
    pipeline_enabled: bool = True
    training_enabled: bool = True
    use_cuda_events: bool = True
    export_on_completion: bool = True
    export_format: Literal["json", "tensorboard"] = "json"
    export_path: str = "profiling"
    profile_memory_timeline: bool = False
    profile_communication_breakdown: bool = True
    trace_enabled: bool = False
    trace_steps: Optional[list] = None


@dataclass
class HybridParallelConfig:
    """
    Combined configuration for hybrid parallel training.

    This is the main configuration class that combines all settings.

    Attributes:
        parallel: Parallelism configuration (DP, TP, PP, SP, EP).
        model: Model architecture configuration.
        training: Training hyperparameters.
        profiling: Profiling and monitoring configuration.
        run_name: Name for this training run (for logging/checkpointing).
        output_dir: Directory for saving checkpoints and logs.
        s3_bucket: Optional S3 bucket for checkpoint storage.
        wandb_project: Optional Weights & Biases project name.
    """
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    run_name: str = "hybrid_parallel_run"
    output_dir: str = "./outputs"
    s3_bucket: Optional[str] = None
    wandb_project: Optional[str] = None

    def __post_init__(self):
        """Validate combined configuration."""
        self._validate()

    def _validate(self):
        """Validate configuration compatibility across components."""
        # Tensor parallelism must divide number of attention heads
        if self.model.num_attention_heads % self.parallel.tensor_parallel_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.model.num_attention_heads}) must be "
                f"divisible by tensor_parallel_size ({self.parallel.tensor_parallel_size})"
            )

        # Pipeline parallelism must divide number of layers
        if self.model.num_layers % self.parallel.pipeline_parallel_size != 0:
            raise ValueError(
                f"num_layers ({self.model.num_layers}) must be divisible by "
                f"pipeline_parallel_size ({self.parallel.pipeline_parallel_size})"
            )

        # Global batch size must be divisible by DP size
        if self.training.global_batch_size % self.parallel.data_parallel_size != 0:
            raise ValueError(
                f"global_batch_size ({self.training.global_batch_size}) must be "
                f"divisible by data_parallel_size ({self.parallel.data_parallel_size})"
            )

        # Validate gradient accumulation steps
        batch_per_dp = self.training.global_batch_size // self.parallel.data_parallel_size
        if batch_per_dp % self.training.micro_batch_size != 0:
            raise ValueError(
                f"batch_per_dp ({batch_per_dp}) must be divisible by "
                f"micro_batch_size ({self.training.micro_batch_size})"
            )

        # Bucketed/overlapped gradient reduction is only wired up for the
        # non-pipeline path; under PP the trainer falls back to per-parameter
        # all-reduce (see hybrid_parallelism/communication/grad_overlap.py).
        if (
            self.training.grad_reduce_strategy in ("bucketed", "overlapped")
            and self.parallel.pipeline_parallel_size > 1
        ):
            import warnings

            warnings.warn(
                f"grad_reduce_strategy={self.training.grad_reduce_strategy!r} is not "
                "supported with pipeline_parallel_size > 1; the trainer will fall "
                "back to per-parameter all-reduce.",
                RuntimeWarning,
            )

    @property
    def gradient_accumulation_steps(self) -> int:
        """Number of gradient accumulation steps per optimizer step."""
        batch_per_dp = self.training.global_batch_size // self.parallel.data_parallel_size
        return batch_per_dp // self.training.micro_batch_size

    @classmethod
    def from_yaml(cls, path: str) -> "HybridParallelConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)

        return cls(
            parallel=ParallelConfig(**config_dict.get("parallel", {})),
            model=ModelConfig(**config_dict.get("model", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
            profiling=ProfilingConfig(**config_dict.get("profiling", {})),
            run_name=config_dict.get("run_name", "hybrid_parallel_run"),
            output_dir=config_dict.get("output_dir", "./outputs"),
            s3_bucket=config_dict.get("s3_bucket"),
            wandb_project=config_dict.get("wandb_project"),
        )

    def to_yaml(self, path: str):
        """Save configuration to YAML file."""
        import dataclasses

        config_dict = {
            "parallel": dataclasses.asdict(self.parallel),
            "model": dataclasses.asdict(self.model),
            "training": dataclasses.asdict(self.training),
            "profiling": dataclasses.asdict(self.profiling),
            "run_name": self.run_name,
            "output_dir": self.output_dir,
            "s3_bucket": self.s3_bucket,
            "wandb_project": self.wandb_project,
        }

        with open(path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    def __repr__(self) -> str:
        """Pretty print configuration."""
        lines = [
            "HybridParallelConfig:",
            f"  Run: {self.run_name}",
            f"  World Size: {self.parallel.world_size} GPUs",
            f"  Parallelism: DP={self.parallel.data_parallel_size}, "
            f"TP={self.parallel.tensor_parallel_size}, PP={self.parallel.pipeline_parallel_size}",
            f"  Sequence Parallel: {self.parallel.sequence_parallel}",
            f"  Expert Parallel: {self.parallel.expert_parallel_size} "
            f"({self.parallel.num_experts} experts, top-{self.parallel.top_k_experts})",
            f"  Model: {self.model.num_layers}L, {self.model.hidden_size}H, "
            f"{self.model.num_attention_heads} heads",
            f"  Parameters: ~{self.model.num_parameters() / 1e6:.1f}M",
            f"  Batch: {self.training.global_batch_size} global, "
            f"{self.training.micro_batch_size} micro",
            f"  Precision: {'bf16' if self.training.bf16 else 'fp16' if self.training.fp16 else 'fp32'}",
            f"  Profiling: {'enabled' if self.profiling.enabled else 'disabled'}",
        ]
        return "\n".join(lines)

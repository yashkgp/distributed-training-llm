"""
Communication Profiler.

Tracks time spent in distributed communication operations:
- All-reduce (DP gradient sync, TP gradient norm)
- All-gather (SP reconstruction)
- Reduce-scatter (SP partitioning)
- Point-to-point (Pipeline send/recv)
- All-to-all (MoE expert dispatch)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum, auto
from contextlib import contextmanager
import time
import threading
from collections import defaultdict

import torch


class CommOperation(Enum):
    """Types of communication operations."""
    ALLREDUCE = "all_reduce"
    ALLGATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    BROADCAST = "broadcast"
    SEND = "send"
    RECV = "recv"
    ISEND = "isend"
    IRECV = "irecv"
    ALL_TO_ALL = "all_to_all"
    BARRIER = "barrier"


class CommContext(Enum):
    """Context in which communication occurs."""
    DP_GRADIENT_SYNC = "dp_gradient_sync"
    TP_FORWARD = "tp_forward"
    TP_BACKWARD = "tp_backward"
    TP_GRADIENT_NORM = "tp_gradient_norm"
    PP_FORWARD_ACTIVATION = "pp_forward_activation"
    PP_BACKWARD_GRADIENT = "pp_backward_gradient"
    SP_ALLGATHER = "sp_allgather"
    SP_REDUCE_SCATTER = "sp_reduce_scatter"
    EP_DISPATCH = "ep_dispatch"
    EP_COMBINE = "ep_combine"
    SYNC_BARRIER = "sync_barrier"
    OTHER = "other"


@dataclass
class CommRecord:
    """
    Record of a single communication operation.

    Attributes:
        operation: Type of communication operation.
        context: Training context where this occurred.
        start_time: Start timestamp.
        end_time: End timestamp.
        duration_ms: Duration in milliseconds.
        tensor_size_bytes: Size of communicated tensor.
        tensor_numel: Number of elements in tensor.
        group_size: Number of processes in the group.
        rank: Rank of this process in the group.
        step: Training step number.
        micro_batch_id: Micro-batch ID (for pipeline).
        metadata: Additional metadata.
    """
    operation: CommOperation
    context: CommContext
    start_time: float
    end_time: float = 0.0
    duration_ms: float = 0.0
    tensor_size_bytes: int = 0
    tensor_numel: int = 0
    group_size: int = 1
    rank: int = 0
    step: int = 0
    micro_batch_id: int = -1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.end_time > 0 and self.duration_ms == 0:
            self.duration_ms = (self.end_time - self.start_time) * 1000


@dataclass
class CommStats:
    """
    Aggregated statistics for a communication operation type.
    """
    operation: CommOperation
    context: CommContext
    count: int = 0
    total_time_ms: float = 0.0
    avg_time_ms: float = 0.0
    min_time_ms: float = float('inf')
    max_time_ms: float = 0.0
    total_bytes: int = 0
    avg_bytes: int = 0
    total_bandwidth_gbps: float = 0.0

    def update(self, record: CommRecord):
        """Update statistics with a new record."""
        self.count += 1
        self.total_time_ms += record.duration_ms
        self.avg_time_ms = self.total_time_ms / self.count
        self.min_time_ms = min(self.min_time_ms, record.duration_ms)
        self.max_time_ms = max(self.max_time_ms, record.duration_ms)
        self.total_bytes += record.tensor_size_bytes
        self.avg_bytes = self.total_bytes // self.count

        # Compute bandwidth (GB/s)
        if record.duration_ms > 0:
            bandwidth_gbps = (record.tensor_size_bytes / (1024 ** 3)) / (record.duration_ms / 1000)
            # Running average bandwidth
            self.total_bandwidth_gbps = (
                (self.total_bandwidth_gbps * (self.count - 1) + bandwidth_gbps) / self.count
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "operation": self.operation.value,
            "context": self.context.value,
            "count": self.count,
            "total_time_ms": self.total_time_ms,
            "avg_time_ms": self.avg_time_ms,
            "min_time_ms": self.min_time_ms if self.min_time_ms != float('inf') else 0,
            "max_time_ms": self.max_time_ms,
            "total_bytes": self.total_bytes,
            "total_gb": self.total_bytes / (1024 ** 3),
            "avg_bytes": self.avg_bytes,
            "avg_bandwidth_gbps": self.total_bandwidth_gbps,
        }


class CommunicationProfiler:
    """
    Profiles distributed communication operations.

    Tracks timing, bandwidth, and overhead of collective and P2P
    operations across different parallelism strategies.
    """

    def __init__(
        self,
        enabled: bool = True,
        max_records: int = 100000,
        use_cuda_events: bool = True,
    ):
        """
        Initialize communication profiler.

        Args:
            enabled: Whether profiling is enabled.
            max_records: Maximum number of records to keep.
            use_cuda_events: Whether to use CUDA events for timing.
        """
        self.enabled = enabled
        self.max_records = max_records
        self.use_cuda_events = use_cuda_events and torch.cuda.is_available()

        # Records storage
        self._records: List[CommRecord] = []
        self._lock = threading.Lock()

        # Statistics by (operation, context)
        self._stats: Dict[tuple, CommStats] = defaultdict(
            lambda: CommStats(CommOperation.ALLREDUCE, CommContext.OTHER)
        )

        # Current step tracking
        self._current_step = 0
        self._current_micro_batch = -1

        # Active operations (for async tracking)
        self._active_ops: Dict[int, CommRecord] = {}
        self._op_counter = 0

        # CUDA events for accurate timing
        self._cuda_events: Dict[int, tuple] = {}

    def set_step(self, step: int, micro_batch: int = -1):
        """Set the current training step and micro-batch."""
        self._current_step = step
        self._current_micro_batch = micro_batch

    @contextmanager
    def track(
        self,
        operation: CommOperation,
        context: CommContext,
        tensor: Optional[torch.Tensor] = None,
        group_size: int = 1,
        rank: int = 0,
        **metadata,
    ):
        """
        Context manager to track a communication operation.

        Args:
            operation: Type of operation.
            context: Training context.
            tensor: Tensor being communicated.
            group_size: Size of the process group.
            rank: Rank in the group.
            **metadata: Additional metadata.

        Yields:
            The CommRecord being recorded.

        Example:
            with profiler.track(CommOperation.ALLREDUCE, CommContext.DP_GRADIENT_SYNC,
                               tensor=grad_tensor, group_size=dp_size) as record:
                dist.all_reduce(grad_tensor, group=dp_group)
        """
        if not self.enabled:
            yield None
            return

        # Create record
        record = CommRecord(
            operation=operation,
            context=context,
            start_time=time.perf_counter(),
            tensor_size_bytes=tensor.numel() * tensor.element_size() if tensor is not None else 0,
            tensor_numel=tensor.numel() if tensor is not None else 0,
            group_size=group_size,
            rank=rank,
            step=self._current_step,
            micro_batch_id=self._current_micro_batch,
            metadata=metadata,
        )

        # Start CUDA event timing
        start_event = None
        if self.use_cuda_events and torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()

        try:
            yield record
        finally:
            # End timing
            record.end_time = time.perf_counter()

            # Use CUDA event timing if available
            if start_event is not None:
                end_event = torch.cuda.Event(enable_timing=True)
                end_event.record()
                end_event.synchronize()
                record.duration_ms = start_event.elapsed_time(end_event)
            else:
                record.duration_ms = (record.end_time - record.start_time) * 1000

            # Store record
            self._add_record(record)

    def start_async(
        self,
        operation: CommOperation,
        context: CommContext,
        tensor: Optional[torch.Tensor] = None,
        group_size: int = 1,
        rank: int = 0,
        **metadata,
    ) -> int:
        """
        Start tracking an async communication operation.

        Returns:
            Operation ID to use with end_async().
        """
        if not self.enabled:
            return -1

        op_id = self._op_counter
        self._op_counter += 1

        record = CommRecord(
            operation=operation,
            context=context,
            start_time=time.perf_counter(),
            tensor_size_bytes=tensor.numel() * tensor.element_size() if tensor is not None else 0,
            tensor_numel=tensor.numel() if tensor is not None else 0,
            group_size=group_size,
            rank=rank,
            step=self._current_step,
            micro_batch_id=self._current_micro_batch,
            metadata=metadata,
        )

        with self._lock:
            self._active_ops[op_id] = record

        # CUDA event
        if self.use_cuda_events and torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            self._cuda_events[op_id] = (start_event, None)

        return op_id

    def end_async(self, op_id: int):
        """
        End tracking an async communication operation.

        Args:
            op_id: Operation ID from start_async().
        """
        if not self.enabled or op_id < 0:
            return

        with self._lock:
            record = self._active_ops.pop(op_id, None)

        if record is None:
            return

        record.end_time = time.perf_counter()

        # CUDA event timing
        if op_id in self._cuda_events:
            start_event, _ = self._cuda_events.pop(op_id)
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            end_event.synchronize()
            record.duration_ms = start_event.elapsed_time(end_event)
        else:
            record.duration_ms = (record.end_time - record.start_time) * 1000

        self._add_record(record)

    def _add_record(self, record: CommRecord):
        """Add a record to storage and update statistics."""
        with self._lock:
            # Add to records list
            if len(self._records) >= self.max_records:
                self._records.pop(0)
            self._records.append(record)

            # Update statistics
            key = (record.operation, record.context)
            if key not in self._stats:
                self._stats[key] = CommStats(record.operation, record.context)
            self._stats[key].update(record)

    def get_stats(
        self,
        operation: Optional[CommOperation] = None,
        context: Optional[CommContext] = None,
    ) -> List[CommStats]:
        """
        Get statistics, optionally filtered.

        Args:
            operation: Filter by operation type.
            context: Filter by context.

        Returns:
            List of CommStats objects.
        """
        with self._lock:
            stats = []
            for (op, ctx), stat in self._stats.items():
                if operation is not None and op != operation:
                    continue
                if context is not None and ctx != context:
                    continue
                stats.append(stat)
            return stats

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of all communication.

        Returns:
            Dictionary with summary statistics.
        """
        with self._lock:
            total_time_ms = sum(s.total_time_ms for s in self._stats.values())
            total_bytes = sum(s.total_bytes for s in self._stats.values())
            total_ops = sum(s.count for s in self._stats.values())

            # Time breakdown by context
            context_time = defaultdict(float)
            for (op, ctx), stat in self._stats.items():
                context_time[ctx.value] += stat.total_time_ms

            # Time breakdown by operation
            op_time = defaultdict(float)
            for (op, ctx), stat in self._stats.items():
                op_time[op.value] += stat.total_time_ms

            return {
                "total_operations": total_ops,
                "total_time_ms": total_time_ms,
                "total_time_s": total_time_ms / 1000,
                "total_data_gb": total_bytes / (1024 ** 3),
                "avg_time_per_op_ms": total_time_ms / max(total_ops, 1),
                "time_by_context": dict(context_time),
                "time_by_operation": dict(op_time),
                "time_by_context_pct": {
                    k: (v / max(total_time_ms, 1)) * 100
                    for k, v in context_time.items()
                },
            }

    def get_records(
        self,
        last_n: Optional[int] = None,
        operation: Optional[CommOperation] = None,
        context: Optional[CommContext] = None,
        step: Optional[int] = None,
    ) -> List[CommRecord]:
        """
        Get raw records, optionally filtered.

        Args:
            last_n: Return only last N records.
            operation: Filter by operation.
            context: Filter by context.
            step: Filter by step.

        Returns:
            List of CommRecord objects.
        """
        with self._lock:
            records = list(self._records)

        # Apply filters
        if operation is not None:
            records = [r for r in records if r.operation == operation]
        if context is not None:
            records = [r for r in records if r.context == context]
        if step is not None:
            records = [r for r in records if r.step == step]

        if last_n is not None:
            records = records[-last_n:]

        return records

    def get_step_breakdown(self, step: int) -> Dict[str, Any]:
        """
        Get communication breakdown for a specific step.

        Args:
            step: Training step number.

        Returns:
            Dictionary with step-specific stats.
        """
        records = self.get_records(step=step)
        if not records:
            return {"step": step, "total_time_ms": 0, "operations": []}

        total_time = sum(r.duration_ms for r in records)
        total_bytes = sum(r.tensor_size_bytes for r in records)

        return {
            "step": step,
            "total_time_ms": total_time,
            "total_bytes": total_bytes,
            "num_operations": len(records),
            "operations": [
                {
                    "operation": r.operation.value,
                    "context": r.context.value,
                    "duration_ms": r.duration_ms,
                    "bytes": r.tensor_size_bytes,
                    "micro_batch": r.micro_batch_id,
                }
                for r in records
            ],
        }

    def reset(self):
        """Reset all statistics and records."""
        with self._lock:
            self._records.clear()
            self._stats.clear()
            self._active_ops.clear()
            self._cuda_events.clear()
            self._op_counter = 0

    def to_dict(self) -> Dict[str, Any]:
        """Export all data as dictionary."""
        return {
            "enabled": self.enabled,
            "summary": self.get_summary(),
            "stats": [stat.to_dict() for stat in self._stats.values()],
            "recent_records": [
                {
                    "operation": r.operation.value,
                    "context": r.context.value,
                    "duration_ms": r.duration_ms,
                    "bytes": r.tensor_size_bytes,
                    "step": r.step,
                }
                for r in self._records[-1000:]  # Last 1000 records
            ],
        }


# Global singleton instance
_communication_profiler: Optional[CommunicationProfiler] = None


def get_communication_profiler() -> CommunicationProfiler:
    """Get the global communication profiler instance."""
    global _communication_profiler
    if _communication_profiler is None:
        _communication_profiler = CommunicationProfiler()
    return _communication_profiler


def set_communication_profiler(profiler: CommunicationProfiler):
    """Set the global communication profiler instance."""
    global _communication_profiler
    _communication_profiler = profiler

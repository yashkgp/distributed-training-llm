"""
Profiling event definitions and tracking.

Provides a unified event system for tracking timing and metrics
across all profiling subsystems.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, Any, Optional
import time
import torch


class EventType(Enum):
    """Types of profiling events."""
    # Training events
    STEP_START = auto()
    STEP_END = auto()
    FORWARD_START = auto()
    FORWARD_END = auto()
    BACKWARD_START = auto()
    BACKWARD_END = auto()
    OPTIMIZER_START = auto()
    OPTIMIZER_END = auto()

    # Communication events
    ALLREDUCE_START = auto()
    ALLREDUCE_END = auto()
    ALLGATHER_START = auto()
    ALLGATHER_END = auto()
    REDUCE_SCATTER_START = auto()
    REDUCE_SCATTER_END = auto()
    SEND_START = auto()
    SEND_END = auto()
    RECV_START = auto()
    RECV_END = auto()
    ALL_TO_ALL_START = auto()
    ALL_TO_ALL_END = auto()
    BARRIER_START = auto()
    BARRIER_END = auto()

    # Pipeline events
    PIPELINE_FORWARD_START = auto()
    PIPELINE_FORWARD_END = auto()
    PIPELINE_BACKWARD_START = auto()
    PIPELINE_BACKWARD_END = auto()
    PIPELINE_SEND_ACTIVATION = auto()
    PIPELINE_RECV_ACTIVATION = auto()
    PIPELINE_SEND_GRADIENT = auto()
    PIPELINE_RECV_GRADIENT = auto()
    MICROBATCH_START = auto()
    MICROBATCH_END = auto()

    # GPU events
    GPU_SAMPLE = auto()
    MEMORY_SNAPSHOT = auto()
    CUDA_SYNC = auto()

    # Layer events
    LAYER_FORWARD_START = auto()
    LAYER_FORWARD_END = auto()
    LAYER_BACKWARD_START = auto()
    LAYER_BACKWARD_END = auto()
    ATTENTION_START = auto()
    ATTENTION_END = auto()
    FFN_START = auto()
    FFN_END = auto()
    MOE_START = auto()
    MOE_END = auto()


@dataclass
class ProfilerEvent:
    """
    A single profiling event.

    Attributes:
        event_type: Type of the event.
        timestamp: Wall clock time of the event.
        cuda_time: CUDA event timestamp (if available).
        rank: Global rank of the process.
        stage: Pipeline stage (if applicable).
        micro_batch_id: Micro-batch ID (if applicable).
        metadata: Additional event-specific data.
    """
    event_type: EventType
    timestamp: float
    cuda_time: Optional[float] = None
    rank: int = 0
    stage: int = 0
    micro_batch_id: int = -1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.timestamp == 0:
            self.timestamp = time.perf_counter()


class CUDAEventTimer:
    """
    CUDA event-based timer for accurate GPU timing.

    Uses CUDA events to measure time spent on GPU operations,
    avoiding CPU-GPU synchronization overhead.
    """

    def __init__(self, enable_timing: bool = True):
        """
        Initialize CUDA event timer.

        Args:
            enable_timing: Whether to enable timing (disable for production).
        """
        self.enable_timing = enable_timing
        self._start_event: Optional[torch.cuda.Event] = None
        self._end_event: Optional[torch.cuda.Event] = None
        self._start_time: float = 0.0
        self._end_time: float = 0.0

    def start(self):
        """Record start time."""
        self._start_time = time.perf_counter()
        if self.enable_timing and torch.cuda.is_available():
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()

    def stop(self):
        """Record end time."""
        self._end_time = time.perf_counter()
        if self.enable_timing and torch.cuda.is_available() and self._start_event is not None:
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._end_event.record()

    def elapsed_time_ms(self) -> float:
        """
        Get elapsed time in milliseconds.

        Returns:
            Elapsed time in ms. Uses CUDA timing if available, else wall clock.
        """
        if (self.enable_timing and torch.cuda.is_available() and
            self._start_event is not None and self._end_event is not None):
            self._end_event.synchronize()
            return self._start_event.elapsed_time(self._end_event)
        return (self._end_time - self._start_time) * 1000.0

    def wall_time_ms(self) -> float:
        """Get wall clock elapsed time in milliseconds."""
        return (self._end_time - self._start_time) * 1000.0


class EventBuffer:
    """
    Circular buffer for storing profiling events.

    Limits memory usage by keeping only the most recent events.
    """

    def __init__(self, max_size: int = 100000):
        """
        Initialize event buffer.

        Args:
            max_size: Maximum number of events to store.
        """
        self.max_size = max_size
        self._events: list = []
        self._index = 0
        self._total_count = 0

    def add(self, event: ProfilerEvent):
        """Add an event to the buffer."""
        if len(self._events) < self.max_size:
            self._events.append(event)
        else:
            self._events[self._index] = event
            self._index = (self._index + 1) % self.max_size
        self._total_count += 1

    def get_events(self, event_type: Optional[EventType] = None) -> list:
        """
        Get events, optionally filtered by type.

        Args:
            event_type: Filter to specific event type.

        Returns:
            List of events.
        """
        if event_type is None:
            return list(self._events)
        return [e for e in self._events if e.event_type == event_type]

    def clear(self):
        """Clear all events."""
        self._events.clear()
        self._index = 0
        self._total_count = 0

    @property
    def total_count(self) -> int:
        """Total number of events recorded (including dropped)."""
        return self._total_count

    def __len__(self) -> int:
        return len(self._events)

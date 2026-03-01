"""
GPU Metrics Profiler.

Collects GPU utilization, memory, temperature, and other hardware metrics
using NVIDIA Management Library (pynvml) and PyTorch CUDA APIs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import time
import threading
from collections import deque

import torch

# Try to import pynvml for detailed GPU metrics
try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False


@dataclass
class GPUSnapshot:
    """
    Snapshot of GPU state at a point in time.

    Attributes:
        timestamp: Time of snapshot.
        gpu_id: GPU device index.
        gpu_utilization: GPU compute utilization (0-100%).
        memory_utilization: GPU memory bandwidth utilization (0-100%).
        memory_used_bytes: Memory currently allocated.
        memory_total_bytes: Total GPU memory.
        memory_free_bytes: Free GPU memory.
        temperature_c: GPU temperature in Celsius.
        power_draw_w: Current power draw in Watts.
        power_limit_w: Power limit in Watts.
        sm_clock_mhz: Current SM clock speed.
        memory_clock_mhz: Current memory clock speed.
        pcie_tx_bytes: PCIe TX throughput.
        pcie_rx_bytes: PCIe RX throughput.
        encoder_utilization: Video encoder utilization.
        decoder_utilization: Video decoder utilization.
    """
    timestamp: float
    gpu_id: int
    gpu_utilization: float = 0.0
    memory_utilization: float = 0.0
    memory_used_bytes: int = 0
    memory_total_bytes: int = 0
    memory_free_bytes: int = 0
    temperature_c: int = 0
    power_draw_w: float = 0.0
    power_limit_w: float = 0.0
    sm_clock_mhz: int = 0
    memory_clock_mhz: int = 0
    pcie_tx_bytes: int = 0
    pcie_rx_bytes: int = 0
    encoder_utilization: float = 0.0
    decoder_utilization: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "timestamp": self.timestamp,
            "gpu_id": self.gpu_id,
            "gpu_utilization_pct": self.gpu_utilization,
            "memory_utilization_pct": self.memory_utilization,
            "memory_used_gb": self.memory_used_bytes / (1024 ** 3),
            "memory_total_gb": self.memory_total_bytes / (1024 ** 3),
            "memory_free_gb": self.memory_free_bytes / (1024 ** 3),
            "memory_used_pct": (self.memory_used_bytes / max(self.memory_total_bytes, 1)) * 100,
            "temperature_c": self.temperature_c,
            "power_draw_w": self.power_draw_w,
            "power_limit_w": self.power_limit_w,
            "power_utilization_pct": (self.power_draw_w / max(self.power_limit_w, 1)) * 100,
            "sm_clock_mhz": self.sm_clock_mhz,
            "memory_clock_mhz": self.memory_clock_mhz,
        }


@dataclass
class PyTorchMemorySnapshot:
    """
    PyTorch-specific memory statistics.

    More detailed memory breakdown than pynvml provides.
    """
    timestamp: float
    gpu_id: int
    allocated_bytes: int = 0
    reserved_bytes: int = 0
    active_bytes: int = 0
    inactive_bytes: int = 0
    max_allocated_bytes: int = 0
    max_reserved_bytes: int = 0
    num_allocs: int = 0
    num_frees: int = 0
    num_alloc_retries: int = 0
    num_ooms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "timestamp": self.timestamp,
            "gpu_id": self.gpu_id,
            "allocated_gb": self.allocated_bytes / (1024 ** 3),
            "reserved_gb": self.reserved_bytes / (1024 ** 3),
            "active_gb": self.active_bytes / (1024 ** 3),
            "inactive_gb": self.inactive_bytes / (1024 ** 3),
            "max_allocated_gb": self.max_allocated_bytes / (1024 ** 3),
            "max_reserved_gb": self.max_reserved_bytes / (1024 ** 3),
            "fragmentation_pct": ((self.reserved_bytes - self.allocated_bytes) /
                                  max(self.reserved_bytes, 1)) * 100,
            "num_allocs": self.num_allocs,
            "num_frees": self.num_frees,
            "num_alloc_retries": self.num_alloc_retries,
            "num_ooms": self.num_ooms,
        }


@dataclass
class GPUMetricsSummary:
    """
    Summary statistics for GPU metrics over a time window.
    """
    gpu_id: int
    duration_s: float
    samples: int

    # Utilization stats
    avg_gpu_utilization: float = 0.0
    max_gpu_utilization: float = 0.0
    min_gpu_utilization: float = 0.0

    avg_memory_utilization: float = 0.0
    max_memory_utilization: float = 0.0

    # Memory stats
    avg_memory_used_gb: float = 0.0
    max_memory_used_gb: float = 0.0
    peak_memory_gb: float = 0.0

    # Thermal stats
    avg_temperature_c: float = 0.0
    max_temperature_c: float = 0.0

    # Power stats
    avg_power_w: float = 0.0
    max_power_w: float = 0.0
    total_energy_j: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "gpu_id": self.gpu_id,
            "duration_s": self.duration_s,
            "samples": self.samples,
            "utilization": {
                "gpu_avg_pct": self.avg_gpu_utilization,
                "gpu_max_pct": self.max_gpu_utilization,
                "gpu_min_pct": self.min_gpu_utilization,
                "memory_avg_pct": self.avg_memory_utilization,
                "memory_max_pct": self.max_memory_utilization,
            },
            "memory": {
                "avg_used_gb": self.avg_memory_used_gb,
                "max_used_gb": self.max_memory_used_gb,
                "peak_gb": self.peak_memory_gb,
            },
            "thermal": {
                "avg_temp_c": self.avg_temperature_c,
                "max_temp_c": self.max_temperature_c,
            },
            "power": {
                "avg_w": self.avg_power_w,
                "max_w": self.max_power_w,
                "total_energy_j": self.total_energy_j,
            },
        }


class GPUMetricsProfiler:
    """
    Collects GPU hardware metrics using pynvml and PyTorch.

    Supports both synchronous sampling and background collection
    for minimal overhead during training.
    """

    def __init__(
        self,
        gpu_ids: Optional[List[int]] = None,
        sample_interval_ms: float = 100.0,
        history_size: int = 10000,
        enable_background_collection: bool = True,
    ):
        """
        Initialize GPU metrics profiler.

        Args:
            gpu_ids: List of GPU IDs to monitor. None means all visible GPUs.
            sample_interval_ms: Interval between samples in milliseconds.
            history_size: Number of samples to keep in history.
            enable_background_collection: Whether to collect in background thread.
        """
        self.sample_interval_ms = sample_interval_ms
        self.history_size = history_size
        self.enable_background_collection = enable_background_collection

        # Initialize GPU list
        if gpu_ids is None:
            if torch.cuda.is_available():
                self.gpu_ids = list(range(torch.cuda.device_count()))
            else:
                self.gpu_ids = []
        else:
            self.gpu_ids = gpu_ids

        # pynvml handles (one per GPU)
        self._nvml_initialized = False
        self._handles: Dict[int, Any] = {}

        # Sample history (per GPU)
        self._gpu_history: Dict[int, deque] = {
            gpu_id: deque(maxlen=history_size) for gpu_id in self.gpu_ids
        }
        self._pytorch_history: Dict[int, deque] = {
            gpu_id: deque(maxlen=history_size) for gpu_id in self.gpu_ids
        }

        # Background collection
        self._collection_thread: Optional[threading.Thread] = None
        self._stop_collection = threading.Event()
        self._collection_lock = threading.Lock()

        # Statistics
        self._sample_count = 0
        self._start_time: Optional[float] = None

    def initialize(self):
        """Initialize pynvml and get GPU handles."""
        if not PYNVML_AVAILABLE:
            return

        if self._nvml_initialized:
            return

        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True

            for gpu_id in self.gpu_ids:
                self._handles[gpu_id] = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

        except pynvml.NVMLError as e:
            print(f"Warning: Failed to initialize pynvml: {e}")
            self._nvml_initialized = False

    def shutdown(self):
        """Shutdown pynvml and stop background collection."""
        self.stop_background_collection()

        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            self._nvml_initialized = False

    def start_background_collection(self):
        """Start background thread for continuous metric collection."""
        if not self.enable_background_collection:
            return

        if self._collection_thread is not None and self._collection_thread.is_alive():
            return

        self._stop_collection.clear()
        self._start_time = time.perf_counter()
        self._collection_thread = threading.Thread(
            target=self._background_collection_loop,
            daemon=True,
        )
        self._collection_thread.start()

    def stop_background_collection(self):
        """Stop background collection thread."""
        if self._collection_thread is None:
            return

        self._stop_collection.set()
        self._collection_thread.join(timeout=2.0)
        self._collection_thread = None

    def _background_collection_loop(self):
        """Background thread loop for continuous sampling."""
        interval_s = self.sample_interval_ms / 1000.0

        while not self._stop_collection.is_set():
            self.sample_all_gpus()
            time.sleep(interval_s)

    def sample_all_gpus(self) -> Dict[int, GPUSnapshot]:
        """
        Sample metrics from all GPUs.

        Returns:
            Dictionary mapping GPU ID to snapshot.
        """
        snapshots = {}
        timestamp = time.perf_counter()

        for gpu_id in self.gpu_ids:
            snapshot = self._sample_gpu(gpu_id, timestamp)
            snapshots[gpu_id] = snapshot

            with self._collection_lock:
                self._gpu_history[gpu_id].append(snapshot)

        self._sample_count += 1
        return snapshots

    def _sample_gpu(self, gpu_id: int, timestamp: float) -> GPUSnapshot:
        """Sample metrics from a single GPU."""
        snapshot = GPUSnapshot(timestamp=timestamp, gpu_id=gpu_id)

        # Get pynvml metrics if available
        if self._nvml_initialized and gpu_id in self._handles:
            handle = self._handles[gpu_id]
            try:
                # Utilization
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                snapshot.gpu_utilization = util.gpu
                snapshot.memory_utilization = util.memory

                # Memory
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                snapshot.memory_used_bytes = mem.used
                snapshot.memory_total_bytes = mem.total
                snapshot.memory_free_bytes = mem.free

                # Temperature
                snapshot.temperature_c = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )

                # Power
                try:
                    snapshot.power_draw_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    snapshot.power_limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
                except pynvml.NVMLError:
                    pass

                # Clocks
                try:
                    snapshot.sm_clock_mhz = pynvml.nvmlDeviceGetClockInfo(
                        handle, pynvml.NVML_CLOCK_SM
                    )
                    snapshot.memory_clock_mhz = pynvml.nvmlDeviceGetClockInfo(
                        handle, pynvml.NVML_CLOCK_MEM
                    )
                except pynvml.NVMLError:
                    pass

                # PCIe throughput
                try:
                    snapshot.pcie_tx_bytes = pynvml.nvmlDeviceGetPcieThroughput(
                        handle, pynvml.NVML_PCIE_UTIL_TX_BYTES
                    )
                    snapshot.pcie_rx_bytes = pynvml.nvmlDeviceGetPcieThroughput(
                        handle, pynvml.NVML_PCIE_UTIL_RX_BYTES
                    )
                except pynvml.NVMLError:
                    pass

            except pynvml.NVMLError as e:
                pass

        # Fallback to PyTorch memory stats if pynvml not available
        elif torch.cuda.is_available():
            snapshot.memory_used_bytes = torch.cuda.memory_allocated(gpu_id)
            snapshot.memory_total_bytes = torch.cuda.get_device_properties(gpu_id).total_memory
            snapshot.memory_free_bytes = snapshot.memory_total_bytes - snapshot.memory_used_bytes

        return snapshot

    def sample_pytorch_memory(self, gpu_id: Optional[int] = None) -> Dict[int, PyTorchMemorySnapshot]:
        """
        Sample PyTorch-specific memory statistics.

        Args:
            gpu_id: Specific GPU to sample, or None for all.

        Returns:
            Dictionary mapping GPU ID to memory snapshot.
        """
        if not torch.cuda.is_available():
            return {}

        timestamp = time.perf_counter()
        gpu_ids = [gpu_id] if gpu_id is not None else self.gpu_ids
        snapshots = {}

        for gid in gpu_ids:
            stats = torch.cuda.memory_stats(gid)
            snapshot = PyTorchMemorySnapshot(
                timestamp=timestamp,
                gpu_id=gid,
                allocated_bytes=stats.get("allocated_bytes.all.current", 0),
                reserved_bytes=stats.get("reserved_bytes.all.current", 0),
                active_bytes=stats.get("active_bytes.all.current", 0),
                inactive_bytes=stats.get("inactive_bytes.all.current", 0),
                max_allocated_bytes=stats.get("allocated_bytes.all.peak", 0),
                max_reserved_bytes=stats.get("reserved_bytes.all.peak", 0),
                num_allocs=stats.get("num_alloc_retries", 0),
                num_ooms=stats.get("num_ooms", 0),
            )
            snapshots[gid] = snapshot

            with self._collection_lock:
                self._pytorch_history[gid].append(snapshot)

        return snapshots

    def reset_peak_memory(self, gpu_id: Optional[int] = None):
        """Reset peak memory statistics."""
        if not torch.cuda.is_available():
            return

        if gpu_id is not None:
            torch.cuda.reset_peak_memory_stats(gpu_id)
        else:
            for gid in self.gpu_ids:
                torch.cuda.reset_peak_memory_stats(gid)

    def get_summary(self, gpu_id: int) -> GPUMetricsSummary:
        """
        Get summary statistics for a GPU.

        Args:
            gpu_id: GPU to summarize.

        Returns:
            Summary of GPU metrics.
        """
        with self._collection_lock:
            history = list(self._gpu_history.get(gpu_id, []))

        if not history:
            return GPUMetricsSummary(gpu_id=gpu_id, duration_s=0, samples=0)

        duration = history[-1].timestamp - history[0].timestamp if len(history) > 1 else 0

        # Compute statistics
        gpu_utils = [s.gpu_utilization for s in history]
        mem_utils = [s.memory_utilization for s in history]
        mem_used = [s.memory_used_bytes / (1024 ** 3) for s in history]
        temps = [s.temperature_c for s in history if s.temperature_c > 0]
        powers = [s.power_draw_w for s in history if s.power_draw_w > 0]

        summary = GPUMetricsSummary(
            gpu_id=gpu_id,
            duration_s=duration,
            samples=len(history),
            avg_gpu_utilization=sum(gpu_utils) / len(gpu_utils) if gpu_utils else 0,
            max_gpu_utilization=max(gpu_utils) if gpu_utils else 0,
            min_gpu_utilization=min(gpu_utils) if gpu_utils else 0,
            avg_memory_utilization=sum(mem_utils) / len(mem_utils) if mem_utils else 0,
            max_memory_utilization=max(mem_utils) if mem_utils else 0,
            avg_memory_used_gb=sum(mem_used) / len(mem_used) if mem_used else 0,
            max_memory_used_gb=max(mem_used) if mem_used else 0,
            avg_temperature_c=sum(temps) / len(temps) if temps else 0,
            max_temperature_c=max(temps) if temps else 0,
            avg_power_w=sum(powers) / len(powers) if powers else 0,
            max_power_w=max(powers) if powers else 0,
        )

        # Compute total energy (integrate power over time)
        if powers and duration > 0:
            summary.total_energy_j = summary.avg_power_w * duration

        # Get peak memory from PyTorch
        if torch.cuda.is_available():
            summary.peak_memory_gb = torch.cuda.max_memory_allocated(gpu_id) / (1024 ** 3)

        return summary

    def get_all_summaries(self) -> Dict[int, GPUMetricsSummary]:
        """Get summary statistics for all GPUs."""
        return {gpu_id: self.get_summary(gpu_id) for gpu_id in self.gpu_ids}

    def get_history(
        self,
        gpu_id: int,
        last_n: Optional[int] = None,
    ) -> List[GPUSnapshot]:
        """
        Get historical snapshots for a GPU.

        Args:
            gpu_id: GPU to get history for.
            last_n: Number of most recent samples to return.

        Returns:
            List of snapshots.
        """
        with self._collection_lock:
            history = list(self._gpu_history.get(gpu_id, []))

        if last_n is not None:
            return history[-last_n:]
        return history

    def clear_history(self):
        """Clear all historical data."""
        with self._collection_lock:
            for gpu_id in self.gpu_ids:
                self._gpu_history[gpu_id].clear()
                self._pytorch_history[gpu_id].clear()
        self._sample_count = 0

    def get_current_snapshot(self, gpu_id: int) -> Optional[GPUSnapshot]:
        """Get the most recent snapshot for a GPU."""
        with self._collection_lock:
            history = self._gpu_history.get(gpu_id)
            if history and len(history) > 0:
                return history[-1]
        return None

    @property
    def sample_count(self) -> int:
        """Total number of samples collected."""
        return self._sample_count

    def to_dict(self) -> Dict[str, Any]:
        """Export all data as dictionary."""
        return {
            "config": {
                "gpu_ids": self.gpu_ids,
                "sample_interval_ms": self.sample_interval_ms,
                "pynvml_available": PYNVML_AVAILABLE,
                "pynvml_initialized": self._nvml_initialized,
            },
            "sample_count": self._sample_count,
            "summaries": {
                gpu_id: self.get_summary(gpu_id).to_dict()
                for gpu_id in self.gpu_ids
            },
            "history": {
                gpu_id: [s.to_dict() for s in self.get_history(gpu_id, last_n=1000)]
                for gpu_id in self.gpu_ids
            },
        }

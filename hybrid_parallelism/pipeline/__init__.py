"""
Pipeline parallelism components.

This module provides pipeline parallelism implementation including:
- Pipeline stage wrapper for model partitioning
- GPipe and 1F1B schedules
- Micro-batch management
"""

from .stage import PipelineStage
from .schedule import (
    GPipeSchedule,
    OneFOneBSchedule,
    PipelineSchedule,
)

__all__ = [
    "PipelineStage",
    "GPipeSchedule",
    "OneFOneBSchedule",
    "PipelineSchedule",
]

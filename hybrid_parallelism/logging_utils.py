"""Rank-aware logging helpers.

A thin wrapper around the stdlib ``logging`` module so that library code can
emit messages without worrying about which rank is printing. By default only
rank 0 of the world prints INFO/DEBUG — all ranks still print WARNING and
above, because if something has gone wrong you usually want every rank to say
so.

Usage
-----
>>> from hybrid_parallelism.logging_utils import get_logger
>>> log = get_logger(__name__)
>>> log.info("ParallelState initialized (world=%d)", world_size)
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional


_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s [rank %(rank)s] %(levelname)s %(name)s: %(message)s"
_DEFAULT_DATEFMT = "%H:%M:%S"


class _RankFilter(logging.Filter):
    """Inject the current global rank into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = os.environ.get("RANK", "0")
        return True


class _RankZeroInfoFilter(logging.Filter):
    """Suppress INFO/DEBUG on non-zero ranks; allow WARNING+ everywhere."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        return os.environ.get("RANK", "0") == "0"


def _configure_root(level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT))
    handler.addFilter(_RankFilter())
    handler.addFilter(_RankZeroInfoFilter())
    root = logging.getLogger("hybrid_parallelism")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger for the given module name.

    Args:
        name: Logger name, typically ``__name__``. If ``None`` the package
            root logger is returned.
        level: Log level for the first-time root setup. Ignored on subsequent
            calls.
    """
    _configure_root(level=level)
    if name is None:
        return logging.getLogger("hybrid_parallelism")
    if not name.startswith("hybrid_parallelism"):
        name = f"hybrid_parallelism.{name.split('.')[-1]}"
    return logging.getLogger(name)

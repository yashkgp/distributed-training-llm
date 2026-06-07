"""Optimized data-parallel communication primitives.

Currently this package teaches gradient all-reduce as a naive -> bucketed ->
overlapped ladder; see ``grad_overlap.py`` for the full lesson.
"""

from .grad_overlap import (
    VALID_STRATEGIES,
    BucketedGradientReducer,
    BucketPlan,
    GradientReducer,
    NaiveGradientReducer,
    OverlappedGradientReducer,
    make_grad_reducer,
    plan_buckets,
)

__all__ = [
    "VALID_STRATEGIES",
    "BucketPlan",
    "BucketedGradientReducer",
    "GradientReducer",
    "NaiveGradientReducer",
    "OverlappedGradientReducer",
    "make_grad_reducer",
    "plan_buckets",
]

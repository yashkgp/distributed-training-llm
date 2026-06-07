"""Tests for the data-parallel gradient all-reduce ladder.

Two layers of testing:

1. ``plan_buckets`` is a pure function — tested directly on CPU with no
   distributed init (runs in normal CI, no markers).

2. The reducers are tested for end-to-end correctness across a real (gloo)
   data-parallel group spun up across CPU processes. This proves the headline
   claim: the bucketed and overlapped rungs produce gradients numerically
   identical to the naive baseline and to a hand-computed cross-rank average.
   These spawn processes and run for ~1s, so they are marked ``slow`` (but NOT
   ``gpu``/``multigpu`` — they must run in CPU CI, which is the only place this
   optimization can be exercised on a machine without NVIDIA hardware).

The reducers are driven directly here rather than through ``HybridParallelTrainer``
because ``trainer.train_step`` is hard-wired to CUDA.
"""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from hybrid_parallelism.communication import (
    BucketedGradientReducer,
    NaiveGradientReducer,
    OverlappedGradientReducer,
    make_grad_reducer,
    plan_buckets,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _ParamBag(nn.Module):
    """A module with parameters of exactly the sizes we ask for (fp32, CPU)."""

    def __init__(self, sizes):
        super().__init__()
        self.ps = nn.ParameterList([nn.Parameter(torch.zeros(s)) for s in sizes])


def _bytes_to_mb(n_bytes: float) -> float:
    return n_bytes / (1024 * 1024)


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ===========================================================================
# plan_buckets — pure CPU unit tests (no markers)
# ===========================================================================

class TestPlanBuckets:
    def test_every_trainable_param_in_exactly_one_bucket(self):
        model = _ParamBag([100, 100, 100])
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=1.0)

        seen = [p for plan in plans for p in plan.params]
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(seen) == len(trainable)
        # identity, exactly once
        for p in trainable:
            assert sum(1 for q in seen if q is p) == 1

    def test_frozen_params_excluded(self):
        model = _ParamBag([100, 100, 100])
        model.ps[1].requires_grad = False
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=1.0)

        seen = [p for plan in plans for p in plan.params]
        assert all(p is not model.ps[1] for p in seen)
        assert len(seen) == 2

    def test_reverse_registration_order(self):
        # Backward produces last-registered gradients first, so bucket 0 must
        # start from the LAST trainable parameter.
        model = _ParamBag([10, 20, 30])
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=1.0)
        last_param = list(model.parameters())[-1]
        assert plans[0].params[0] is last_param

    def test_offsets_are_contiguous_and_cover_the_buffer(self):
        model = _ParamBag([10, 20, 30, 40])
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=1.0)
        for plan in plans:
            cursor = 0
            for p, (start, end) in zip(plan.params, plan.offsets):
                assert start == cursor          # contiguous, no gaps/overlap
                assert end - start == p.numel()
                cursor = end
            assert cursor == plan.numel          # offsets fill the whole buffer

    def test_controlled_bucket_count(self):
        # Three 100-element fp32 tensors = 400 bytes each. A ~1000-byte cap fits
        # two per bucket -> [p2, p1] then [p0] in reverse order = 2 buckets.
        model = _ParamBag([100, 100, 100])
        cap_mb = _bytes_to_mb(1000)
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=cap_mb)
        assert len(plans) == 2
        assert len(plans[0].params) == 2
        assert len(plans[1].params) == 1

    def test_oversized_tensor_gets_its_own_bucket(self):
        # The 500-element tensor (2000 bytes) exceeds a ~1000-byte cap and must
        # sit alone rather than being split.
        model = _ParamBag([100, 500])
        cap_mb = _bytes_to_mb(1000)
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=cap_mb)
        # reverse order: the big one (ps[1]) comes first and lands alone.
        assert plans[0].params[0] is model.ps[1]
        assert len(plans[0].params) == 1

    def test_mixed_dtype_not_coalesced(self):
        model = _ParamBag([100, 100])
        model.ps[0].data = model.ps[0].data.to(torch.float64)
        plans = plan_buckets(list(model.parameters()), bucket_size_mb=1.0)
        # Different dtypes cannot share a flat buffer -> at least two buckets,
        # and no bucket mixes dtypes.
        assert len(plans) == 2
        for plan in plans:
            assert len({p.dtype for p in plan.params}) == 1


def test_make_grad_reducer_rejects_unknown_strategy():
    model = _ParamBag([4])
    with pytest.raises(ValueError):
        make_grad_reducer("nope", model, dp_group=None, dp_size=1)


def test_factory_builds_each_rung():
    model = _ParamBag([4])
    assert isinstance(make_grad_reducer("naive", model, None, 1), NaiveGradientReducer)
    assert isinstance(make_grad_reducer("bucketed", model, None, 1), BucketedGradientReducer)
    assert isinstance(make_grad_reducer("overlapped", model, None, 1), OverlappedGradientReducer)


# ===========================================================================
# Multi-process gloo equivalence (slow, CPU)
# ===========================================================================

IN_DIM, HIDDEN, OUT_DIM, BATCH = 32, 64, 16, 8


def _equivalence_worker(rank, world_size, port, bucket_mb, error_queue):
    """Run all three rungs and assert they equal the manual cross-rank average."""
    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
            RANK=str(rank), WORLD_SIZE=str(world_size),
        )
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        group = dist.new_group(list(range(world_size)))

        torch.manual_seed(0)  # identical init on every rank
        model = nn.Sequential(
            nn.Linear(IN_DIM, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, OUT_DIM),
        )
        gen = torch.Generator().manual_seed(100 + rank)  # distinct data per rank
        x = torch.randn(BATCH, IN_DIM, generator=gen)
        y = torch.randn(BATCH, OUT_DIM, generator=gen)
        criterion = nn.MSELoss()

        def backward_fresh():
            model.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()

        def flat():
            return torch.cat([p.grad.reshape(-1) for p in model.parameters()])

        # Reference: manual average of local grads across ranks.
        backward_fresh()
        reference = flat().clone()
        dist.all_reduce(reference, group=group)
        reference.div_(world_size)

        for strategy in ("naive", "bucketed", "overlapped"):
            reducer = make_grad_reducer(strategy, model, group, world_size, bucket_mb)
            reducer.start_step()
            reducer.set_require_sync(True)
            backward_fresh()
            reducer.reduce_gradients()
            got = flat()
            assert torch.allclose(got, reference, atol=1e-6), (
                f"rank {rank}: {strategy} != manual average "
                f"(max abs diff {(got - reference).abs().max().item():.3e})"
            )

        dist.barrier(group=group)
        dist.destroy_process_group()
        error_queue.put(None)
    except Exception as exc:  # surface failures to the parent
        error_queue.put(f"rank {rank}: {type(exc).__name__}: {exc}")
        raise


@pytest.mark.slow
@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo backend unavailable")
@pytest.mark.parametrize("bucket_mb", [0.001, 100.0], ids=["many_buckets", "one_bucket"])
def test_all_rungs_match_manual_average(bucket_mb):
    """Naive, bucketed, and overlapped must all equal the hand-computed average."""
    world_size = 2
    ctx = mp.get_context("spawn")
    error_queue = ctx.Queue()
    # All ranks must rendezvous on the same port; compute it once.
    port = _free_port()
    procs = [
        ctx.Process(target=_equivalence_worker,
                    args=(rank, world_size, port, bucket_mb, error_queue))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)

    errors = [error_queue.get() for _ in range(world_size)]
    failures = [e for e in errors if e is not None]
    assert not failures, "\n".join(failures)
    for p in procs:
        assert p.exitcode == 0

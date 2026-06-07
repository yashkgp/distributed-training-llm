"""
Data-parallel gradient synchronization, taught as a three-rung ladder.

When you train with data parallelism (DP), every replica computes gradients on a
different slice of the batch, then the replicas must *average* their gradients so
that every replica takes the same optimizer step. That average is an all-reduce
over the DP process group. How you perform it has a large effect on throughput.

This file presents the same correct result computed three ways, from the obvious
implementation to the one real frameworks ship, so you can read them top-to-bottom
and see exactly what each rung fixes. Flip between them with the
``grad_reduce_strategy`` config flag and benchmark each one.

    Rung 0  NaiveGradientReducer      one all-reduce per parameter, after backward
    Rung 1  BucketedGradientReducer   coalesce grads into a few big buffers
    Rung 2  OverlappedGradientReducer fire each bucket async *during* backward

Why it matters — a picture of the step timeline
------------------------------------------------
``B`` = backward compute for a layer, ``A`` = all-reduce of its gradients.
Time flows left to right.

  Rung 0/1 (synchronous: all communication happens *after* backward finishes)

      backward:  B B B B B B
      comm:                  A A A A          <- GPU sits idle during all of this
                 |<-- compute -->|<-- comm -->|

  Rung 2 (overlapped: a layer's gradients are reduced while earlier layers
          are still computing their backward)

      backward:  B B B B B B
      comm:        A   A   A   A              <- comm hides behind compute
                 |<------ compute ~= step ------>|

The total work (bytes moved) is identical on every rung. Rung 1 removes the
*per-collective* overhead (kernel launch + network latency, paid once per
all-reduce) by issuing a handful of large collectives instead of one tiny
collective per parameter. Rung 2 removes the *serialization* by overlapping the
collectives with the backward pass that is still running.

The three concepts you are learning
-----------------------------------
1. Bucketing: pack many small gradient tensors into one contiguous buffer so a
   single collective moves them all. (Rungs 1 and 2.)
2. Asynchronous collectives: ``dist.all_reduce(..., async_op=True)`` returns a
   work handle immediately; you ``.wait()`` on it later, letting compute proceed
   in the meantime. (Rung 2.)
3. Autograd hooks: ``Tensor.register_post_accumulate_grad_hook`` fires the moment
   a parameter's ``.grad`` is finished being accumulated *during* the backward
   pass — exactly when that gradient is ready to be communicated. (Rung 2.)

Future rungs (not implemented here, noted so you know the ladder continues):
  * ZeRO / reduce-scatter: instead of all-reduce (every rank ends up with the
    full averaged gradient), reduce-scatter so each rank keeps only its shard,
    then all-gather parameters after the optimizer step. Halves gradient traffic
    and shards optimizer state. Needs NCCL (gloo's CPU reduce-scatter is
    unreliable), so it is a GPU-only extension.
  * Overlapping under pipeline parallelism, where backward is interleaved across
    micro-batches and the "only sync on the last micro-batch" rule below needs to
    hook the schedule's final-backward boundary instead.

Every reducer here takes the DP process group and size *directly* (not via the
global ParallelState singleton) so the classes are self-contained and can be unit
tested with a plain ``nn.Module`` and a gloo group — see ``tests/test_grad_overlap.py``
and ``scripts/demo_grad_overlap.py``.
"""

import contextlib
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

# ============================================================================
# Bucket planning (shared by rungs 1 and 2)
# ============================================================================

@dataclass
class BucketPlan:
    """A static description of one bucket: which params go in it and where.

    A bucket is a single flat buffer that several gradients are copied into so
    they can be all-reduced together. ``offsets[i]`` is the ``(start, end)`` slice
    of the flat buffer that ``params[i]``'s gradient occupies.

    This is pure data — it holds no tensors and allocates nothing — so it is cheap
    to build, easy to print (the demo does), and trivial to unit test.
    """

    index: int                          # position of this bucket in the plan
    params: list[nn.Parameter]          # params assigned here, in fill order
    offsets: list[tuple[int, int]]      # (start, end) into the flat buffer, parallel to params
    numel: int                          # total elements across all params
    dtype: torch.dtype                  # shared dtype of the bucket buffer
    device: torch.device                # shared device of the bucket buffer

    @property
    def num_bytes(self) -> int:
        return self.numel * torch.empty(0, dtype=self.dtype).element_size()


def plan_buckets(
    params: list[nn.Parameter],
    bucket_size_mb: float,
) -> list[BucketPlan]:
    """Group parameters into byte-capped buckets.

    Three rules, each with a reason worth understanding:

    1. **Reverse registration order.** ``model.parameters()`` yields parameters
       roughly in forward order, but the backward pass produces gradients in the
       *opposite* order (last layer first). We iterate in reverse so that a bucket
       fills up contiguously as backward proceeds — which lets rung 2 launch a
       bucket's all-reduce as early as possible. (This is exactly why PyTorch DDP
       builds its buckets in reverse too.)

    2. **Never mix dtype/device in one buffer.** A flat buffer has a single dtype
       and device, so a change in either forces a new bucket (matters for mixed
       BF16/FP32 parameters).

    3. **Never split a single tensor.** A parameter larger than the cap gets its
       own oversized bucket rather than being chopped across two buffers.

    Args:
        params: the model parameters (any iterable order; we filter + reverse).
        bucket_size_mb: soft cap per bucket in MiB. Smaller -> more, smaller
            collectives that can start earlier; larger -> fewer, bigger ones.

    Returns:
        Buckets in the order they should be launched/waited on.
    """
    cap_bytes = int(bucket_size_mb * 1024 * 1024)

    # Only parameters that receive gradients participate; iterate last-to-first.
    ordered = [p for p in reversed(list(params)) if p.requires_grad]

    plans: list[BucketPlan] = []
    cur_params: list[nn.Parameter] = []
    cur_offsets: list[tuple[int, int]] = []
    cur_numel = 0
    cur_bytes = 0
    cur_key: tuple[torch.dtype, torch.device] | None = None

    def flush() -> None:
        nonlocal cur_params, cur_offsets, cur_numel, cur_bytes, cur_key
        if cur_params:
            plans.append(
                BucketPlan(
                    index=len(plans),
                    params=cur_params,
                    offsets=cur_offsets,
                    numel=cur_numel,
                    dtype=cur_key[0],
                    device=cur_key[1],
                )
            )
        cur_params, cur_offsets = [], []
        cur_numel, cur_bytes, cur_key = 0, 0, None

    for p in ordered:
        key = (p.dtype, p.device)
        p_numel = p.numel()
        p_bytes = p_numel * p.element_size()

        # Start a new bucket when dtype/device changes, or when adding this param
        # would overflow the cap (but only if the current bucket already holds
        # something — an oversized lone tensor is allowed to exceed the cap).
        if cur_key is not None and (
            key != cur_key or (cur_bytes > 0 and cur_bytes + p_bytes > cap_bytes)
        ):
            flush()

        if cur_key is None:
            cur_key = key

        start = cur_numel
        end = start + p_numel
        cur_params.append(p)
        cur_offsets.append((start, end))
        cur_numel = end
        cur_bytes += p_bytes

    flush()
    return plans


# ============================================================================
# Common interface
# ============================================================================

class GradientReducer:
    """Lifecycle shared by every rung, so the trainer can stay strategy-agnostic.

    The trainer calls, per optimizer step::

        reducer.start_step()                 # once, before the micro-batch loop
        for i, mb in enumerate(micro_batches):
            reducer.set_require_sync(i == last)   # only sync on the final micro-batch
            loss.backward()                  # gradients accumulate; rung 2 may fire here
        reducer.reduce_gradients()           # finish the all-reduce + average

    ``start_step`` and ``set_require_sync`` are no-ops for the synchronous rungs
    (0 and 1) — they only matter for the overlapped rung, which must (a) reset its
    per-step state and (b) avoid reducing partial gradients on the non-final
    micro-batches of a gradient-accumulation step (the equivalent of DDP's
    ``no_sync()`` context).
    """

    #: How many collectives the last ``reduce_gradients`` issued. Purely for
    #: teaching/inspection — the demo prints it to show bucketing's effect.
    num_collectives_last_step: int = 0

    def start_step(self) -> None:
        """Reset any per-step state. No-op unless overridden."""

    def set_require_sync(self, flag: bool) -> None:
        """Enable/disable gradient sync for the current micro-batch. No-op unless overridden."""

    def reduce_gradients(self) -> None:
        """Average gradients across the DP group, in place on each ``param.grad``."""
        raise NotImplementedError


# ============================================================================
# Rung 0 — Naive: one all-reduce per parameter (this is what the repo did)
# ============================================================================

class NaiveGradientReducer(GradientReducer):
    """The obvious approach: loop over parameters, all-reduce each one.

    It is correct and easy to read, which is why it is the natural first
    implementation. The problem is throughput: a model has hundreds to thousands
    of parameters, and every ``dist.all_reduce`` pays a fixed cost (a kernel
    launch and a network round-trip latency) *regardless of tensor size*. Firing
    one tiny collective per parameter drowns the real data transfer in that fixed
    overhead. And because this runs after the whole backward finishes, none of it
    overlaps with compute.

    Rungs 1 and 2 fix those two problems in turn.
    """

    def __init__(self, params, dp_group, dp_size: int):
        self.params = [p for p in params if p.requires_grad]
        self.dp_group = dp_group
        self.dp_size = dp_size

    def reduce_gradients(self) -> None:
        count = 0
        for p in self.params:
            if p.grad is None:
                continue
            # SUM across replicas, then divide by the number of replicas == mean.
            dist.all_reduce(p.grad, group=self.dp_group)
            p.grad.div_(self.dp_size)
            count += 1
        self.num_collectives_last_step = count


# ============================================================================
# Rung 1 — Bucketed: coalesce gradients, one all-reduce per bucket
# ============================================================================

class BucketedGradientReducer(GradientReducer):
    """Pack many gradients into a few big buffers and reduce those.

    Same bytes on the wire as rung 0, but instead of ``N`` collectives (one per
    parameter) we issue only ``len(buckets)`` of them — typically a handful. That
    amortizes the per-collective launch/latency overhead and lets the network move
    one large, bandwidth-efficient message per bucket instead of many tiny ones.

    What it does *not* yet do: overlap. ``reduce_gradients`` still runs after the
    full backward pass, so the GPU is idle during communication. That is rung 2.
    """

    def __init__(self, params, dp_group, dp_size: int, bucket_size_mb: float = 25):
        self.dp_group = dp_group
        self.dp_size = dp_size
        self.bucket_plans = plan_buckets(list(params), bucket_size_mb)

    def reduce_gradients(self) -> None:
        count = 0
        for plan in self.bucket_plans:
            # Copy each ready gradient into its slice of one flat buffer.
            # `reshape(-1)` (not `view`) tolerates non-contiguous gradients.
            buf = torch.zeros(plan.numel, dtype=plan.dtype, device=plan.device)
            present: list[tuple[nn.Parameter, int, int]] = []
            for p, (start, end) in zip(plan.params, plan.offsets, strict=True):
                if p.grad is None:
                    continue
                buf[start:end].copy_(p.grad.reshape(-1))
                present.append((p, start, end))

            if not present:
                continue  # nothing in this bucket has a gradient this step

            # One collective for the whole bucket, then scatter the averaged
            # result back into each parameter's .grad.
            dist.all_reduce(buf, group=self.dp_group)
            buf.div_(self.dp_size)
            for p, start, end in present:
                p.grad.copy_(buf[start:end].reshape(p.grad.shape))
            count += 1

        self.num_collectives_last_step = count


# ============================================================================
# Rung 2 — Overlapped: launch each bucket asynchronously during backward
# ============================================================================

class OverlappedGradientReducer(GradientReducer):
    """Overlap communication with the backward pass.

    The idea: a layer's gradients are finished early in the backward pass (the
    last layers' gradients are computed first). There is no reason to wait for the
    *entire* backward to complete before reducing them — we can start a bucket's
    all-reduce the instant its last gradient is ready, while earlier layers are
    still computing theirs.

    Mechanism:
      * We register a ``post_accumulate_grad_hook`` on every parameter. PyTorch
        fires it during backward, right after that parameter's ``.grad`` has been
        fully accumulated.
      * The hook copies the gradient into its bucket buffer and increments a
        ready-counter. When a bucket's counter reaches its parameter count, every
        gradient in it is in place, so we launch an *asynchronous* all-reduce and
        keep a work handle.
      * After backward returns, ``reduce_gradients`` (the "finalize" step) waits
        on each handle and scatters the averaged result back. By then most of the
        transfer has already happened concurrently with compute, so the wait is
        short.

    Requires PyTorch >= 2.1 for ``register_post_accumulate_grad_hook``. (On 2.0
    you would hook each parameter's ``AccumulateGrad`` grad_fn instead, which
    fires slightly before accumulation completes and is fiddlier — we keep the
    clean modern API and pin torch>=2.1.)
    """

    def __init__(self, params, dp_group, dp_size: int, bucket_size_mb: float = 25):
        if not hasattr(torch.Tensor, "register_post_accumulate_grad_hook"):
            raise RuntimeError(
                "OverlappedGradientReducer needs torch>=2.1 for "
                "register_post_accumulate_grad_hook. Use grad_reduce_strategy="
                "'bucketed' or 'naive', or upgrade PyTorch."
            )

        self.dp_group = dp_group
        self.dp_size = dp_size
        self.bucket_plans = plan_buckets(list(params), bucket_size_mb)

        # Per-bucket runtime state, reset each step by start_step().
        n = len(self.bucket_plans)
        self._buffers: list[torch.Tensor | None] = [None] * n
        self._handles: list[dist.Work | None] = [None] * n
        self._ready: list[int] = [0] * n

        # Map each parameter to (bucket index, start, end). Keyed by id() because
        # tensors use elementwise __eq__, which makes them awkward dict keys.
        self._param_loc: dict[int, tuple[int, int, int]] = {}
        self._params: list[nn.Parameter] = []
        for plan in self.bucket_plans:
            for p, (start, end) in zip(plan.params, plan.offsets, strict=True):
                self._param_loc[id(p)] = (plan.index, start, end)
                self._params.append(p)

        # During gradient accumulation we only want to reduce on the final
        # micro-batch; until then hooks just let .grad accumulate.
        self._require_sync = True

        self._hook_handles = [
            p.register_post_accumulate_grad_hook(self._on_grad_ready)
            for p in self._params
        ]

    # -- called by the trainer around the micro-batch loop --------------------

    def start_step(self) -> None:
        """Clear per-step state before a new optimizer step's backward passes."""
        for i in range(len(self.bucket_plans)):
            self._buffers[i] = None
            self._handles[i] = None
            self._ready[i] = 0

    def set_require_sync(self, flag: bool) -> None:
        self._require_sync = bool(flag)

    # -- the autograd hook (fires during backward) ---------------------------

    def _on_grad_ready(self, param: torch.Tensor) -> None:
        # Skip on non-final micro-batches (accumulate only) and when there is no
        # one to reduce with.
        if not self._require_sync or self.dp_size <= 1:
            return

        bidx, start, end = self._param_loc[id(param)]
        plan = self.bucket_plans[bidx]

        # Allocate the bucket buffer lazily, using the real grad dtype/device.
        if self._buffers[bidx] is None:
            self._buffers[bidx] = torch.zeros(
                plan.numel, dtype=param.grad.dtype, device=param.grad.device
            )

        self._buffers[bidx][start:end].copy_(param.grad.reshape(-1))
        self._ready[bidx] += 1

        # Once every gradient in this bucket has landed, fire its all-reduce now
        # — overlapping with the backward of the layers still to come.
        if self._ready[bidx] == len(plan.params):
            self._handles[bidx] = dist.all_reduce(
                self._buffers[bidx], group=self.dp_group, async_op=True
            )

    # -- called by the trainer after backward (the "finalize" step) ----------

    def reduce_gradients(self) -> None:
        count = 0
        for plan in self.bucket_plans:
            bidx = plan.index
            handle = self._handles[bidx]

            if handle is not None:
                # Wait for the async all-reduce we launched during backward, then
                # average and scatter the result back into each .grad.
                handle.wait()
                buf = self._buffers[bidx]
                buf.div_(self.dp_size)
                for p, (start, end) in zip(plan.params, plan.offsets, strict=True):
                    if p.grad is not None:
                        p.grad.copy_(buf[start:end].reshape(p.grad.shape))
                count += 1
            else:
                # Bucket never fired this step (e.g. a parameter in it had no
                # gradient, so the ready-counter never completed). Fall back to a
                # plain per-parameter reduce for whatever gradients do exist —
                # correct, just not overlapped. In a static graph this never runs.
                for p in plan.params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, group=self.dp_group)
                        p.grad.div_(self.dp_size)
                        count += 1

        self.num_collectives_last_step = count

    def __del__(self):
        # Be tidy if a reducer is discarded (e.g. rebuilt across runs in tests).
        for h in getattr(self, "_hook_handles", []):
            with contextlib.suppress(Exception):
                h.remove()


# ============================================================================
# Factory
# ============================================================================

VALID_STRATEGIES = ("naive", "bucketed", "overlapped")


def make_grad_reducer(
    strategy: str,
    model: nn.Module,
    dp_group,
    dp_size: int,
    bucket_size_mb: float = 25,
) -> GradientReducer:
    """Build the reducer for a given ``grad_reduce_strategy``.

    Args:
        strategy: one of ``"naive"``, ``"bucketed"``, ``"overlapped"``.
        model: the (DP-replicated) module whose ``.parameters()`` are synced.
        dp_group: the data-parallel process group to all-reduce over.
        dp_size: number of replicas in that group (the divisor for averaging).
        bucket_size_mb: bucket cap for the bucketed/overlapped rungs.
    """
    params = list(model.parameters())
    if strategy == "naive":
        return NaiveGradientReducer(params, dp_group, dp_size)
    if strategy == "bucketed":
        return BucketedGradientReducer(params, dp_group, dp_size, bucket_size_mb)
    if strategy == "overlapped":
        return OverlappedGradientReducer(params, dp_group, dp_size, bucket_size_mb)
    raise ValueError(
        f"Unknown grad_reduce_strategy {strategy!r}; expected one of {VALID_STRATEGIES}."
    )

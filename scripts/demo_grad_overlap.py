#!/usr/bin/env python
"""
A guided walk through data-parallel gradient sync — run it and learn by watching.

This is a *runnable lesson*. It starts a small real data-parallel group on the
CPU (the ``gloo`` backend — no GPU needed) and then walks the same problem from
the obvious solution to the one real frameworks ship, one improvement at a time:

    STEP 1  naive       all-reduce each parameter on its own
    STEP 2  bucketed    pack the gradients, reduce them together
    STEP 3  overlapped  start reducing during the backward pass

At each step it states the problem you just hit, applies one fix, checks that
the answer didn't change, and asks the question that motivates the next step —
the way you'd actually discover this. The matching code is in
``hybrid_parallelism/communication/grad_overlap.py``.

Run it:

    python scripts/demo_grad_overlap.py                 # 2 replicas
    python scripts/demo_grad_overlap.py --world-size 4  # 4 replicas
    python scripts/demo_grad_overlap.py --bucket-mb 1.0 # bigger buckets -> fewer

Honest note on wall-clock: on one machine gloo talks to itself over loopback,
which has almost no latency to hide — so here you can *see* the schedule change
(and prove correctness), but the actual speedup needs a real multi-GPU
interconnect with NCCL. That benchmark lives in ``scripts/benchmark.py``.
"""

import argparse
import os
import socket
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

# Make the package importable when run as a plain script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hybrid_parallelism.communication import make_grad_reducer, plan_buckets  # noqa: E402


IN_DIM, HIDDEN, OUT_DIM, BATCH = 64, 128, 32, 8


def build_model() -> nn.Module:
    """A small MLP — enough parameters to form a few buckets."""
    return nn.Sequential(
        nn.Linear(IN_DIM, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, OUT_DIM),
    )


def _flatten_grads(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank: int, world_size: int, port: int, bucket_mb: float) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    group = dist.new_group(list(range(world_size)))

    # Only the first replica narrates, so the lesson reads top-to-bottom.
    def say(*lines: str) -> None:
        if rank == 0:
            for line in lines:
                print(line)

    # Identical initial weights on every replica...
    torch.manual_seed(0)
    model = build_model()

    # ...but a different data slice per replica, so local gradients differ and
    # the averaging actually has something to do.
    gen = torch.Generator().manual_seed(100 + rank)
    x = torch.randn(BATCH, IN_DIM, generator=gen)
    y = torch.randn(BATCH, OUT_DIM, generator=gen)
    criterion = nn.MSELoss()

    def backward_fresh() -> None:
        model.zero_grad(set_to_none=True)
        criterion(model(x), y).backward()

    # ----- the setup -----------------------------------------------------
    say(
        "=" * 70,
        "  Data-parallel gradient sync, learned one improvement at a time",
        "=" * 70,
        "",
        f"We have {world_size} model replicas (here: CPU processes talking over gloo).",
        "Every replica holds the SAME weights but trains on a DIFFERENT slice of",
        "the batch — so after backward, each replica has a DIFFERENT gradient.",
        "Before the optimizer can step, the replicas must agree on the *average*",
        "gradient. That averaging is an all-reduce. Our whole job is to make it",
        "fast without changing the answer.",
        "",
        "This model has these gradient tensors (the things we must sync):",
    )
    for name, p in model.named_parameters():
        say(f"    {name:<10} shape {tuple(p.shape)!s:<12} = {p.numel():>6,} numbers")
    n_tensors = sum(1 for _ in model.parameters())
    say(f"  -> {n_tensors} separate tensors to get across the network.", "")

    # The hand-computed answer we will hold every step to.
    backward_fresh()
    reference = _flatten_grads(model).clone()
    dist.all_reduce(reference, group=group)
    reference.div_(world_size)

    def run(strategy: str):
        reducer = make_grad_reducer(strategy, model, group, world_size, bucket_mb)
        reducer.start_step()
        reducer.set_require_sync(True)
        backward_fresh()
        reducer.reduce_gradients()
        matches = torch.allclose(_flatten_grads(model), reference, atol=1e-6)
        assert matches, f"[rank {rank}] {strategy} changed the answer!"
        return reducer.num_collectives_last_step, matches

    counts = {}

    # ----- STEP 1 --------------------------------------------------------
    say(
        "-" * 70,
        "STEP 1 - The obvious way: all-reduce each parameter on its own",
        "-" * 70,
    )
    counts["naive"], ok = run("naive")
    say(
        f"  Issued {counts['naive']} all-reduce calls - one per tensor. Answer correct: {ok}.",
        "",
        "  The catch: every collective pays a fixed cost (a kernel launch + a",
        "  network round-trip) no matter how tiny the tensor. A real model has",
        "  hundreds of parameters, so that fixed cost piles up and the tiny",
        "  messages waste bandwidth.",
        "  Question: can we move the SAME data in FEWER calls?",
        "",
    )

    # ----- STEP 2 --------------------------------------------------------
    say(
        "-" * 70,
        "STEP 2 - Bucketing: pack the gradients, then reduce them together",
        "-" * 70,
        "  Idea: copy several gradients into one flat buffer and all-reduce the",
        "  buffer once. Same bytes, far fewer collectives. Here's the packing",
        f"  plan for a {bucket_mb} MiB bucket cap (filled in REVERSE order, because",
        "  backward produces the last layer's gradients first):",
    )
    for plan in plan_buckets(list(model.parameters()), bucket_mb):
        say(f"    bucket {plan.index}: {len(plan.params)} tensor(s), "
            f"{plan.numel:>6,} numbers ({plan.num_bytes / 1024:.1f} KiB)")
    counts["bucketed"], ok = run("bucketed")
    say(
        "",
        f"  Issued {counts['bucketed']} all-reduce calls instead of {counts['naive']}. "
        f"Same gradients? {ok}.",
        "",
        "  Fewer, bigger messages - better. But notice WHEN it runs: only after",
        "  the entire backward pass has finished. The device computes, then sits",
        "  idle while the network works, then steps. Two phases, back to back.",
        "  Question: can we make the network work WHILE backward is still going?",
        "",
    )

    # ----- STEP 3 --------------------------------------------------------
    say(
        "-" * 70,
        "STEP 3 - Overlap: start each bucket's all-reduce DURING backward",
        "-" * 70,
        "  Backward computes the LAST layer's gradients first. There's no reason",
        "  to wait for the whole pass to finish before sending them. The moment a",
        "  bucket's gradients are all ready, we fire its all-reduce asynchronously",
        "  and keep computing the earlier layers. A per-parameter autograd hook",
        "  (register_post_accumulate_grad_hook) is what tells us 'this gradient",
        "  is ready' at exactly the right instant.",
    )
    counts["overlapped"], ok = run("overlapped")
    say(
        "",
        f"  Still {counts['overlapped']} collectives, still the same gradients ({ok}) - but now",
        "  they overlap the backward compute instead of waiting for it. On a real",
        "  multi-GPU interconnect that hides most of the comm time behind compute.",
        "  (On this one machine, loopback has no latency to hide, so the win here",
        "  is the schedule you can see above, not the wall clock.)",
        "",
    )

    # ----- recap ---------------------------------------------------------
    say(
        "=" * 70,
        "  What we learned",
        "=" * 70,
        f"  {'strategy':<12}{'collectives':>12}   the idea",
        f"  {'naive':<12}{counts['naive']:>12}   one per parameter (the baseline)",
        f"  {'bucketed':<12}{counts['bucketed']:>12}   coalesced -> fewer, bigger messages",
        f"  {'overlapped':<12}{counts['overlapped']:>12}   fired during backward -> hidden behind compute",
        "",
        "  Every step produced the EXACT same averaged gradient: we only changed",
        "  the communication SCHEDULE, never the math.",
        "",
        "  Read the code:  hybrid_parallelism/communication/grad_overlap.py",
        "  The next rung (reduce-scatter / ZeRO) is described in that file's",
        "  docstring - a good exercise once this clicks.",
        "",
    )

    dist.barrier(group=group)
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=2,
                        help="number of data-parallel CPU processes (model replicas)")
    parser.add_argument("--bucket-mb", type=float, default=0.05,
                        help="bucket size cap in MiB (small -> more buckets)")
    args = parser.parse_args()

    print(f"Starting {args.world_size} replicas on CPU via gloo "
          f"(bucket cap {args.bucket_mb} MiB)...\n")
    mp.spawn(
        _worker,
        args=(args.world_size, _free_port(), args.bucket_mb),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()

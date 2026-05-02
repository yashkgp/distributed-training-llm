# Building hybrid parallelism from scratch

A few months ago I sat down to answer what I thought was a simple question: what, exactly, does "tensor parallelism" do on the backward pass?

I'd read the Megatron paper. I'd read the GPipe paper. I'd nodded along at a dozen talks. And then I tried to sketch the autograd graph for a single `ColumnParallelLinear` followed by a `RowParallelLinear` on a whiteboard and realized I had no idea where the all-reduce lived, why there wasn't one between the two layers, and what the backward pass was doing with the gradients. I had a vibes-level understanding and I was pretending it was knowledge.

So I built it. Five parallelism strategies (DP, TP, PP, SP, EP) composed on top of bare `torch.distributed`. No DeepSpeed, no FSDP, no Megatron import. About 10k lines, 4-8 GPUs locally or whatever you can afford on AWS. Code: [github.com/yashkgp/distributed-training-llm](https://github.com/yashkgp/distributed-training-llm).

This is the short version of what I learned.

## The mental model: a 3D mesh

Once you have more than one axis of parallelism, every GPU has a *coordinate*, not a rank. You arrange them in a mesh:

```
     DP (data parallel, 2)
       ↑
       │   PP (pipeline, 2)
       │  ↗
       │ ↗
       └─────────→ TP (tensor parallel, 2)

8 GPUs, arranged as DP=2 × TP=2 × PP=2
```

Global rank 0 lives at `(dp=0, tp=0, pp=0)`. Global rank 7 lives at `(dp=1, tp=1, pp=1)`. When you issue a collective you don't hit all 8 GPUs; you hit the *group* that shares all coordinates except one. A TP all-reduce at rank 0 talks to rank 1. A DP all-reduce at rank 0 talks to rank 4. A PP send from rank 0 goes to rank 2. These groups are precomputed once at startup and stashed in a singleton ([`parallel_state.py`](../hybrid_parallelism/parallel_state.py)).

That's it. That's most of the framework. Pick the axis, pick the collective. Everything downstream (attention, MLP, LayerNorm, MoE, the pipeline schedule) is some particular choice of axis and collective.

## Tensor parallelism: where I had it backwards

Here's the thing that tripped me up for a week.

A transformer block, ignoring residuals and norms, is roughly two matmul pairs: QKV projection then attention output projection in attention, then up-projection then down-projection in the MLP. If you split each linear layer across TP ranks the obvious way, every one of them needs an all-reduce on the output to reconstruct the full tensor. Four all-reduces per block. Way too much wire.

Megatron's trick is to alternate **column-parallel** and **row-parallel** layers so the output partitioning of one matches the input partitioning the next one wants. The intermediate tensor never gets reconstructed at all.

Column-parallel splits the output dimension. Each GPU holds a slice of `W` columns, computes `Y_i = X @ W_i`, ends up with a shard of the output.

Row-parallel splits the input dimension. Each GPU holds a slice of `W` rows, takes a shard of the input, computes a partial sum, ranks all-reduce to fuse.

So a column-then-row pair is:

```
X (full, replicated)
  → ColumnParallel → Y_i  (sharded on output dim, no comm)
  → RowParallel    → partial sum
  → all-reduce     → Z   (full, replicated)
```

One all-reduce per MLP, one per attention. Not four.

The part that confused me: if column's output is *sharded* and row's input expects a *sharded* input, where does the handoff happen? Answer: it just... does. There's no reshuffle. Column's output layout is exactly row's input layout by construction. The interesting work is in the *autograd*, not the forward pass.

Look at the wrappers ([`tensor_parallel.py`](../hybrid_parallelism/layers/tensor_parallel.py)):

```python
class _CopyToModelParallelRegion(torch.autograd.Function):
    """Forward: identity. Backward: all-reduce across TP group."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_output):
        dist.all_reduce(grad_output, group=tp_group)
        return grad_output


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """Forward: all-reduce. Backward: identity."""

    @staticmethod
    def forward(ctx, x):
        dist.all_reduce(x, group=tp_group)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output
```

That's the whole trick. The forward all-reduce at the end of the row-parallel layer is paired with an *identity* backward, because each TP rank already computes the right gradient for its local shard of the weights. The identity forward at the start of the column-parallel layer is paired with an all-reduce *backward*, because the input was replicated, so each rank's contribution to the input gradient has to be summed.

The first time I drew this out I had it backwards. I was convinced column-parallel needed a forward all-reduce too. It doesn't. The output is sharded on purpose, and the next layer wants it that way.

## Pipeline parallelism: bubbles, and why 1F1B matters

Pipeline parallelism splits the model *vertically*. Stage 0 holds layers 0-11, stage 1 holds 12-23, etc. Activations flow forward, gradients flow back. Whenever a stage is waiting for its neighbors, it's idle. Those idle regions are called **bubbles**.

The naive schedule is GPipe: run all forward passes for all micro-batches, then all backward passes.

```
GPipe (4 stages, 4 micro-batches; F = forward, B = backward):

Stage 0: F0 F1 F2 F3 .  .  .  B3 B2 B1 B0
Stage 1: .  F0 F1 F2 F3 .  .  B3 B2 B1 B0 .
Stage 2: .  .  F0 F1 F2 F3 B3 B2 B1 B0 .  .
Stage 3: .  .  .  F0 F1 F2 B2 B1 B0 .  .  .
```

Bubble ratio is `(pp_size - 1) / num_micro_batches`. Want a smaller bubble? Crank up the micro-batches. The cost is that you're storing activations for *every* micro-batch at *every* stage simultaneously, and your memory plan explodes.

**1F1B** is the fix. After a warm-up phase that fills the pipeline, you interleave one forward and one backward per step. Activations are released as soon as their backward runs, so each stage holds at most `pp_size` activations instead of `num_micro_batches × pp_size`.

```
1F1B (same setup):

Stage 0: F0 F1 F2 F3 B0 F4 B1 F5 B2 B3 B4 B5
Stage 1: .  F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 B4
Stage 2: .  .  F0 F1 B0 F2 B1 F3 B2 F4 B3 F5
Stage 3: .  .  .  F0 B0 F1 B1 F2 B2 F3 B3 F4
```

Same bubble. Much less memory. The implementation is fiddlier than it looks, because each stage's warm-up length is `pp_size - pp_rank - 1`, so the rank index threads through the schedule loop ([`schedule.py:222`](../hybrid_parallelism/pipeline/schedule.py)).

There's a constraint I forgot on my first run: you need `num_micro_batches >= pp_size` or the pipeline never fully fills and the bubble swallows your throughput. The config validator catches this up front now ([`config.py:84`](../hybrid_parallelism/config.py)). It did not catch this up front the first time I ran it. The first time I ran it I got 3% MFU and spent an evening blaming NCCL.

## Sequence parallelism: the memory hiding in LayerNorm

This one I didn't appreciate until I stared at activation-memory profiles.

Tensor parallelism splits the linear layers, but LayerNorm, Dropout, and the residual adds still operate on the full `[batch, seq, hidden]` activation on every TP rank. For long sequences those activations are huge, often bigger than the weights they feed.

Sequence parallelism notices that LayerNorm is per-position: position `i`'s statistics depend only on position `i`. So you split the *sequence* dimension across TP ranks, and each rank's LayerNorm only touches its own slice. Activation memory in those layers drops by `1/tp_size`.

The catch is that the layers after the norm (attention, MLP) need the full sequence. So just before attention you all-gather along the sequence axis, and right after you reduce-scatter back:

```
[B, S/tp, H] --LN-->            [B, S/tp, H]
             --all-gather S-->  [B, S,    H]
             --attention-->     [B, S,    H]
             --reduce-scatter--> [B, S/tp, H]
             --residual + LN--> [B, S/tp, H]
```

At first glance gather + scatter looks expensive. But the total bytes on the wire is the same as the all-reduce that TP alone would have done; the gather/scatter pair is just an all-reduce split into its two halves. You save the activation memory for nothing. I didn't believe this either, so I benchmarked it: 7B model, seq=2048, TP=2, activations on the LN path dropped from ~24 GB to ~12 GB per GPU, throughput within noise. ([`sequence_parallel.py`](../hybrid_parallelism/layers/sequence_parallel.py).)

## MoE: two all-to-alls and a lot of bookkeeping

MoE is the odd one out. Each token picks `top_k` experts; experts are sharded across EP ranks. You need two all-to-alls: one to dispatch each token to the rank holding its expert, one to bring the results back.

```
Tokens per rank      Experts per rank        Results per rank
    ↓                    ↓                          ↑
 [dispatch] → all-to-all → [local compute] → all-to-all → [combine]
```

Two sharp edges I hit:

1. You have to send the token tensor *and* the matching routing metadata (expert IDs, gate weights) through the all-to-all in lockstep. Forget the metadata and tokens arrive at the wrong expert silently. ([`moe.py:496`](../hybrid_parallelism/layers/moe.py).)
2. Capacity. Each expert has a max number of tokens it'll accept per batch; exceed it and tokens get dropped. With `capacity_factor=1.25` this is rare but nonzero, and it interacts with the load-balancing auxiliary loss (`L_aux = N × Σ f_i × P_i`, GShard-style) in ways you'll only notice at scale.

I'm being brief here because honestly MoE was the part of this project I'm least confident about. It works on the toy model. I haven't pushed it hard.

## Stuff I got wrong

In rough order of how silly each one felt afterwards:

- **"ColumnParallel needs a forward all-reduce."** No. The output is supposed to be sharded.
- **Forgot `num_micro_batches >= pp_size`.** See above. 3% MFU, an evening of NCCL spelunking.
- **Thought SP saved memory everywhere.** It saves activation memory specifically in the LN/Dropout/residual path. Weight memory is unchanged. Optimizer state is unchanged.
- **Mixed BF16 and FP16.** They're not interchangeable. BF16 has fp32's dynamic range at half precision; FP16 has more mantissa bits but needs loss scaling. The config now refuses to enable both.
- **Divisibility.** `num_layers % pp_size == 0`, `hidden % tp_size == 0`, `num_heads % tp_size == 0`, `num_experts % ep_size == 0`. Skip any of these and you get a shape mismatch five layers into the forward pass with no helpful traceback. Validate at config load time.

## The bit I'd tell past me

Reading ten parallelism papers is not a substitute for implementing one. The papers tell you what the collectives are. They don't tell you what the autograd graph looks like when two custom `Function` subclasses meet, which is the thing you need to know to debug anything.

So if you want to actually understand this stuff: clone something small, make it work on 4 GPUs, and you'll be wrong about at least three things you thought you understood. The wrongness is most of the value.

Code is [here](https://github.com/yashkgp/distributed-training-llm). If I got something wrong (entirely possible) please open an issue.

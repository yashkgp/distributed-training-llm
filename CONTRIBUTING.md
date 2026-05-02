# Contributing

Thanks for considering a contribution. This project is primarily educational, so PRs that make a concept clearer, fix a bug, or add a useful test are especially welcome.

## Ground rules

- Be respectful. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- Keep PRs focused. One idea per PR is easier to review than five.
- Don't commit secrets, checkpoints, or large binaries. `.gitignore` covers the common cases — if you add a new artifact type, add it there too.
- Match the existing code style (`ruff` enforces most of it).

## Development setup

```bash
git clone https://github.com/yashkgp/distributed-training-llm.git
cd distributed-training-llm

python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
pre-commit install
```

`pip install -e ".[all]"` also pulls AWS, logging, profiling, and visualization extras.

## Running tests

```bash
# CPU-only subset (what CI runs):
pytest tests/ -v -m "not gpu and not multigpu"

# Everything, assuming CUDA is available:
pytest tests/ -v

# Just one file:
pytest tests/test_tensor_parallel.py -v

# With coverage:
pytest tests/ --cov=hybrid_parallelism
```

Tests that need CUDA should be marked `@pytest.mark.gpu`; tests that need more than one GPU use `@pytest.mark.multigpu`. The `conftest.py` collection hook auto-skips both when `torch.cuda.is_available()` is `False`, so you can develop on a laptop without breakage.

## Linting & type-checking

```bash
ruff check hybrid_parallelism/ tests/
ruff format hybrid_parallelism/ tests/
mypy hybrid_parallelism/ --ignore-missing-imports
```

These also run in CI. `pre-commit` will run `ruff --fix` on the files you stage.

## Running training locally

Smoke test on CPU (tiny model, zero parallelism):
```bash
python hybrid_parallelism/train.py \
    --config configs/dev_4gpu.yaml \
    --dp 1 --tp 1 --pp 1
```

On 4 GPUs:
```bash
torchrun --nproc_per_node=4 hybrid_parallelism/train.py \
    --config configs/dev_4gpu.yaml
```

## Branch & PR workflow

1. Fork, then branch from `main`: `git checkout -b feat/my-change`.
2. Commit in small, reviewable chunks with clear messages.
3. Push and open a PR against `main`. Fill in the PR template.
4. CI must be green before review. Fix lint / test failures yourself — don't ask a reviewer to chase them.
5. Expect review on structural PRs to take a few days. Drive-by typo fixes usually land same-day.

## Good first issues

Look for the `good first issue` label. Typical examples:

- Add a test for an edge case in `ParallelState` rank decomposition.
- Improve a docstring or add a concrete usage example.
- Implement an additional pipeline schedule (e.g. interleaved 1F1B).
- Port a benchmark config to a new GPU topology.

## What we probably won't merge

- Refactors that churn style without changing behavior.
- Perf "optimizations" without benchmarks proving they help.
- New framework dependencies (TF, JAX, DeepSpeed). The point of this repo is to implement these ideas ourselves, on bare `torch.distributed`.

If you're unsure whether an idea fits, open a discussion issue before writing code.

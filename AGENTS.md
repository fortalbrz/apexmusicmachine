# AGENTS.md

Guidelines for any agent (human or AI) contributing to this codebase.

> **Operating model.** This is a **non-stop batch process**. A bad instrument,
> ill-conditioned matrix, or non-converging solver must **never** abort the
> run. Recoverable failures are **logged + sentinel-returned**, not raised
> (§4). All routines are **thread-safe** (§5), **parallelism is exploited
> where profitable** (§6), and results are **bitwise-reproducible** through
> controlled RNG (§7).

Style, naming, docstring format, lazy logging, blind-except, legacy `np.random`,
type hints, etc. are enforced by [`ruff.toml`](ruff.toml) — **do not restate
those rules here in prose**.

---

## 1. Philosophy

| Principle | Meaning |
|---|---|
| Mathematical rigour | Derive before coding; cite sources; express maths in LaTeX in docstrings |
| Numerical stability | Guard every singularity (§3); test edge cases exhaustively |
| Resilience | Non-stop batch: log + sentinel + report; never abort one item (§4) |
| Concurrency safety | Pure functions, immutable shared state, guarded caches (§5) |
| Parallelism | Vectorise → GPU-batch → multi-core; results independent of `n_jobs` (§6) |
| Reproducibility | Spawned / counter-based RNG; deterministic under any scheduling (§7) |
| Simplicity | Minimal abstractions; readable over clever; less code = less debt |

---

## 2. Package Management

Use **`uv` only**. Never bare `pip`.

| Action | Command |
|---|---|
| Add dep | `uv add pkg` |
| Add dev dep | `uv add --dev pkg` |
| Upgrade | `uv add --dev pkg --upgrade-package pkg` |
| Run tool | `uv run tool` |

Commit `uv.lock`. Forbidden: `uv pip install`, `@latest`, bare `pip install`.

---

## Detailed sections

| Section | File |
|---|---|
| §3 Mathematical documentation & numerical robustness | [docs/agents/math.md](docs/agents/math.md) |
| §4 Error handling (non-stop batch) | [docs/agents/error-handling.md](docs/agents/error-handling.md) |
| §5 Concurrency & thread safety / §6 Parallel execution | [docs/agents/concurrency.md](docs/agents/concurrency.md) |
| §7 RNG & reproducibility | [docs/agents/rng.md](docs/agents/rng.md) |
| §8 GPU-agnostic backend (`utils.py`) | [docs/agents/gpu.md](docs/agents/gpu.md) |
| §9 Testing | [docs/agents/testing.md](docs/agents/testing.md) |
| §10 Architecture | [docs/agents/architecture.md](docs/agents/architecture.md) |
| §11 Git workflow / §12 CI failure fix order | [docs/agents/git.md](docs/agents/git.md) |

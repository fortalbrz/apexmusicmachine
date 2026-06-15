# CLAUDE.md

All collaboration guidelines for this project live in **[AGENTS.md](AGENTS.md)**.

Tool-enforced conventions are owned by the configs — defer to them, do not
restate their rules in prose:

- [`ruff.toml`](ruff.toml) — formatting, lint, import order, naming,
  Google-style docstrings (`D` + `DOC`), lazy `%`-logging (`G`), blind-except
  (`BLE`), banned legacy `np.random` (`NPY002`), unused args, dead code, etc.
- [`pyproject.toml`](pyproject.toml) — pytest discovery, coverage gate
  (`--cov-fail-under=90`), strict markers, coverage report rules.

## Operating model (one-line reminder)

Non-stop batch: log + sentinel, never abort on one item (AGENTS.md §4).
Pure / immutable / per-worker-RNG for concurrency (§§5, 7). Vectorise →
GPU-batch → multi-core; results must be `n_jobs`-invariant (§6).

## CI failure fix order

`uv run ruff format .` → `uv run ruff check . --fix` →
`uv run pyrefly check` → `uv run pytest -x`.

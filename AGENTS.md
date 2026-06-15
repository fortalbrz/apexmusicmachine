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

## 3. Mathematical Documentation & Numerical Robustness

### 3.1 Docstrings

Use **raw Google-style docstrings** (`r"""..."""`) so LaTeX needs single
backslashes. For any non-trivial routine include:

- LaTeX formulation (`.. math::` blocks).
- **`Numerical notes:`** — clamps, log-space tricks, asymptotics.
- **`Thread-safety:`** — pure / guarded / per-worker only.
- **`Resilience:`** — sentinel value + log level (replaces `Raises:` for batch routines; `Raises:` is reserved for the fail-fast config boundary).
- **`References:`** — paper / book citation when applicable.

Example:

```python
def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    r"""Compute the Black-Scholes price of a European call option.

    .. math::
        C = S\,\Phi(d_1) - K e^{-rT} \Phi(d_2)

    Numerical notes:
        ``T`` and ``sigma`` are clamped to ``[1e-8, inf)`` to avoid the
        :math:`d_1` singularity at expiry / zero vol.

    Thread-safety:
        Pure function of its arguments.

    Resilience:
        ``S <= 0`` or ``K <= 0`` is logged at ``ERROR`` and ``NaN`` is
        returned so the surrounding batch continues (§4).
    """
```

### 3.2 Algorithm selection (preferred by domain)

| Domain | Approach |
|---|---|
| Root-finding | Brent / Illinois (bracketed); Newton with analytical Jacobian |
| Integration | Gauss-Legendre quadrature; FFT for char-fn pricing |
| Linear systems | `np.linalg.solve` (LAPACK); sparse solvers when large |
| Convex opt | CVXPY + OSQP / SCS |
| Non-convex opt | L-BFGS-B with analytical gradient; CMA-ES fallback |
| Monte Carlo | Quasi-random Sobol / Halton |
| Stoch-vol calibration | Levenberg–Marquardt with analytical Jacobian |
| ML / NN | PyTorch (primary); Keras/TF (secondary) |
| Parallel RNG | `SeedSequence.spawn`, `Philox` (§7) |
| Embarrassingly parallel batch | `joblib.Parallel` (loky) / `ProcessPoolExecutor` |
| Pure-Python hot loops | `numba.njit(parallel=True, nogil=True)` + `prange` |

### 3.3 Numerical guards (non-negotiable patterns)

**Clamp before dividing** — never let `T → 0` or `σ → 0` propagate into a division:

```python
T_safe   = np.maximum(T,     1e-8)
sig_safe = np.maximum(sigma, 1e-8)
```

**Log-space arithmetic** for products of probabilities / exponentials.
Prefer `np.log1p` / `np.expm1` over `np.log(1+x)` / `np.exp(x)-1` for small `x`.

**Covariance matrices** — verify PSD; on `LinAlgError` from
`np.linalg.cholesky`, jitter the diagonal (Higham (1988) for serious
regularisation) and **record it in the batch report** — do not raise.

**Solver non-convergence** — set explicit `MAX_ITER` and `TOL`. On failure:

```python
if not converged:
    logger.error(
        "Solver did not converge after %d iters (residual %.3e > tol %.3e); NaN.",
        MAX_ITER, residual, TOL,
    )
    return float("nan")
```

For vectorised solvers, write `np.where(converged, est, np.nan)` and report
`(~converged).sum()` failures — no per-element `try/except`.

**Float comparisons** — never `==`. Use `np.isclose(x, y, atol=1e-12)`.

---

## 4. Error Handling (non-stop batch)

### 4.1 Two-tier policy

| Tier | When | Action |
|---|---|---|
| **Fatal (raise)** | Config / contract violation detected **before** the batch (Pydantic validation, missing config, impossible parameters). | Raise immediately. Keep this set **small**. |
| **Recoverable (log + sentinel)** | Anything that can legitimately happen on one item: bad quote, singular matrix, non-convergence, domain violation. | Log with full context, return `NaN`/status, increment failure counter, **continue**. |

The default for pricing/calibration/risk routines is **recoverable**.

### 4.2 The `@resilient` decorator

```python
import functools, logging
from collections.abc import Callable
from typing import ParamSpec, TypeVar

logger = logging.getLogger(__name__)
P, R = ParamSpec("P"), TypeVar("R")

def resilient(sentinel: R, *, level: int = logging.ERROR):
    r"""Wrap a routine so recoverable failures log and return ``sentinel``."""
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            except Exception:
                logger.log(
                    level, "%s failed; returning sentinel.",
                    func.__qualname__, exc_info=True,
                )
                return sentinel
        return wrapper
    return decorator
```

`except Exception` already lets `KeyboardInterrupt` / `SystemExit` propagate.
Never write a bare `except:` (ruff `BLE001` enforces this).

### 4.3 Batch accounting

Every batch entry point returns results **and** an immutable report:

```python
from pydantic import BaseModel, ConfigDict

class BatchReport(BaseModel):
    model_config = ConfigDict(frozen=True)  # immutable → shareable across threads
    n_total: int
    n_success: int
    n_failed: int
    failures: tuple[tuple[str, str], ...]  # (item_id, reason)
```

Always emit a one-line summary on completion:

```python
logger.info(
    "Batch complete: %d ok, %d failed (%.2f%%).",
    report.n_success, report.n_failed,
    100.0 * report.n_failed / max(report.n_total, 1),
)
```

### 4.4 Logging

- One logger per module: `logger = logging.getLogger(__name__)`. Never the root logger.
- Never call `logging.basicConfig` inside libraries — only at the app entry point.
- Levels: `DEBUG` (iteration traces), `INFO` (lifecycle + summary), `WARNING` (clamp / regularisation triggered), `ERROR` (item failed → sentinel), `CRITICAL` (run cannot continue).
- Prefer JSON/structured logs (`structlog`) for batch jobs; include `%(threadName)s` / `%(processName)s` in the formatter.
- For multiprocessing, route worker logs through a `QueueHandler` → `QueueListener`.

---

## 5. Concurrency & Thread Safety

Every public routine must be safe to call concurrently.

- **Pure functions first.** Reads only its args, allocates its own buffers — trivially thread-safe.
- **No shared mutable global state.** Module constants and the read-only `np` backend (§8) are fine because they are never mutated post-import.
- **Immutable shared objects.** Use `pydantic.ConfigDict(frozen=True)` or `@dataclass(frozen=True)`.
- **Guard unavoidable mutable state** with `threading.Lock`, or isolate via `threading.local()`. Prefer `functools.lru_cache` (atomic in CPython).
- **Do not mutate a shared `pandas` object across threads.** Compute on independent NumPy arrays per worker; assemble the DataFrame in the main thread.
- **One `Generator` per worker** (§7). Never share an RNG across threads.
- **NumPy in-place ops on shared arrays are races** unless workers write disjoint slices.

Example thread-safe cache:

```python
import threading

class VolSurfaceCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, object] = {}

    def get_or_compute(self, key: str, factory: "Callable[[], object]") -> object:
        with self._lock:
            if key in self._store:
                return self._store[key]
        value = factory()  # compute OUTSIDE the lock — don't serialise work
        with self._lock:
            return self._store.setdefault(key, value)
```

---

## 6. Parallel Execution

**Do not parallelise before vectorising.** Hierarchy:

1. **Vectorise** (NumPy/CuPy broadcasting) — kill Python-level loops.
2. **GPU-batch** — large kernels, Monte Carlo (§8).
3. **Multi-core / multi-GPU** — embarrassingly parallel work.

### 6.1 Backend choice

| Workload | Tool |
|---|---|
| CPU-bound, independent items | `joblib.Parallel(n_jobs=-1, backend="loky")` |
| CPU-bound, GIL-releasing inner work (NumPy / numba `nogil`) | `joblib.Parallel(prefer="threads")` |
| Strong isolation | `concurrent.futures.ProcessPoolExecutor` |
| Pure-Python numeric loops | `numba.njit(parallel=True, nogil=True)` + `prange` |
| I/O-bound | `anyio` task groups (never raw `asyncio`) |
| GPU concurrency | `cupy.cuda.Stream` + events; one stream per worker |

### 6.2 Determinism under parallelism

Parallel reductions reorder FP additions → bitwise reproducibility breaks.

- Use **fixed chunking** independent of `n_jobs`; reduce chunks in a deterministic order.
- For exact sums use `math.fsum` (scalar) or pairwise/Kahan summation.
- Final results **must not depend on `n_jobs`, scheduling, or completion order**.
  A `test_parallel_determinism` test (§9) must assert this.

### 6.3 Example

```python
from joblib import Parallel, delayed

def calibrate_universe(instruments, *, n_jobs: int = -1) -> "list[float]":
    return Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(calibrate_one)(inst) for inst in instruments
    )
```

Each `calibrate_one` is `@resilient(float("nan"))` so one failure logs and
returns `NaN` without killing the pool.

---

## 7. RNG & Reproducibility

Get this wrong and parallel results stop being reproducible. (Legacy
`np.random.seed/rand/...` is banned via ruff `NPY002`.)

### 7.1 Independent parallel streams — order-independent spawning

```python
from numpy.random import Generator, PCG64, SeedSequence

def make_worker_rngs(master_seed: int, n_workers: int) -> "list[Generator]":
    children = SeedSequence(master_seed).spawn(n_workers)
    return [Generator(PCG64(child)) for child in children]
```

### 7.2 Counter-based per-path RNG — bitwise-identical across decompositions

```python
from numpy.random import Generator, Philox

def path_rng(master_seed: int, path_id: int) -> Generator:
    r"""Stream depends only on (master_seed, path_id) — never on scheduling."""
    return Generator(Philox(key=master_seed, counter=path_id))
```

On GPU: `cupy.random.Generator(Philox4x3210(...))`.

### 7.3 Framework determinism (PyTorch)

```python
torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic cuBLAS GEMMs.
```

---

## 8. GPU-Agnostic Backend (`utils.py`)

Every project **must** contain `src/<pkg>/utils.py` with this GPU-detection
snippet. **All other modules import `np` / `npp` from it** — never from
`numpy` / `cupy` directly. The binding is set once at import and never
mutated (thread-safe to share). On GPU sanity-check failure: log + fall back
to NumPy (per the non-stop policy).

```python
"""GPU-agnostic array backend."""
from __future__ import annotations
import logging
import numpy as npp  # always-NumPy alias

logger = logging.getLogger(__name__)

try:
    import cupy as cpp  # type: ignore[import]
    GPU_AVAILABLE: bool = cpp.is_available()
    if GPU_AVAILABLE:
        cpp.cuda.Device(0).use()
        if int(cpp.arange(10, dtype=cpp.float32).sum()) != 45:
            logger.error("CuPy sanity check failed; falling back to NumPy.")
            GPU_AVAILABLE, cpp, np = False, None, npp
        else:
            np = cpp
    else:
        cpp, np = None, npp
except Exception:
    logger.warning("CuPy unavailable; using NumPy backend.", exc_info=True)
    GPU_AVAILABLE, cpp, np = False, None, npp
```

### 8.1 Compatibility rules

| Data | Backend |
|---|---|
| Numerical arrays (prices, returns, vol surfaces) | `np` (agnostic) |
| `datetime64` arrays | `npp` (always NumPy) |
| Pandas index / `.values` / `.to_numpy()` | `npp`, then cast via `np.asarray(...)` |

Never pass a CuPy array to pandas or datetime ops. Transfer with `np.asnumpy(arr)`.

### 8.2 GPU concurrency

- CuPy's *current device* is **thread-local** — pin via `cpp.cuda.Device(i).use()` in each worker.
- Multi-GPU: scope every block in `with cpp.cuda.Device(i): ...`.
- **One stream per worker** (`cupy.cuda.Stream`); synchronise via events before reading back.

### 8.3 Vectorisation

- **No Python-level loops** over array elements. Use broadcasting.
- Batch Monte Carlo paths as 2-D arrays `(n_paths, n_steps)`.
- `np.einsum` for tensor contractions — annotate the subscript string in a comment.
- Profile hot paths with `line_profiler` / `nvtx` (CUDA) before optimising.

### 8.4 Deep learning

PyTorch primary (native CUDA, autograd). Keras/TF acceptable for legacy
artefacts. Always expose a `device` parameter and set determinism flags (§7.3).

---

## 9. Testing

- **Runner**: `uv run pytest` (config in [`pyproject.toml`](pyproject.toml)).
- **Async**: `anyio` only — never raw `asyncio`.
- **Coverage**: ≥ 90 % overall (enforced by `--cov-fail-under=90`); 100 % for mathematical/financial routines.
- **Property-based**: `hypothesis` for numerical edge cases.

### 9.1 Required test categories

Every quantitative module needs tests across:

| Category | Tests |
|---|---|
| Unit | Known closed-form outputs |
| Numerical | Boundary, asymptotic, ill-conditioned inputs |
| Regression | Published benchmark values (cite paper) |
| Property-based | Monotonicity, put-call parity, no-arbitrage |
| Performance | Vectorised kernels stay within a wall-time budget |
| GPU | CPU vs GPU parity (skip if no CUDA) |
| **Resilience** | Bad inputs return `NaN`, log at right level, never raise (§4) |
| **Concurrency** | Concurrent calls match serial results (§5) |
| **Parallel determinism** | Result invariant under `n_jobs` and scheduling (§6.2) |

### 9.2 Reference patterns

```python
# Resilience: bad input logs ERROR and returns NaN — must not raise.
def test_bsm_bad_input_returns_nan(caplog) -> None:
    with caplog.at_level(logging.ERROR):
        price = black_scholes_call(S=-1.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
    assert npp.isnan(price)
    assert any(r.levelno == logging.ERROR for r in caplog.records)

# Parallel determinism: result must not depend on n_jobs.
@pytest.mark.parametrize("n_jobs", [1, 2, 4])
def test_parallel_determinism(n_jobs: int) -> None:
    base = calibrate_universe(UNIVERSE, n_jobs=1)
    out  = calibrate_universe(UNIVERSE, n_jobs=n_jobs)
    npp.testing.assert_allclose(out, base, rtol=1e-12, equal_nan=True)

# GPU parity (skips gracefully).
@pytest.mark.skipif(not GPU_AVAILABLE, reason="No CUDA device")
def test_cpu_gpu_parity() -> None: ...
```

### 9.3 Layout

```
tests/
├── conftest.py
├── unit/             numerical/         regression/
├── property/         resilience/        concurrency/
└── gpu/
```

---

## 10. Architecture

| Layer | Library |
|---|---|
| Data validation / settings | `pydantic` v2 (frozen for shared state) |
| LLM orchestration | `pydantic-ai` |
| Numerical backend | `numpy` / `cupy` via `utils.py` |
| Deep learning | `torch` (primary), `tensorflow` / `keras` (secondary) |
| Optimisation | `cvxpy`, `scipy.optimize` |
| Data manipulation | `pandas` (CPU only; convert to `npp` before GPU/parallel) |
| Parallelism | `joblib`, `concurrent.futures`, `numba` |
| Async I/O | `anyio` |
| Logging | stdlib `logging` + `structlog` (JSON for batch) |

File layout (keep file count minimal; new files only past ~300 lines or a clearly distinct responsibility):

```
src/<pkg>/
├── __init__.py
├── utils.py          # GPU-agnostic np/npp backend — ALWAYS present
├── concurrency.py    # @resilient, BatchReport, parallel helpers, RNG factories
├── models.py         # pydantic models (frozen where shared)
├── pricing.py        calibration.py    risk.py    data.py
tests/    docs/    notebooks/
```

Docs (mkdocs): `docs/index.md` (package overview, author: jorgealbuquerque@gmail.com),
`docs/dev.md` (client usage).

---

## 11. Git Workflow

- **Never commit directly to `main`.** Branch: `fix/`, `feat/`, `chore/`, `quant/<topic>`.
- Solo developer → merge branches into `main` without PRs when feature closes.
- Atomic commits, conventional style: `type(scope): short description`.
- Squash only when merging to `main`.

### Merge checklist

- [ ] `uv run ruff format . && uv run ruff check .` — clean.
- [ ] `uv run pyrefly check` — no type errors.
- [ ] `uv run pytest` — passes with coverage ≥ 90 % (enforced by config).
- [ ] LaTeX docstrings present for new mathematical functions (raw `r"""`).
- [ ] Numerical edge cases tested (near-zero, large, ill-conditioned).
- [ ] Recoverable failures **log + sentinel** — no raises in batch routines (§4).
- [ ] New routines documented thread-safe + covered by a concurrency test (§5, §9).
- [ ] Parallel routines covered by an `n_jobs`-invariance test (§6.2).
- [ ] RNG uses `Generator`/`SeedSequence`/`Philox` — never the legacy global API (§7).
- [ ] GPU parity test added (or skipped via `pytest.mark.skipif`).

---

## 12. CI Failure Fix Order

1. `uv run ruff format .`
2. `uv run ruff check . --fix`
3. `uv run pyrefly check`
4. `uv run pytest -x`

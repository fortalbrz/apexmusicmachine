# §5 Concurrency & Thread Safety / §6 Parallel Execution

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

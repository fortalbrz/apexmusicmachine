# §8 GPU-Agnostic Backend (`utils.py`)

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

## 8.1 Compatibility rules

| Data | Backend |
|---|---|
| Numerical arrays (prices, returns, vol surfaces) | `np` (agnostic) |
| `datetime64` arrays | `npp` (always NumPy) |
| Pandas index / `.values` / `.to_numpy()` | `npp`, then cast via `np.asarray(...)` |

Never pass a CuPy array to pandas or datetime ops. Transfer with `np.asnumpy(arr)`.

## 8.2 GPU concurrency

- CuPy's *current device* is **thread-local** — pin via `cpp.cuda.Device(i).use()` in each worker.
- Multi-GPU: scope every block in `with cpp.cuda.Device(i): ...`.
- **One stream per worker** (`cupy.cuda.Stream`); synchronise via events before reading back.

## 8.3 Vectorisation

- **No Python-level loops** over array elements. Use broadcasting.
- Batch Monte Carlo paths as 2-D arrays `(n_paths, n_steps)`.
- `np.einsum` for tensor contractions — annotate the subscript string in a comment.
- Profile hot paths with `line_profiler` / `nvtx` (CUDA) before optimising.

## 8.4 Deep learning

PyTorch primary (native CUDA, autograd). Keras/TF acceptable for legacy
artefacts. Always expose a `device` parameter and set determinism flags (§7.3).

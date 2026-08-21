# §10 Architecture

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

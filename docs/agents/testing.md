# §9 Testing

- **Runner**: `uv run pytest` (config in [`pyproject.toml`](../../pyproject.toml)).
- **Async**: `anyio` only — never raw `asyncio`.
- **Coverage**: ≥ 90 % overall (enforced by `--cov-fail-under=90`); 100 % for mathematical/financial routines.
- **Property-based**: `hypothesis` for numerical edge cases.

## 9.1 Required test categories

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

## 9.2 Reference patterns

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

## 9.3 Layout

```
tests/
├── conftest.py
├── unit/             numerical/         regression/
├── property/         resilience/        concurrency/
└── gpu/
```

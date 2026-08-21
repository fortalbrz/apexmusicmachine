# §3 Mathematical Documentation & Numerical Robustness

## 3.1 Docstrings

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

## 3.2 Algorithm selection (preferred by domain)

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

## 3.3 Numerical guards (non-negotiable patterns)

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

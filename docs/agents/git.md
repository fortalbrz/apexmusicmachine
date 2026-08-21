# §11 Git Workflow / §12 CI Failure Fix Order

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

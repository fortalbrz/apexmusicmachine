# §9 Testing

- **Runner**: `uv run pytest` (config in [`pyproject.toml`](../../pyproject.toml)).
- **Offline by default**: `tests/` (without `tests/live`) uses fakes, tiny random `diffusers` pipelines on the CPU and real
  FFmpeg on tiny synthetic clips. No network, no GPU, no credentials, no model downloads.
- **Isolation**: `tests/conftest.py` removes the LLM, image, Suno, YouTube and `APEXMUSIC_*` variables and points
  `LLMROUTER_HOME` / `LLMROUTER_CONFIG` at a temporary folder. Use `monkeypatch.setenv` for the variables a test needs;
  never `patch.dict(..., clear=True)`, which also wipes these.
- **Coverage**: ≥ 90 % of `src/apexmusic/llm` (enforced by `--cov-fail-under=90`). The gate also fails a run of a single
  file: add `--no-cov` there.
- **Markers** are strict: `live`, `gpu`, `slow`. `live` tests are deselected unless asked for.

## 9.1 Required test categories

Every quantitative module needs tests across these categories (§9.1 and §9.2 apply when one is added; the package has none today):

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
├── conftest.py          # isolation from the developer's environment
├── test_*.py            # command line, media, LLM layer, image / video generation, music video director
├── processing/          # one file per module of apexmusic.processing
└── live/                # real models on this machine (marker: live)
```

## 9.4 Live tests

```bash
uv run pytest -m live --no-cov -s
```

They download real weights (several GB on the first run), need a CUDA GPU and FFmpeg, and check the finished files: size,
length, frame rate, soundtrack, that there is a picture and that it moves. A test **skips**, with the reason, when the GPU,
free GPU memory, FFmpeg or the weights are missing; look at the skips before calling a run successful.

| Variable | Effect |
|---|---|
| `APEXMUSIC_LIVE_OUTPUT` | keep the results in this folder (default: a temporary one) |
| `APEXMUSIC_LIVE_VIDEO_MODEL`, `APEXMUSIC_LIVE_IMAGE_TO_VIDEO_MODEL` | other video models |
| `DIFFUSERS_IMAGE_MODEL` | another text-to-image model; the default, SDXL Turbo, needs about 9 GiB of free GPU memory (6.5 GiB on Windows, which swaps the rest) |

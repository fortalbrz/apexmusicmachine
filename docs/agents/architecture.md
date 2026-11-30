# §10 Architecture

| Layer | Library |
|---|---|
| Data validation / settings | `pydantic` v2 (frozen for shared state) |
| LLM providers / chat | [`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter) (8 backends, auto-detected when no provider is set) via `apexmusic.llm.chat.create_llm` |
| LLM orchestration (agents) | `pydantic-ai` |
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

## LLM access (pyllmrouter)

All LLM calls go through `apexmusic.llm.chat.create_llm(provider, model)`, a thin wrapper over the external
[`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter) package (installed from PyPI; see `pyproject.toml`).
Application code must **never** instantiate a provider class or branch on a provider name.

| Rule | Detail |
|---|---|
| Embeddings | `apexmusic.llm.embeddings.create_app_embedder` (pyllmrouter): `--embedding-provider` → `EMBEDDING_BACKEND` → `LLMROUTER_EMBEDDING_PROVIDER` → auto-detect over `gemini`/`ollama`/`llamacpp`; vectors of different models never share a ChromaDB collection |
| Provider precedence | explicit (`--provider` / `--backend`) → `LLM_BACKEND` → `LLMROUTER_PROVIDER` → **auto-detect** (only when nothing is set) |
| Auto-detect order | `claude-agent-token` → `claude-agent-login` → `claude` (API key) → `gemini` → `antigravity` (`agy`) → `codex` → `ollama` → `llamacpp` |
| Model precedence | explicit model → provider env var (`CLAUDE_MODEL`, `OLLAMA_MODEL`, ...) → `APEX_DEFAULT_MODELS` → provider default |
| Errors | every failure is an `pyllmrouter.LLMError` (a `RuntimeError`): log + sentinel per §4, never abort the batch |
| Concurrency | a chat instance is thread-safe and shareable (turns are serialised, never interleaved) but create one per worker for throughput (§5); results must not depend on `n_jobs` (§6) |
| Async | use `chat.achat()` / `achat_stream()` (never blocks the event loop; cancellation rolls the turn back) |
| Retries | transient failures are retried by pyllmrouter before the first output chunk (`chat.max_retries`, default 2) |
| Tests | patch `apexmusic.llm.chat.create_llm` (or the module's imported name) - never reach the network |

Diagnostics: `apexmusic providers` (or `--json`) shows which providers are usable and why not.

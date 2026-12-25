# §10 Architecture

| Layer | Library |
|---|---|
| Command line | `typer` (`src/apexmusic/__main__.py`: thin commands over `_handle_*` functions) |
| LLM providers / chat | [`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter) (8 backends, auto-detected when no provider is set) via `apexmusic.llm.chat.create_llm` |
| Text embeddings | `pyllmrouter` via `apexmusic.llm.embeddings.create_app_embedder`; vectors in `chromadb` |
| Images from text | `pyllmrouter` via `apexmusic.llm.image.generate_image` (default backend: local `diffusers`) |
| Images from a reference, all video | `torch` + `diffusers` directly (`ImageGenerator`, `VideoGenerator` in `llm/image.py`); `pyllmrouter` has no API for these |
| Video stylisation | `torch.hub` AnimeGAN, `torchvision` RAFT (`processing/cartoonizer.py`) |
| Encoding, joining, probing | FFmpeg / FFprobe through `apexmusic.media` (the cartoonizer streams frames through its own FFmpeg processes) |
| HTTP | `requests` (lyrics, Suno gateway), Google API client (YouTube) |
| Shared state / settings | frozen `dataclasses`; `apexmusic.config`: environment variables, read when they are needed; `apexmusic.toml` fills those not set. A new setting is one entry in `SETTINGS` |
| Logging | stdlib `logging` |

File layout (keep file count minimal; new files only past ~300 lines or a clearly distinct responsibility):

```
src/apexmusic/
├── __init__.py       # version, loading of .env and apexmusic.toml
├── __main__.py       # Typer CLI
├── common.py         # safe_filename, parse_duration, parse_size
├── config.py         # settings: apexmusic.toml, environment variables
├── constants.py      # default models and folders
├── media.py          # FFmpeg / FFprobe helpers, MediaError
├── llm/              # everything that calls a model: chat, embeddings, image (+ video), musicvideo (director)
└── processing/       # one module per step: lyrics, inference, translation, suno, video (plan), render,
                      # cartoonizer, youtube, bots
tests/                # offline; tests/live/ runs real models (§9)
docs/                 # agent guides, samples; index.html is generated from README.md (batches/build.bat)
```

## LLM access (pyllmrouter)

All LLM calls go through `apexmusic.llm.chat.create_llm(provider, model)`, a thin wrapper over the external
[`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter) package (installed from PyPI; see `pyproject.toml`).
Application code must **never** instantiate a provider class or branch on a provider name.

| Rule | Detail |
|---|---|
| Embeddings | `apexmusic.llm.embeddings.create_app_embedder` (pyllmrouter): `--embedding-provider` → `EMBEDDING_BACKEND` → `LLMROUTER_EMBEDDING_PROVIDER` → `embedding_provider` in the config file → auto-detect over `gemini`/`ollama`/`llamacpp`; vectors of different models never share a ChromaDB collection |
| Provider precedence | explicit (`--provider` / `--backend`) → `LLM_BACKEND` → `LLMROUTER_PROVIDER` → `provider` in `~/.llmrouter/config.toml` → **auto-detect** (only when nothing is set) |
| Auto-detect order | `claude-agent-token` → `claude-agent-login` → `claude` (API key) → `gemini` → `antigravity` (`agy`) → `codex` → `ollama` → `llamacpp`; `providers` in the config file replaces this list |
| Model precedence | explicit model → provider env var (`CLAUDE_MODEL`, `OLLAMA_MODEL`, ...) → `[capabilities.<provider>] model` in the config file → `APEX_DEFAULT_MODELS` → provider default |
| Failover | `[router] failover` / `switch_on_quota` in the config file make `create_llm` return a `RouterChat` (its `model` is `""`); with failover on, a model without a provider is an error |
| Web search | off for every generated text; only the interactive chat passes `web_search=None` (the user's own setting) |
| Errors | every failure is an `pyllmrouter.LLMError` (a `RuntimeError`): log + sentinel per §4, never abort the batch |
| Concurrency | a chat instance is thread-safe and shareable (turns are serialised, never interleaved) but create one per worker for throughput (§5); results must not depend on `n_jobs` (§6) |
| Async | use `chat.achat()` / `achat_stream()` (never blocks the event loop; cancellation rolls the turn back) |
| Retries | transient failures are retried by pyllmrouter before the first output chunk (`chat.max_retries`, default 2) |
| Tests | patch `apexmusic.llm.chat.create_llm` (or the module's imported name) - never reach the network |

Diagnostics: `apexmusic providers` (or `--json`) shows which providers are usable and why not.

## Images and video

| Rule | Detail |
|---|---|
| Image backend | `--provider` of `image` → `LLMROUTER_IMAGE_PROVIDER` → `[image] provider` in the config file → `diffusers`; `auto` = the router's own selection |
| Video model | explicit id → `APEXMUSIC_VIDEO_MODEL` → `DEFAULT_VIDEO_MODEL`; new model families get an entry in `_VIDEO_PRESETS`, not branches in the code |
| Imports | `torch` and `diffusers` (and `cartoonizer.py`, which needs them) are imported inside functions: `apexmusic --help` and the text commands must not load them |
| GPU memory | generators load on first use and are context managers; `close()` them before loading another model |
| Requests a model cannot serve | raise `ValueError` **before** any weights are downloaded or loaded |
| Failed scene | logged, counted in `RenderReport`, shown as black; `render` run again makes only the missing scenes |
| Partial files | scene clips and the outputs of `render` and `cartoon` are written under a temporary name and renamed only when complete |
| Tests | tiny random pipelines on the CPU; real weights only in `tests/live` |

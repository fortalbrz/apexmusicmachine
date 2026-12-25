# Configuration file and remote GPU: design

Date: 2026-12-25. Status: the table under "Decisions of the author" is decided; everything else is the implementer's
proposal.

## Intent

- One TOML file defines how the project behaves, including whether the GPU is in this machine or in a remote one.
- `generate-video`, `render`, `pipeline` and `image` can use the GPU of an SSH server (24 GB) instead of the local one (8 GB).
- Environment variables, also from a `.env` file, keep winning over the TOML file.

Not in scope: `cartoon` on the server, a job queue for several users, cloud providers.

## Decisions of the author

| Question | Decision |
|---|---|
| Precedence | command option > environment variable (`.env` included) > TOML > built-in default |
| What runs remotely | video, and pictures made with `diffusers`. FFmpeg work, audio and the plan stay local; the song never leaves the machine |
| Shared server | jobs with priority always go first: a running clip is cancelled and made again later |
| Server unreachable | stop with a clear error; an option allows the local GPU instead |
| YouTube privacy | the default stays `public` |

## Configuration

**File.** `APEXMUSIC_CONFIG`, else `apexmusic.toml` in the current folder or the nearest one above it, else
`~/.apexmusic/apexmusic.toml`. No file is fine. `apexmusic.example.toml` in the repository documents every key;
`apexmusic.toml` is git-ignored.

**One table drives everything.** `SETTINGS` in `apexmusic/config.py` lists each key with its environment variable, type,
allowed values, default and description. Loading the file validates it and copies each value into its environment
variable when that variable is unset or blank, just as `.env` works. The rest of the program, `pyllmrouter` included, reads
environment variables, so the precedence holds everywhere and every TOML key has a variable with the same meaning.
Command options get the variable as their Typer `envvar`.

**Order at import:** `.env` files of Apex, then those of `pyllmrouter` (it loads `./.env` and `~/.llmrouter/.env` when it is
imported, so its `load_env()` runs first), then TOML, then the modules that read variables. A value in the TOML file therefore
outranks the router's own `config.toml`. `APEXMUSIC_CONFIG=off` disables the file; the tests set it before the first import.

**Errors.** An unknown key (with a suggestion), a wrong type or an invalid value is an error that names the file and the key.
Importing the package only records it; every command except `config` stops with it. Secrets are refused in the TOML file
with the advice to use `.env`.

**Command** `apexmusic config [show|init|path]`: `show` lists each setting, its value and where it came from (secrets only
as "set"); `init` writes the commented example, never over an existing file.

**Sections:** `[paths]`, `[llm]` (provider and a model per provider), `[embeddings]`, `[image]`, `[video]` (model, variant,
size, frames, steps, guidance, fps, offload), `[render]` (mode, size, fps), `[gpu]` (`location = "local" | "remote"`),
`[gpu.remote]`, `[suno]`, `[youtube]`, `[cartoon]`.

## Remote GPU

`[gpu.remote]`: `host` (SSH alias), `directory`, `python`, `priority_locks`, `on_unreachable`, `max_wait_hours`,
`min_free_disk_gb`, `idle_minutes`.

**Transport.** The OpenSSH client with key login (`BatchMode=yes`). No password, no open port, no service on the server. The
Windows client cannot share a connection between commands, so one long-lived `ssh` carries the state, the log and the
heartbeat; each finished job comes back as one archive. `host` and `priority_locks` are empty by default: the repository never
contains an address or a user name. `host` must not start with `-`, and every value in a remote command is quoted.

**Installation.** The client sends the Python files of this package and installs a short list of packages (torch, diffusers,
transformers, accelerate, ...) in `<directory>/venv` with `uv`, at the versions of `uv.lock`. `torch` can be set to a version that
the server already has in its `uv` cache: `uv` then links the files instead of storing them twice. A fingerprint skips the
installation when nothing changed.

**Disk.** The server downloads only the weight files that the pipeline loads (`fp16` ones where the model has them) into
`<directory>/models`. The size is known before the download, which is refused when less than `min_free_disk_gb` would stay
free. Nothing is deleted to make room.

**Session.** One session per generator, so the model is loaded once for all clips:

```text
<directory>/sessions/<id>/
    jobs/0001.json      written by the client (atomic rename); reference pictures next to it
    results/0001/       frames as PNG and result.json, or error.json (atomic rename)
    heartbeat           touched by the client; stop: asks for the end
    state.json, log     written by the supervisor
```

- **Supervisor** (standard library only): owns a lock so that one Apex session runs at a time; waits until the card is free;
  starts the worker in its own process group; every second checks the priority. The card is wanted when a file of
  `priority_locks` is held (`flock`), or another process uses CUDA. It then stops the worker (TERM, KILL after 10 s) and
  starts it again after the card has been free for a minute. The lock files are
  opened read-only and never created; the test takes a shared lock without waiting and releases it at once. It ends on `stop`, or when the heartbeat is older than
  `idle_minutes`. It signals only the process group it started.
- **Worker:** always runs with `location = "local"`; loads the model with `VideoGenerator` / `ImageGenerator` / `generate_image` and does the jobs without a
  result, in order. A cancelled job has no result, so it is simply done again.
- **Client:** `RemoteVideoGenerator` has the interface of `VideoGenerator`; `open_video_generator()` chooses. It reports
  waiting ("a job with priority is using the GPU"), survives dropped connections, and gives up after `max_wait_hours`.

**Errors.** A bad request raises the same exception as locally. A lost session fails at once for the remaining scenes, and
`render` keeps the finished clips as today.

## Approaches considered

1. *Run the whole command on the server*: simple, but the server then needs the song, FFmpeg and
   the credentials.
2. *An HTTP service on the server:* a port to protect and a service to maintain.
3. **Sessions over SSH (chosen):** only prompts and reference pictures travel, the model stays loaded, and nothing is left
   running.

## Verification

Offline tests use a fake transport that runs the real supervisor and worker protocol in a temporary folder with a fake model.
Live: one clip and one picture on the server, and a priority lock taken in the middle of a clip.

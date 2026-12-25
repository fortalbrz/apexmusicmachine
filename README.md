# Apex Music Machine

**An AI music studio in a command line:** study a band's lyrics, write new songs in that style, turn them into music,
plan and render a music video, and publish it – with *any* LLM you happen to have (Claude, Gemini, Codex, Ollama,
llama.cpp…) through [**pyllmrouter**](https://github.com/fortalbrz/pyllmrouter) (no paid API key required, just regular OAUTH sign-in).


![apex music machone](docs/img/logo.jpg)

## Overview

Apex Music Machine is a Python package and CLI (`apexmusic`) that automates the creative chain of an independent music
brand. Every step is a stand-alone command, and one command (`pipeline`) chains them from the lyrics to YouTube:

```text
 Genius / AZLyrics ─► download-lyrics ─► lyrics/*.md ─► ChromaDB  (embeddings via pyllmrouter: gemini | ollama | llamacpp)
                                                           │
   topic ─► infer-lyrics / lyrics ◄── retrieves similar passages, writes NEW lyrics with any LLM provider (pyllmrouter)
                 │                    (+ title, critic analysis, social post, translations)
                 ▼
   generate-music  (Suno gateway in Docker) ─► MP3
                 ▼
   video           (LLM "director": concept, scenes, image prompts) ─► video plan (JSON)
                 ▼
   render          (local video model, or one slowly zoomed picture per scene, + the song) ─► music video (MP4)
                 ▼
   cartoon         (AnimeGAN on the GPU, optional optical-flow stabilisation) ─► stylised video
                 ▼
   upload-youtube  (YouTube Data API, OAuth, resumable upload) ─► published video

   image, generate-video: single pictures and short clips from a text or a reference picture
```

| Capability | Command | What it does | Needs |
|---|---|---|---|
| LLM access | `providers`, `chat`, `test` | 8 interchangeable LLM backends, auto-detected; interactive chat; health check | at least one provider |
| Lyrics library | `download-lyrics` | Saves a band's complete lyrics as markdown | `GENIUS_API_KEY` (or AZLyrics fallback) |
| Lyric writing (RAG) | `infer-lyrics`, `lyrics` | New lyrics in the band's style; `lyrics` also returns title, analysis, social post and translations as JSON | an embedding provider (Gemini, Ollama or llama.cpp) + any LLM provider |
| Music | `suno-gateway`, `generate-music` | Generates a track from style + lyrics through a Suno gateway | Docker, `SUNO_COOKIE` |
| Pictures | `image` | One picture from a text (local model by default, or a cloud backend), or variations of a reference picture | NVIDIA GPU, or an image backend of pyllmrouter |
| Clips | `generate-video` | A clip of a few seconds from a text or a picture, with a local model | NVIDIA GPU, FFmpeg |
| Video plan | `video` | An LLM "director" turns song + lyrics into concepts, scenes and image prompts | any LLM provider |
| Music video | `render` | Turns the plan into an MP4 with the song as its soundtrack | FFmpeg, and what `generate-video` or `image` needs |
| Video stylisation | `cartoon` | Converts a video to a cartoon on the GPU (AnimeGAN, optional temporal stabilisation) | NVIDIA GPU, FFmpeg (with NVENC for the default encoder) |
| Publishing | `upload-youtube` | Resumable YouTube upload with cached OAuth | Google OAuth client secret |
| Automation | `bots` | Opens many browser instances on a URL list | Selenium (optional) |
| End to end | `pipeline` | lyrics → music → video plan → video → YouTube in one go | what its steps need, except those you skip |

## Installation

### Prerequisites
- **Python 3.10+** and [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **At least one LLM provider** (see [LLM providers](#llm-providers-pyllmrouter)): a Claude login/token/API key, a Gemini key,
  an Antigravity (`agy`) or ChatGPT/Codex sign-in, a local Ollama, or a llama.cpp server
- **An embedding provider** if you use the lyric RAG commands: **Gemini** (`GEMINI_API_KEY`), **Ollama** (with an
  embedding model, e.g. `ollama pull qwen3-embedding:4b`) or a **llama.cpp** server started with `--embeddings`. Embeddings go through
  pyllmrouter just like chat, so they are auto-detected too (Claude, Codex and Antigravity have no embeddings API)
- An **NVIDIA GPU** for local image and video generation (without one they run on the CPU, very slowly) and for `cartoon`, which
  does not run without it; see [Hardware and downloads](#hardware-and-downloads)
- **FFmpeg/FFprobe** on `PATH` for everything that makes a video (with NVENC for the default encoder of `cartoon`)
- Optional: **Docker** (Suno gateway), a **Genius API key**, a Google **OAuth client secret** (YouTube)

### Setup

1. Install the package (this also installs [`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter) with all of its provider SDKs).

   From a clone of this repository, with `uv`: takes the **CUDA 13.0** build of PyTorch on Windows and Linux, and also installs
   the development tools (`uv sync --no-dev` leaves them out). Put `uv run` in front of the commands below, or activate `.venv`.
```bash
uv sync
```
   With `pip`: PyPI only has CPU builds of PyTorch for Windows, so on **Windows with an NVIDIA GPU** install the CUDA build first
   (if a CPU build is already there, run `pip uninstall torch torchvision` before that). Linux does not need the first line.
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install apexmusic
```
   These CUDA 13.0 builds support NVIDIA cards from the GTX 16 / RTX 20 series on. `apexmusic test` shows whether PyTorch can
   use yours.

2. Set up at least one LLM provider – check what is usable with `apexmusic providers`. Examples:
```bash
# local: Ollama (chat model + embedding model for the lyric RAG)
ollama serve                             # skip this when the Ollama app or service is already running
ollama pull qwen3.5:9b-q4_K_M && ollama pull qwen3-embedding:4b      # in another terminal
# cloud: Claude API key / Gemini API key / Claude subscription token (claude setup-token) ...
export ANTHROPIC_API_KEY=sk-ant-...      # or GEMINI_API_KEY, CLAUDE_CODE_OAUTH_TOKEN
```
   Full guide: [LLM providers](#llm-providers-pyllmrouter).

3. Optional services, only for the steps you use:
```bash
export GENIUS_API_KEY=...                # download-lyrics (otherwise AZLyrics scraping)
export SUNO_COOKIE=...                   # generate-music (Suno gateway)
export YOUTUBE_CLIENT_SECRET=client_secret.json   # upload-youtube, pipeline
```
   In PowerShell write `$env:GENIUS_API_KEY = "..."`, or put the variables in a [`.env` file](#environment-variables).

   There is no published Docker image of the Suno gateway, so build it once:
```bash
git clone https://github.com/gcui-art/suno-api
docker build -t gcui/suno-api:latest suno-api
```

### Hardware and downloads

Local models are downloaded the first time they are used, from Hugging Face (`cartoon`: from GitHub and PyTorch). The sizes come from the file lists of the
repositories (December 2026). The memory figures are **estimates** from the size of the weights, not measurements,
except those for SDXL Turbo and SANA-Video.

| Used by | Default model | Download | Free GPU memory | Licence |
|---|---|---|---|---|
| `image`, `render --mode stills` | `stabilityai/sdxl-turbo` | 13.9 GB | about 9 GiB; with 8 GB, Windows swaps the rest to main memory and a picture takes about 10 s | Stability AI **non-commercial** |
| `image --reference` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 5.5 GB | about 3.5 GiB | CreativeML OpenRAIL-M (commercial use allowed, some uses prohibited) |
| `generate-video`, `render` | `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` | 14.0 GB | about 9 GiB with `--offload model`, 5 to 6.5 GiB with `sequential`; plus about 10 GB of main memory | Apache-2.0 |
| `cartoon` | AnimeGAN (and RAFT with `--optical_flow`) | small | about 2 GiB, more for large frames | see [animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch) |

> **The licence of SDXL Turbo is non-commercial.** For a video that you monetise choose another image model, e.g.
> `DIFFUSERS_IMAGE_MODEL=stable-diffusion-v1-5/stable-diffusion-v1-5` (which also needs less GPU memory), or a cloud backend
> (see `image` below). Check the licence of every model you choose: it applies to you, not to this project.

## Quick Start

```bash
apexmusic providers                                   # which LLM providers work right now
apexmusic chat                                        # talk to the auto-detected provider
apexmusic download-lyrics "Some Band" -o lyrics       # 1. build the lyric library
apexmusic infer-lyrics "midnight rain" -d lyrics -o lyrics.txt     # 2. write new lyrics
apexmusic suno-gateway start                          # 3. start the Suno gateway ...
apexmusic generate-music "dark metal, atmospheric" -l lyrics.txt -t "Midnight Rain"   #    ... and make the song
#    Suno returns several versions in output/music: copy the best one here as "Midnight Rain.mp3"
apexmusic video -f "Midnight Rain.mp3" --lyrics lyrics.txt -o .    # 4. plan the music video
apexmusic render Midnight_Rain_music_video_plan.json --max-scenes 2 -o preview.mp4     # 5. look at the first two scenes ...
apexmusic render Midnight_Rain_music_video_plan.json  #    ... and make the video: Midnight_Rain.mp4
apexmusic cartoon -i Midnight_Rain.mp4 -o cartoon.mp4 # 6. stylise it (optional)
apexmusic upload-youtube Midnight_Rain.mp4 -t "Midnight Rain" --privacy unlisted       # 7. publish
apexmusic pipeline "Some Band" --topic "midnight rain" --skip-upload   # ... or steps 1-5 at once (without --skip-upload also 7)
```

### Command Options

```bash
apexmusic [OPTIONS] COMMAND

Options:
  --version              Show program version and exit
  -v, --verbose          Enable verbose output
  --provider NAME        LLM provider: claude-agent-token | claude-agent-login | claude |
                         gemini | antigravity | codex | ollama | llamacpp
                         (default: not set = auto-detect the first available, in that order)
  --model MODEL          Model for the selected provider (default: the provider's default)
  --embedding-provider NAME   Embeddings (lyric RAG): gemini | ollama | llamacpp
                         (default: not set = auto-detect the first available, in that order)
  --embedding-model MODEL     Embedding model; name its provider too (default: the provider's default;
                         Ollama: qwen3-embedding:4b)

Commands:
  ver                    Show the version
  providers              Show which LLM and embedding providers are available (--embeddings, --json)
  config                 Show the settings and their origin, or create apexmusic.toml (show | init | path)
  chat                   Interactive chat with the AI assistant
  test                   System health checks (GPU, FFmpeg, LLM and embedding providers)
  download-lyrics        Download all lyrics of a band as markdown files
  infer-lyrics           Write new lyrics with RAG (text only)
  lyrics                 Write new lyrics with RAG + title, analysis, social post and translations (JSON)
  suno-gateway           start | stop | status the Suno Docker gateway
  generate-music         Generate a music track through the gateway
  image                  Draw a picture, or variations of a reference picture
  generate-video         Generate a short clip from a text or a picture
  video                  Create a music video plan from a song-info JSON file and/or a music file
  render                 Turn a video plan into an MP4 with the song
  cartoon                Convert a video to a cartoon (avoid video restrictions)
  upload-youtube         Upload a video to YouTube
  bots                   Browser automation over a URL list (check and testing)
  pipeline               Run lyrics -> music -> video plan -> video -> YouTube end to end
```

`--provider` and `--model` before the command select the **LLM** only. `image` and `generate-video` have their own
`--provider` / `--model` after the command name. An expected failure (no provider, missing file, service not reachable, …)
prints an error message and exits with code 1; `--verbose` adds the traceback.

## Features in detail

### LLM layer – any provider, auto-detected
Every LLM-backed command (`chat`, `video`, `infer-lyrics`, `lyrics`, `pipeline`) goes through
[`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter): eight interchangeable backends, a priority-ordered **auto-detection**
that only runs when you did not pick a provider, per-provider model defaults, thread-safe and async chats, and retries for
transient failures. See [LLM providers](#llm-providers-pyllmrouter).

### Lyrics library – `download-lyrics`
```bash
apexmusic download-lyrics "Band Name" [-o DIR] [--delay 1.5]
```
Saves every song of a band as a markdown file. It uses the **Genius API** when `GENIUS_API_KEY` is set and otherwise
scrapes **AZLyrics** (or asks **lyrics.ovh** when AZLyrics cannot be read), with polite delays (`--delay`) and up to five
retries with exponential back-off (3, 6, 12, 24, 48 s).

### Lyric writing with retrieval – `infer-lyrics` and `lyrics`
```bash
apexmusic infer-lyrics "a lighthouse keeper's last night" -d lyrics -o new.txt [--backend claude] [--model ...] [--reindex]
apexmusic lyrics       "a lighthouse keeper's last night" -d lyrics -o out/    [--backend gemini]
```
The lyric files are split into overlapping chunks (about 800 characters, 3 lines of overlap) and indexed in a
persistent **ChromaDB** collection (`--db-path`). Every run adds new and edited files; `--reindex` embeds all of them again and
drops the songs whose file was deleted. The vectors are computed through
**pyllmrouter** by the embedding provider you choose (`--embedding-provider gemini|ollama|llamacpp`, or auto-detected; default
Ollama model `qwen3-embedding:4b`, override with `--embedding-model` or `OLLAMA_EMBED_MODEL` / `GEMINI_EMBED_MODEL`). Every
embedding space (provider + model) gets **its own collection**, so changing the embedder never mixes incompatible vectors – the
new space is simply indexed on first use. An index made by an earlier version is updated on the first run, which embeds every
song once more; a llama.cpp index is now named after the loaded model, so an old one is not used any more. For a
topic, the most relevant passages are retrieved and the chosen LLM writes **new, original lyrics in the same style** (section tags such as `[Verse]`, `[Chorus]`).

* `infer-lyrics` prints the lyrics, or saves them as a text file with `-o`.
* `lyrics` additionally produces, each in its **own isolated chat session** (a failure in one field never loses the rest),
  a **title** (five words or fewer), a two-paragraph **critic analysis**, a **social-media post**, and **translations**
  (Spanish, Brazilian Portuguese and German by default), saved as `<title>.json`. Fields the LLM left empty are reported.
* The LLM is whatever `--backend` / `--provider` / `LLM_BACKEND` selects, or the first available provider.

### Music generation – `suno-gateway` and `generate-music`
```bash
apexmusic suno-gateway start|stop|status [--port 3000]
apexmusic generate-music "dark metal, aggressive" -l lyrics.txt -t "Song Title" -s "dark metal, atmospheric" -o output/music
```
Runs the community Suno API gateway ([`gcui-art/suno-api`](https://github.com/gcui-art/suno-api)) in Docker and calls it over
REST, polling until the tracks are ready and downloading every version as `<title>_<id>.mp3`. Requires Docker, `SUNO_COOKIE`
from an authenticated Suno session, and the image built as shown under [Setup](#setup); `SUNO_DOCKER_IMAGE` names another
image. `SUNO_API_URL` (or `--api-url`) points `generate-music` and `pipeline` at another gateway, also at a local one that was
started with another `--port`. With `-l` the style and the prompt are both sent as tags; without lyrics Suno writes them, and
chooses the title itself.

### Pictures – `image`
```bash
apexmusic image "a lighthouse on a cliff at dawn, watercolour" -o lighthouse.png --size 768x512 --seed 1
apexmusic image "a lighthouse on a cliff at dawn, watercolour" --provider gemini -o lighthouse.png
apexmusic image "oil painting, visible brush strokes" --reference photo.jpg --strength 0.6 --negative "blurry" -o painting.png
```
Without `--reference` the picture comes from **pyllmrouter**, by default from its local **`diffusers`** backend. To choose
another one, highest priority first: `--provider`, `LLMROUTER_IMAGE_PROVIDER`, or `provider` under `[image]` in
`~/.llmrouter/config.toml`.

| `--provider` | Needs | Model |
|---|---|---|
| `diffusers` (default) | nothing (GPU advised) | `stabilityai/sdxl-turbo`, **non-commercial** (`DIFFUSERS_IMAGE_MODEL`) |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash-image` (`GEMINI_IMAGE_MODEL`) |
| `openai` | `OPENAI_API_KEY` | `gpt-image-2.5` (`OPENAI_IMAGE_MODEL`) |
| `antigravity`, `codex`, `claude` | the signed-in command line tool, see the [pyllmrouter guide](https://github.com/fortalbrz/pyllmrouter#image-generation) | chosen by the tool |
| `auto` | – | the first usable one, cloud backends before `diffusers` |

`--model` overrides the model. `--seed` works with `diffusers` only, which also needs a `--size` in multiples of 8.

With `--reference` (repeat it for one result per picture) the local **Stable Diffusion 1.5** redraws the picture:
`--strength 0` keeps it, `1` ignores it. `--strength` and `--negative` only work with `--reference`, and `--reference` only with the
local model. The result is at most 512 pixels wide or high unless `--size` allows more.
Without `-o` new files are created in `images/` of the [default output folder](#paths).

### Clips – `generate-video`
```bash
apexmusic generate-video "waves rolling onto a sandy beach at sunset" -o beach.mp4 --seed 1
apexmusic generate-video "the clouds start to drift" --image photo.jpg --audio song.mp3 -o photo.mp4
apexmusic generate-video "a sailing boat" --model ali-vilab/text-to-video-ms-1.7b --variant fp16 -o boat.mp4
```
Runs a Hugging Face `diffusers` video model on this machine. Size, length, steps and frame rate come from the model
(`--size`, `--frames`, `--steps`, `--guidance`, `--fps` change them); values it cannot produce are rounded. The model is
`--model`, else `APEXMUSIC_VIDEO_MODEL`, else SANA-Video 2B, which takes a text or a picture. There are presets for these:

| Model | Input | Default clip | Download | Licence |
|---|---|---|---|---|
| `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` (default) | text, picture | 832x480, 81 frames, 5 s | 14.0 GB | Apache-2.0 |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | text | 832x480, 81 frames, 5 s | 28.9 GB | Apache-2.0 |
| `Lightricks/LTX-Video` | text, picture | 704x512, 161 frames, 6 s | 28.4 GB | its own |
| `zai-org/CogVideoX-2b` | text | 720x480, 49 frames, 6 s | 13.8 GB | Apache-2.0 |
| `stabilityai/stable-video-diffusion-img2vid` | picture only | 1024x576, 14 frames, 2 s | 4.5 GB with `--variant fp16` | Stability AI community (commercial use needs registration) |
| `ali-vilab/text-to-video-ms-1.7b` | text | 256x256, 16 frames, 2 s | 3.7 GB with `--variant fp16` | CC-BY-NC, **non-commercial** |

`--offload` controls the GPU memory: `none` keeps the whole model there, `model` only the part in use, `sequential` only the
layer in use (needs least, slower); `auto` picks the fastest that fits the free memory, computation included. SANA-Video needs
about 9 GiB in `model` mode for its default 81 frames, so on an 8 GB card `auto` picks `sequential`, as it does for the other
three large models. On an RTX 5060 Ti 8 GB a step then takes about 13 s for 81 frames (about 12 minutes for a clip of 50 steps) and 5 s for
33 frames. Do not force `model` there: Windows then swaps GPU memory to main memory, and an 81-frame clip of only 30 steps took
84 minutes. Fewer `--frames` and `--steps` make any mode faster: 25 steps took under 7 minutes and still looked sharp.

The small `text-to-video-ms-1.7b` often draws a stock-photo watermark into its clips: use it for tests only.

### Music video planning – `video`
```bash
apexmusic video --info song.json [--lyrics lyrics.txt] [-f song.mp3] [--language english] [-o DIR]
apexmusic video -f song.mp3 [--lyrics lyrics.txt] [--language english] [-o DIR]
```
An LLM **"director"** (`MusicVideoDirector`) analyses the song and its lyrics, then proposes visual themes, aesthetics, a
storyline and a scene-by-scene plan with generation prompts, at most 10 seconds per scene. The plan is saved as
`<title>_music_video_plan.json` in the folder `-o` and its path is printed; `render` turns it into a video.
The song-info JSON carries `song_title`, `lyrics` (text or a list of lines), `clip_description`, `duration` (seconds, `mm:ss` or
`hh:mm:ss`), `prompt`, `language` (default: portuguese) and `audio_file` (see `docs/sample_song_info.json`), all optional. A music
file (`-f`) decides the duration, gives the title when there is no `--info`, and becomes the soundtrack of `render`.
`--language` wins over the `language` of the song info.

### Music video rendering – `render`
```bash
apexmusic render song_music_video_plan.json --max-scenes 2 -o preview.mp4      # try the first scenes
apexmusic render song_music_video_plan.json [-o song.mp4] [--audio song.mp3] [--size 832x480] [--fps 16] [--seed 1]
apexmusic render song_music_video_plan.json --mode stills                      # much faster
```
Generates one clip per scene, joins them and adds the soundtrack: `--audio`, else the `audio_file` of the plan. The song
decides the length of the video.

* `--mode video` (default) uses the video model of `generate-video` (`APEXMUSIC_VIDEO_MODEL` changes it). A scene longer than the
  clip of the model plays it forwards and backwards.
* `--mode stills` draws one picture per scene and slowly zooms into it. The picture comes from the backend of `image`
  (`LLMROUTER_IMAGE_PROVIDER`, `DIFFUSERS_IMAGE_MODEL`); mind the licence of the default model.

A four-minute song has at least 24 scenes: about five hours in `video` mode on an 8 GB RTX 5060 Ti. **Running the same command again after an
interruption generates only what is missing**: finished clips wait in `<output>_clips` next to the output, and are deleted when
the video is complete unless `--keep-clips` is given. A scene that fails is reported and shown in black; run the command again to
generate it.

### Video stylisation – `cartoon`
```bash
apexmusic cartoon -i input.mp4 -o output_cartoon.mp4 [--optical_flow]
```
A GPU pipeline: **NVDEC** hardware decoding → **AnimeGAN** (`face_paint_512_v2` by default; `celeba_distill`,
`face_paint_512_v1` and `paprika` are available from Python) in FP16 batches → **NVENC** hardware encoding through FFmpeg,
keeping the audio. The output is an `.mp4`, `.mov` or `.mkv`; it appears only when it is complete. `--codec` chooses the encoder:
`h264_nvenc` (default), `hevc_nvenc`, `av1_nvenc`, or `libx264` / `libx265` on the CPU. `--batch-size` (default 8) is halved
automatically when the GPU memory runs out.

`--optical_flow` (or `--optical-flow`) turns on **temporal stabilisation**
(`TemporalStabilizedAnimeGAN`, RAFT optical-flow warping of the previous stylised frame) to remove flicker between frames. The
models then run in FP32, one frame at a time, so the batch size does not make it faster.

Requires an NVIDIA GPU with CUDA (also for the CPU encoders) and FFmpeg/FFprobe with the chosen encoder; the CLI validates this
before starting. Library users configure everything through `PipelineConfig` (batch size, `cq`, encoder preset, …), where temporal
stabilisation is on unless `use_temporal_stabilization=False`.

### Publishing – `upload-youtube`
```bash
apexmusic upload-youtube video.mp4 -t "Title" -d "Description" --tags "ai music,metal" --privacy unlisted
```
YouTube Data API v3 with the OAuth 2.0 installed-app flow (browser consent on first use, token cached in
`.youtube_token.json` in the current folder) and **resumable** uploads in 8 MiB chunks. The client secret is `--oauth-file`, else
`YOUTUBE_CLIENT_SECRET`, else `client_secret.json`. Privacy: `public` (**the default**), `unlisted` or `private`.

### Browser automation – `bots`
Opens a list of URLs in many browser instances (Selenium with automatic fallback to the system browser), with parallelism
limits, a watchdog timer, process monitoring and automatic closure. See [apexmusic.processing.bots](#apexmusicprocessingbots).

### End to end – `pipeline`
```bash
apexmusic pipeline "Band Name" --topic "dark metal journey" --style "dark metal, aggressive, atmospheric" \
    --privacy unlisted [--language english] [--render-mode stills] [--skip-download] [--skip-render] [--skip-upload]
```
Runs: **download lyrics → write new lyrics → generate music → plan the video → render it → upload to YouTube**, stopping with a
clear error at the first failing step. Only a failed lyrics download is not fatal: the run continues with the files that
are already in `--lyrics-dir`. The Suno gateway must be running. FFmpeg and the YouTube login are checked before anything is
generated.

* Everything lands in `-o` (default `output`): the lyric index (`.chromadb`), `generated_lyrics.txt`, `music/*.mp3`,
  `song_info.json`, the plan and the video.
  When Suno returns several versions the first one is used; its length is the length of the video. The plan and the video are
  named after that track, so another run does not replace them.
* The song is called `<Topic> - Apex Music Machine`. The band is only the source of the style and is never published.
* `--render-mode stills` is much faster than the default `video`. If rendering is interrupted, continue with the `render` command
  that the pipeline prints. A video with failed (black) scenes is **not** uploaded.
* **The default privacy is `public`.** `--skip-upload` keeps the video local, `--skip-render` stops after the plan, and
  `--skip-download` reuses an existing lyric library.

### Diagnostics – `providers` and `test`
`apexmusic providers` prints every LLM and embedding provider with the reason it is or is not usable. `--json` prints the LLM
providers for scripts (`--json --embeddings` the embedding providers). `apexmusic test` checks the GPU with PyTorch, FFmpeg
and the providers, and prints one line for each.

### Paths
The default folders are `lyrics` (song library), `.chromadb` (its index) and `output` (lyrics packages, plans, pictures, clips)
inside `APEXMUSIC_HOME`; `APEXMUSIC_LYRICS_DIR`, `APEXMUSIC_INDEX_DIR` and `APEXMUSIC_OUTPUT_DIR` move one of them. When that is not set they are in `d:\dev\bots\apex` if this folder exists, else in the current folder
(see [`constants.py`](src/apexmusic/constants.py)). `generate-music` and `pipeline` write to `output` in the
current folder by default. The options `-d` / `--lyrics-dir`, `--db-path` and `-o` choose other places.

## Module Documentation

### apexmusic Package

Main package initialization and metadata.

**File**: `src/apexmusic/__init__.py`

Version: see `apexmusic --version` (read from the installed package metadata)  
Author: Jorge Albuquerque  
Email: sonoriabr@gmail.com

### apexmusic.__main__

Command-line interface (built with [Typer](https://typer.tiangolo.com/)); registered as the `apexmusic` console script.

**File**: `src/apexmusic/__main__.py`

- A global callback resolves `--verbose`, `--provider` and `--model` into a small state object that every command reads.
- Each command is a thin Typer function delegating to a `_handle_*` function that holds the logic and returns an exit code
  (handlers are plain functions, easy to unit-test).
- LLM objects are created only through `apexmusic.llm.chat.create_llm` (see below); nothing branches on provider names.
- Handlers raise expected failures; one wrapper turns them into an error message and exit code 1.
- The `pipeline` command passes the exact files of one step to the next and names the step that failed.

```bash
apexmusic --verbose chat
apexmusic --provider ollama --model qwen3:8b video -f song.mp3
apexmusic providers            # which LLM providers are usable right now
```

### apexmusic.constants

Configuration constants and defaults.

**File**: `src/apexmusic/constants.py`

**Constants**:
- `DEFAULT_OLLAMA_MODEL = 'qwen3.5:9b-q4_K_M'`: Default Ollama model name (application default; env `OLLAMA_MODEL` and `--model` override it)
- `DEFAULT_OLLAMA_EMBEDDING = 'qwen3-embedding:4b'`: Application default of the `ollama` embedding provider
- `DEFAULT_CLAUDE_MODEL = 'claude-sonnet-4-6'`: Default model of the `claude` (Anthropic API) provider
- `DEFAULT_IMAGE_PROVIDER = 'diffusers'`: Image backend when nothing else selects one
- `DEFAULT_SAMPLE_LYRICS_DIR`, `DEFAULT_VECTORDB_DIR`, `DEFAULT_OUTPUT_DIR`, `DEFAULT_OUTPUT_LYRICS_DIR`: Default folders (see [Paths](#paths))

### apexmusic.config

**File**: `src/apexmusic/config.py`

`SETTINGS` lists every setting with its environment variable, type and default. `load()` runs when the package is imported and
copies the values of `apexmusic.toml` into the variables that are not set; `value("video.steps")` returns a checked, typed value.
After changing `SETTINGS`, write `config.example_text()` to `apexmusic.example.toml` (a test compares them). See
[Configuration](#configuration).

### apexmusic.media and apexmusic.common

**Files**: `src/apexmusic/media.py`, `src/apexmusic/common.py`

FFmpeg helpers (`probe_duration`, `encode_frames`, `concat_clips`, …), which raise `MediaError` (a `RuntimeError`) with FFmpeg's own
message, and small parsers (`safe_filename`, `parse_duration`, `parse_size`).

---

## LLM Package (apexmusic.llm)

Handles interaction with language models and document processing.

### apexmusic.llm.chat

Thin integration layer over [`pyllmrouter`](https://github.com/fortalbrz/pyllmrouter), the reusable package that
holds every LLM provider implementation.

**File**: `src/apexmusic/llm/chat.py`

| Symbol | Description |
|---|---|
| `create_llm(provider=None, model=None, **kwargs)` | Create the chat backend. **Use this instead of instantiating provider classes.** |
| `AbstractChat` | Alias of `pyllmrouter.BaseChat`: `chat()`, `chat_stream()`, `achat()`, `set_system_message()`, `get_history()`, `reset_conversation()`, `verify_connection()` |
| `LLMError` | Raised for every LLM failure (alias of `pyllmrouter.LLMError`) |
| `APEX_DEFAULT_MODELS` | Application model defaults per provider (`claude` → `DEFAULT_CLAUDE_MODEL`, `ollama` → `DEFAULT_OLLAMA_MODEL`) |

```python
from apexmusic.llm.chat import create_llm

chat = create_llm()                      # nothing set -> auto-detect the first available provider
chat = create_llm("ollama")              # explicit provider, application default model
chat = create_llm("claude", "claude-sonnet-4-6")
chat.set_system_message("You are a music theory expert. Be concise.")
print(chat.chat("Write a song chorus about midnight"))
for token in chat.chat_stream("And a bridge?"):
    print(token, end="")
```

All history, streaming and error semantics are those of `pyllmrouter.BaseChat` (a failed or aborted turn is rolled
back; every failure is an `LLMError`). See the [pyllmrouter README](https://github.com/fortalbrz/pyllmrouter#readme)
for the complete API.

### apexmusic.llm.embeddings

The same thin layer for **text embeddings** (lyric RAG); see [Embeddings](#embeddings-through-pyllmrouter-too).

**File**: `src/apexmusic/llm/embeddings.py`

| Symbol | Description |
|---|---|
| `create_app_embedder(provider=None, model=None, **kwargs)` | Create the embedder (any `pyllmrouter` embedding provider). **The only way embeddings are created.** |
| `APEX_DEFAULT_EMBEDDING_MODELS` | Application embedding defaults per provider (`ollama` → `DEFAULT_OLLAMA_EMBEDDING`) |
| `collection_name(signature)` | ChromaDB collection of one embedding space (`lyrics` for the legacy Ollama space) |

## LLM providers (pyllmrouter)

All provider logic lives in a separate, reusable project: **[pyllmrouter](https://github.com/fortalbrz/pyllmrouter)** – "one chat
interface, eight LLM backends, automatic provider detection – thread-safe and async". Apex depends on it from
PyPI (`pyllmrouter[all]>=0.4.7`, pinned by `uv.lock`) and only adds
application defaults on top. The pyllmrouter README has the full guides (install and sign-in steps with screenshots for
Claude, Antigravity and Codex), the Python API, the concurrency/async contract and troubleshooting.

What this gives Apex: a Claude subscription, an API key, a Google AI plan, a ChatGPT plan or a local model all work with the
same commands; batch jobs can share a chat across threads or use one per worker; async code never blocks its event loop;
and transient failures (connection refused, HTTP 429/5xx) are retried before any output is produced.

### Embeddings through pyllmrouter too

**Text generation, embeddings and pictures from a text all go through pyllmrouter** (a test fails if any module imports
an LLM SDK such as `ollama`, `anthropic` or `google.genai`, or hard-codes a model endpoint). It has no API for reference
pictures and video, so those, and the cartoon models, run directly on PyTorch. Embeddings follow the same rules as
chat, restricted to the providers that have an embeddings API:

| Provider | Embeddings | Default embedding model |
|---|---|---|
| `gemini` | yes | `gemini-embedding-001` (`GEMINI_EMBED_MODEL`) |
| `ollama` | yes | `qwen3-embedding:4b` (application default; `OLLAMA_EMBED_MODEL` / `--embedding-model`) |
| `llamacpp` | yes (server started with `--embeddings`; `LLAMACPP_EMBED_SERVER`) | the loaded model |
| `claude-agent-*`, `claude`, `antigravity`, `codex` | **no** – asking for them is a clear error | – |

1. Set explicitly – `--embedding-provider NAME`, else `EMBEDDING_BACKEND`, else `LLMROUTER_EMBEDDING_PROVIDER`, else
   `embedding_provider` in `~/.llmrouter/config.toml` → used, not probed.
2. **Nothing set** → auto-detection over `gemini` → `ollama` → `llamacpp`; the probe checks that the **model exists** (for Ollama:
   `ollama pull qwen3-embedding:4b`). `apexmusic providers --embeddings` shows the result.

```bash
apexmusic --embedding-provider ollama lyrics "midnight rain"
apexmusic --embedding-provider gemini --embedding-model gemini-embedding-001 infer-lyrics "midnight rain" --reindex
apexmusic providers --embeddings
```

Give `--embedding-model` together with `--embedding-provider`: a model name belongs to one provider.

> **Cloud embeddings send your lyric text to that provider.** Auto-detection is consistent with chat (first available), so a
> machine with `GEMINI_API_KEY` set and no `--embedding-provider` will embed through Gemini. Pin `--embedding-provider ollama`
> (or `EMBEDDING_BACKEND=ollama`) to keep lyrics local. Vectors of different providers/models are never mixed: each embedding
> space has its own ChromaDB collection (a new one is indexed on first use; `--reindex` rebuilds the current one).

**Which provider?** Local providers (`ollama`, `llamacpp`) are free, private and offline; cloud providers are stronger
at long-form creative writing. Subscription-backed ones (`claude-agent-*`, `antigravity`, `codex`) need no API billing but
are meant for your own local automation. `apexmusic providers` shows what is usable on *this* machine:

```text
$ apexmusic providers
LLM providers (auto-detection picks the first available, top to bottom):
  1. [-- ] claude-agent-token   CLAUDE_CODE_OAUTH_TOKEN is not set
  2. [-- ] claude-agent-login   claude CLI is not logged in (run: claude auth login)
  3. [OK ] anthropic            ANTHROPIC_API_KEY is set
  4. [OK ] gemini               GEMINI_API_KEY is set
  5. [-- ] antigravity          agy found (...) but not signed in: run `agy` and finish the browser sign-in
  6. [OK ] codex                signed in (API key) [SDK]
  7. [OK ] ollama               server http://localhost:11434 reachable, 7 model(s) pulled
  8. [-- ] llamacpp             server http://localhost:8080 not reachable (ConnectTimeout)
Embedding providers (lyric RAG; auto-detection picks the first available, top to bottom):
  ...
```

Every LLM-backed command (`chat`, `video`, `infer-lyrics`, `lyrics`, ...) resolves its provider the same way.

**Provider selection**

1. A provider is set - `--backend NAME` (`infer-lyrics` / `lyrics` only) or the global `--provider NAME`, else the
   `LLM_BACKEND` environment variable, else `LLMROUTER_PROVIDER`, else `provider` in the pyllmrouter configuration file
   `~/.llmrouter/config.toml` (first one wins) -> that provider is used and nothing is probed. `--model` works the
   same way (`--model` on the command, else the global `--model`).
2. **Nothing is set** -> auto-detection: all providers are checked in the priority order below (or that of `providers` in
   the configuration file) and the first available one is used. If none works, the error lists the reason for each.

| # | `--provider` | Backend | Credential / requirement |
|---|---|---|---|
| 1 | `claude-agent-token` | Claude Agent SDK | `CLAUDE_CODE_OAUTH_TOKEN` (create with `claude setup-token`) |
| 2 | `claude-agent-login` | Claude Agent SDK | interactive login: `claude auth login` |
| 3 | `claude` (= `anthropic`) | Claude API | `ANTHROPIC_API_KEY` |
| 4 | `gemini` | Gemini API (`google-genai`) | `GEMINI_API_KEY` |
| 5 | `antigravity` (alias `agy`) | Antigravity CLI via `subprocess` | install `agy` (Windows PowerShell `irm https://antigravity.google/cli/install.ps1 \| iex`; Linux/macOS/WSL `curl -fsSL https://antigravity.google/cli/install.sh \| bash`), then run `agy` once to sign in with Google |
| 6 | `codex` | OpenAI Codex (official Python SDK `openai_codex` or CLI) | `npm install -g @openai/codex`, run `codex` and choose **Sign in with ChatGPT** (Plus / Pro / Business plans) |
| 7 | `ollama` | Ollama server | `ollama serve` (`OLLAMA_SERVER`, default `http://localhost:11434`) |
| 8 | `llamacpp` | llama.cpp `llama-server` | `llama-server -m model.gguf --jinja` (`LLAMACPP_SERVER`, default `http://localhost:8080`) |

```bash
apexmusic providers                       # table: which providers are usable and why not
apexmusic providers --json                # machine-readable
apexmusic chat                            # auto-detected provider
apexmusic --provider gemini chat          # explicit provider
apexmusic --provider ollama --model qwen3:8b lyrics "midnight rain"
apexmusic lyrics "midnight rain" --backend claude
LLM_BACKEND=ollama apexmusic infer-lyrics "midnight rain"
```

**Models** - precedence, highest first: `--model` -> the provider's environment variable (`CLAUDE_MODEL`,
`OLLAMA_MODEL`, `GEMINI_MODEL`, `LLAMACPP_MODEL`) -> `model` under `[capabilities.<provider>]` in
`~/.llmrouter/config.toml` -> the application default (`DEFAULT_CLAUDE_MODEL` for `claude`, `DEFAULT_OLLAMA_MODEL` for
`ollama`) -> the provider's own default. Providers 1, 2, 4, 5, 6 and 8 have no application default.

**The configuration file** is created by pyllmrouter with its default values on first use, and applies to every program that uses
pyllmrouter ([all settings](https://github.com/fortalbrz/pyllmrouter#configuration-file)). Two of them can move work to another provider, and
both are off by default: `failover` (when no provider is set, a failing one is replaced by the next; `--model` then needs
`--provider`) and `switch_on_quota` or `LLMROUTER_SWITCH_ON_QUOTA=1` (a conversation that hits a quota or token limit continues on the next provider, **even
from a local model to a cloud provider**).

**Web search** is off for everything Apex generates, whatever the configuration says. Only `chat` follows your own setting
(`LLMROUTER_WEB_SEARCH`).

> **Behaviour change.** `--provider` used to default to `ollama` and `lyrics --backend` to `claude`. Both are now
> *unset*, so the first available provider is auto-detected. To pin the old behaviour, pass
> `--provider ollama` / `--backend claude` or set `LLM_BACKEND`.

Notes: Google ended "Sign in with Google" in the legacy Gemini CLI for individual accounts on 2026-06-18, so `gemini-cli`
was replaced by `antigravity` (`agy`; the old name still works as a deprecated alias). The Agent SDK tiers, `antigravity` and `codex` do not support `temperature` / `max_tokens` (ignored); the Claude API
tier never sends `temperature` (current Claude models reject it). See the
[pyllmrouter provider guides](https://github.com/fortalbrz/pyllmrouter#provider-guides) for details.

### apexmusic.llm.image

Image generation through pyllmrouter, and image and video generation with local Hugging Face diffusers models.

**File**: `src/apexmusic/llm/image.py`

#### `generate_image(prompt, *, provider=None, model=None, size=None, seed=None) -> GeneratedImage`

One picture from a text with any pyllmrouter image backend; what the `image` command uses.

- Backend: `provider`, else `LLMROUTER_IMAGE_PROVIDER`, else `[image] provider` of the pyllmrouter configuration file, else
  `diffusers`; `"auto"` = the first usable one
- `size` is `"WIDTHxHEIGHT"`; `seed` works with `diffusers` only
- The result has `data` (bytes), `mime`, `provider`, `model`, `suffix` and `save(path)`; every failure is an `LLMError`

```python
from apexmusic.llm.image import generate_image

picture = generate_image("a lighthouse at dawn, watercolour", size="768x512", seed=1)
picture.save("lighthouse.png")
```

#### ImageGenerator

Generate images from text prompts with optional reference image guidance, always with a local Stable Diffusion model.

**Features**:
- Text-to-image generation using Stable Diffusion
- Reference image guidance for conditional generation
- The model is loaded on first use; use the generator in a `with` block, or call `close()`, to free the GPU memory
- Custom model selection and parameters
- GPU/CPU device support with automatic selection

**Attributes**:
- `model_id` (str): Hugging Face model ID for Stable Diffusion
- `device` (str): Device for inference ("cuda" or "cpu")
- `dtype` (torch.dtype): Data type for inference (float32 or float16)

**Constructor**:
```python
def __init__(
    self,
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    device: str | None = None,
    dtype: torch.dtype | None = None,
    enable_attention_slicing: bool = False,
)
```

**Parameters**:
- `model_id` (str): Hugging Face model identifier. Default: "stable-diffusion-v1-5/stable-diffusion-v1-5"
- `device` (str, optional): Compute device ("cuda" for GPU or "cpu"). None selects CUDA if available
- `dtype` (torch.dtype, optional): Data type for inference. None selects by device:
  - `torch.float16`: Faster, uses less memory (for CUDA)
  - `torch.float32`: Higher precision, slower (recommended for CPU)
- `enable_attention_slicing` (bool): Saves memory but is slower. Default: False

##### `generate_from_prompt(prompt, negative_prompt=None, height=512, width=512, ...) -> List[Image.Image]`

Generate images from a text prompt.

**Parameters**:
- `prompt` (str): Text description of the image to generate
- `negative_prompt` (str, optional): Description of what NOT to include in the image
- `height` (int): Height of generated image in pixels. Default: 512
- `width` (int): Width of generated image in pixels. Default: 512
- `num_inference_steps` (int): Number of denoising steps. Higher = better quality but slower. Default: 50
- `guidance_scale` (float): Strength of prompt guidance (0.0 to 20.0). Higher = follow prompt more closely. Default: 7.5
- `num_images_per_prompt` (int): Number of images per prompt. Default: 1
- `seed` (int, optional): Random seed for reproducibility

**Returns**: List of PIL Image objects

**Example**:
```python
from apexmusic.llm.image import ImageGenerator

generator = ImageGenerator()

# Generate a single image
images = generator.generate_from_prompt(
    prompt="A dark cyberpunk cityscape at night with neon lights",
    negative_prompt="blurry, low quality, grainy",
    num_inference_steps=50,
    guidance_scale=7.5,
    seed=42
)

# Save the image
images[0].save("output.png")

# Generate multiple variations
images = generator.generate_from_prompt(
    prompt="Abstract music visualizer",
    num_images_per_prompt=4
)
```

##### `generate_from_reference(prompt, reference_image, negative_prompt=None, strength=0.75, ...) -> List[Image.Image]`

Generate images using a reference image and text prompt.

**Parameters**:
- `prompt` (str): Text description of the image to generate
- `reference_image` (str/Path/Image.Image): Path or PIL Image object for guidance
- `negative_prompt` (str, optional): Description of what NOT to include
- `strength` (float): How much to transform the reference (0.0 to 1.0). Default: 0.75
  - Lower values: Preserve more of reference image structure
  - Higher values: More creative deviation from reference
- `num_inference_steps` (int): Number of denoising steps. Default: 50
- `guidance_scale` (float): Strength of prompt guidance. Default: 7.5
- `num_images_per_prompt` (int): Number of images to generate. Default: 1
- `seed` (int, optional): Random seed for reproducibility
- `max_side` (int): A larger reference is reduced to this longest side. Default: 512

**Returns**: List of PIL Image objects

**Example**:
```python
from apexmusic.llm.image import ImageGenerator

# Use reference image to guide generation
with ImageGenerator() as generator:
    images = generator.generate_from_reference(
        prompt="Transform to dark cyberpunk style",
        reference_image="original_photo.jpg",
        strength=0.75,
        guidance_scale=7.5
    )
images[0].save("cyberpunk.png")
```

#### VideoGenerator

Generate short clips from a text or a reference picture with a local diffusers video model; what `generate-video` and
`render` use. The models with presets are listed under `generate-video` above; others run with the defaults of their pipeline.

**Constructor**:
```python
def __init__(
    self,
    model_id: str | None = None,       # None: APEXMUSIC_VIDEO_MODEL, else SANA-Video 2B
    device: str | None = None,
    dtype: torch.dtype | None = None,
    enable_attention_slicing: bool = False,
    *,
    variant: str | None = None,        # weight files to download, e.g. "fp16"
    offload: str = "auto",             # "auto" | "none" | "model" | "sequential"
)
```

- `generate(prompt, reference_image=None, negative_prompt=None, num_frames=None, num_inference_steps=None, guidance_scale=None,
  height=None, width=None, seed=None)` returns the frames as PIL images. None = the default of the model. Sizes and frame
  counts it cannot produce are rounded. A request the model cannot serve (e.g. a picture for a text-only model) is a
  `ValueError` before anything large is downloaded.
- `frames_to_video(frames, output_path, fps=None, audio_path=None)` writes an MP4 and returns its path. `fps` None = the
  rate of the model; the picture decides the length.
- `fps` is the frame rate of the model; `close()`, or the end of the `with` block, frees the GPU memory.

**Example**:
```python
from apexmusic.llm.image import VideoGenerator

with VideoGenerator() as generator:
    frames = generator.generate("waves rolling onto a sandy beach at sunset", seed=1)
    generator.frames_to_video(frames, "beach.mp4")
    frames = generator.generate("the clouds start to drift", reference_image="photo.jpg")
    generator.frames_to_video(frames, "photo.mp4", audio_path="song.mp3")
```

---

### apexmusic.llm.musicvideo

Music video director service for orchestrating video concept creation.

**File**: `src/apexmusic/llm/musicvideo.py`

#### Enums

##### `MusicSection`
Enumeration of music sections found in song lyrics.

**Values**:
- `INTRO`: Introductory section
- `VERSE`: Verse section
- `PRE_CHORUS`: Section before chorus
- `CHORUS`: Chorus/refrain section
- `BREAK`: Musical break or bridge
- `OUTRO`: Concluding section

#### Data Classes

##### `Scene`
Represents a single scene in the music video sequence.

**Attributes**:
- `sequence_number` (int): Position in sequence
- `start_time` (float): Scene start time in seconds
- `end_time` (float): Scene end time in seconds
- `duration` (float): Scene duration in seconds
- `section_type` (str): Type of music section (from MusicSection)
- `description` (str): Detailed scene description
- `visual_elements` (List[str]): Visual components in the scene
- `mood` (str): Emotional mood of the scene
- `camera_movement` (str): Camera movement description
- `kling_prompt` (str, optional): Prompt for video generation; what `render` uses

##### `MusicAnalysis`
Results of music sentiment and structural analysis.

**Attributes**:
- `overall_sentiment` (str): Overall emotional tone
- `emotional_arc` (str): How emotions progress through the song
- `dominant_feelings` (List[str]): Primary emotions present
- `key_themes` (List[str]): Main themes or topics
- `suggested_aesthetics` (List[str]): Visual style suggestions
- `color_palette` (List[str]): Recommended colors
- `video_title` (str): Generated video title
- `video_description` (str): Generated video description

##### `VideoConceptPlan`
Complete music video concept plan.

**Attributes**:
- `concept_title` (str): Title of the video concept
- `concept_description` (str): Detailed concept description
- `visual_style` (str): Overall visual aesthetic
- `narrative_arc` (str): Story structure and progression
- `key_visual_metaphors` (List[str]): Visual symbolism used
- `color_scheme` (Dict[str, str]): Color palette with meanings
- `camera_style` (str): Camera work and framing style
- `overall_mood` (str): Emotional tone throughout

#### MusicVideoDirector

Service class for orchestrating music video creation using LLM capabilities.

**Attributes**:
- `lyrics` (str): Song lyrics with section annotations
- `duration` (timedelta): Total song duration
- `clip_description` (str): General description or creative direction
- `failed_prompts` (List[int]): Scenes whose prompt was made from the scene description because the LLM failed
- `chat_service` (AbstractChat): LLM service instance for analysis; its history is cleared before every request
- `artist_name` (str): Artist name for context (default: "Apex Music Machine")

**Constructor**:
```python
def __init__(self, llm_service: AbstractChat, artist_name: str = "Apex Music Machine") -> None
```

**Parameters**:
- `llm_service` (AbstractChat): Initialized chat service (any pyllmrouter provider, see `create_llm`)
- `artist_name` (str): Artist name for video context

**Example**:
```python
from datetime import timedelta

from apexmusic.llm.chat import create_llm
from apexmusic.llm.musicvideo import MusicVideoDirector

llm = create_llm()   # auto-detected provider
director = MusicVideoDirector(llm, artist_name="Your Band Name")

# Describe the song (this starts a new plan)
director.run(
    clip_description="A dark, atmospheric journey through midnight",
    song_title="Midnight Dreams",
    lyrics="Your song lyrics here...",
    duration=timedelta(minutes=4),
    language="english"
)

# Analyze it, create the concept, the scenes and their prompts (this calls the LLM)
plan = director.get_full_plan()
print(plan)

# Save for later use
director.save("video_plan.json")
```

---

## Processing Package (apexmusic.processing)

Handles video and browser automation operations.

### apexmusic.processing.bots

Browser automation module for opening and managing multiple browser instances.

**File**: `src/apexmusic/processing/bots.py`

#### BrowserBot

Manages multiple browser instances for parallel operations.

**Features**:
- Opens multiple browser windows to specified URLs
- Supports Selenium (recommended) with fallback to webbrowser module
- Automatic or manual closing of instances
- Thread-safe parallel browser management
- Automatic device driver detection

**Attributes**:
- `use_selenium` (bool): Whether to use Selenium for browser automation
- `browser_instances` (List): List of active browser instances
- `processes` (List[subprocess.Popen]): Subprocess handles
- `threads` (List[threading.Thread]): Managed threads
- `selenium_available` (bool): Flag indicating Selenium availability

**Constructor**:
```python
def __init__(self, use_selenium: bool = True):
```

**Parameters**:
- `use_selenium` (bool): Prefer Selenium. Falls back to webbrowser if unavailable. Default: True

##### `open_browsers(urls, num_instances=1, duration_seconds=60, auto_close=True) -> None`

Open multiple browser instances with specified URLs.

**Parameters**:
- `urls` (str or List[str]): Single URL or list of URLs
  - Example: `'https://www.youtube.com/watch?v=...'`
  - Or: `['https://url1.com', 'https://url2.com']`
- `num_instances` (int): Number of browser windows per URL. Default: 1
  - Total opened = len(urls) × num_instances
- `duration_seconds` (int): Time in seconds before auto-closing. Default: 60
- `auto_close` (bool): Automatically close after duration. Default: True

**Example**:
```python
from apexmusic.processing.bots import BrowserBot

bot = BrowserBot(use_selenium=True)

# Open single URL in 5 browsers for 30 seconds
bot.open_browsers(
    urls="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    num_instances=5,
    duration_seconds=30,
    auto_close=True
)

# Open multiple URLs, 3 instances each, manual close
bot.open_browsers(
    urls=["https://youtube.com/watch?v=...", "https://youtube.com/watch?v=..."],
    num_instances=3,
    auto_close=False
)

# Later close manually
bot.close_all()
```

##### `close_all() -> None`

Close all open browser instances (both Selenium and webbrowser).

**Example**:
```python
bot.close_all()  # Closes all instances
```

**Error Handling**:
- Gracefully falls back from Selenium to webbrowser if Selenium not installed
- Handles individual browser crashes without affecting others
- Thread-safe closing of all instances

---

### apexmusic.processing.video

Music video generator service orchestrating the complete creation workflow.

**File**: `src/apexmusic/processing/video.py`

#### MusicVideoGenerator

Plans the music video of a song based on its description and lyrics; `MusicVideoRenderer` (below) makes the video.

**Features**:
- Analyzes the lyrics using LLM services
- Generates creative video concepts
- Creates visual theme, aesthetic, and storyline
- Produces scene sequences with prompts for video generation
- Supports multiple languages
- Outputs detailed film/video planning documents

**Attributes**:
- `artist_name` (str): Name of the artist
- `llm_service` (AbstractChat): Language model service instance
- `director` (MusicVideoDirector): Director service for orchestration

**Constructor**:
```python
def __init__(self, llm_service: AbstractChat, **kwargs) -> None
```

**Parameters**:
- `llm_service` (AbstractChat, optional): Initialized chat service. Created with `create_llm` if None
- **Keyword Arguments**:
  - `provider` (str): pyllmrouter provider when creating the service (blank = auto-detect)
  - `model` (str): Model name when creating the service
  - `base_url` (str): Ollama server URL (selects the `ollama` provider)
  - `artist_name` (str): Artist name for context (default: "Apex Music Machine")

##### `run(clip_description: str, *, output_dir=None, **kwargs) -> Path`

Plan the video, save the plan and return its path.

**Parameters**:
- `clip_description` (str): General description or creative direction for the video
- `output_dir` (str or Path, optional): Folder of the plan, created when missing. Default: the default output folder

**Keyword Arguments**:
- `song_title` (str): Title of the song (default: "untitled")
- `lyrics` (str): Full lyrics of the song (default: "")
- `duration` (timedelta, seconds or `"mm:ss"`): Total song duration (default: 4 minutes)
- `prompt` (str): Additional creative prompt (default: "")
- `language` (str): Language for analysis (default: "portuguese")
- `audio_file` (str or Path): The song, noted in the plan (default: none)

**Raises**: `LLMError` when the LLM fails or returns no scenes. Scene prompts it fails on are made from the scene descriptions; only
when all of them failed is this an error too, and the plan is saved first

**Example**:
```python
from apexmusic.processing.video import MusicVideoGenerator
from apexmusic.llm.chat import create_llm
from datetime import timedelta

# With existing LLM service
llm = create_llm("ollama")
generator = MusicVideoGenerator(llm, artist_name="Apex Band")

# Plan the video
plan = generator.run(
    clip_description="Dark atmospheric visuals with neon accents",
    output_dir="plans",
    song_title="Midnight Echo",
    lyrics="Your full song lyrics...",
    duration=timedelta(minutes=3, seconds=45),
    language="english"
)
print(plan)   # plans/Midnight_Echo_music_video_plan.json

# Or with auto-creation of LLM service
generator = MusicVideoGenerator(
    llm_service=None,
    provider="ollama",
    model="qwen3:8b",
    artist_name="Your Band"
)

generator.run(
    clip_description="Abstract cyberpunk narrative",
    song_title="Digital Dreams",
    lyrics="...",
    duration=timedelta(minutes=4)
)
```

**Output**: `<output_dir>/<song title>_music_video_plan.json` with the analysis, the concept and the timed scenes with their
generation prompts. Characters that file names cannot contain are removed from the title.

---

### apexmusic.processing.render

Turns a plan into a finished video.

**File**: `src/apexmusic/processing/render.py`

#### MusicVideoRenderer

**Constructor**:
```python
def __init__(
    self,
    video_generator: VideoBackend | None = None,            # mode="video"; None: VideoGenerator()
    image_generator: Callable[..., Any] | None = None,      # mode="stills"; None: generate_image
    *,
    image_provider: str | None = None,                      # backend and model for generate_image
    image_model: str | None = None,
)
```

##### `render(plan, output, *, audio=None, mode="video", size=(832, 480), fps=16, seed=None, max_scenes=None, keep_clips=False) -> RenderReport`

- `plan` is a plan or the path of its JSON file, `output` the `.mp4`
- `audio` is the soundtrack and decides the length. The `audio_file` of the plan is **not** used automatically (the command does that)
- Invalid settings raise `ValueError` before a model is loaded; `RuntimeError` when every scene failed
- The `RenderReport` has `output`, `n_total`, `n_success`, `n_failed` and `failures` (scene and reason). Failed scenes are black;
  calling `render` again makes only those

**Example**:
```python
from apexmusic.llm.image import VideoGenerator
from apexmusic.processing.render import MusicVideoRenderer

renderer = MusicVideoRenderer(VideoGenerator())
report = renderer.render(
    "plans/Midnight_Echo_music_video_plan.json",
    "midnight_echo.mp4",
    audio="midnight_echo.mp3",
    seed=1
)
print(f"{report.output}: {report.n_success} of {report.n_total} scenes")

# one picture per scene instead, with a model of your choice
renderer = MusicVideoRenderer(image_provider="diffusers", image_model="stable-diffusion-v1-5/stable-diffusion-v1-5")
renderer.render("plans/Midnight_Echo_music_video_plan.json", "stills.mp4", audio="midnight_echo.mp3", mode="stills")
```

---

## Project Structure

```
apexmusicmachine/
├── src/apexmusic/
│   ├── __init__.py                 # Package metadata
│   ├── __main__.py                 # Typer CLI (all commands)
│   ├── config.py                   # apexmusic.toml and the environment variables behind it
│   ├── constants.py                # Defaults (models, folders)
│   ├── common.py                   # File names, durations, sizes
│   ├── media.py                    # FFmpeg / FFprobe helpers
│   ├── llm/
│   │   ├── chat.py                 # create_llm(): thin layer over pyllmrouter + application model defaults
│   │   ├── embeddings.py           # create_app_embedder(): embeddings over pyllmrouter + collection naming
│   │   ├── image.py                # generate_image (pyllmrouter), ImageGenerator / VideoGenerator (diffusers)
│   │   └── musicvideo.py           # MusicVideoDirector (LLM-planned scenes and prompts)
│   └── processing/
│       ├── lyrics.py               # Genius / AZLyrics downloader
│       ├── inference.py            # LyricInferenceEngine (ChromaDB RAG + LLM)
│       ├── translation.py          # LyricsTranslationService (title, analysis, post, translations)
│       ├── suno.py                 # SunoGateway (Docker) + SunoClient (REST)
│       ├── video.py                # MusicVideoGenerator (the plan)
│       ├── render.py               # MusicVideoRenderer (the plan as an MP4)
│       ├── cartoonizer.py          # AnimeGAN + optional optical-flow stabilisation (NVDEC/NVENC)
│       ├── youtube.py              # YouTubeUploader (OAuth, resumable upload)
│       └── bots.py                 # BrowserBot
├── tests/                          # pytest suite (offline); tests/live runs real models on the GPU
├── docs/                           # index.html (generated from this README), agent guides, samples
├── batches/                        # Windows helper scripts (build, test, lyrics, bots)
├── apexmusic.example.toml          # every setting, explained
├── pyproject.toml / uv.lock        # dependencies (pyllmrouter is pinned in the lock)
├── ruff.toml                       # lint + format rules
├── AGENTS.md / CLAUDE.md           # contributor guidelines
└── README.md                       # this file
```

## Dependencies

### Core Dependencies
- **typer**: the command-line interface
- **pyllmrouter[all]** (from PyPI): provider-agnostic LLM chat, embeddings and text-to-image – Claude Agent SDK / API, Gemini API, Antigravity CLI, OpenAI Codex, Ollama, llama.cpp ([repo](https://github.com/fortalbrz/pyllmrouter))
- **chromadb**: vector store for the lyric RAG
- **torch**, **torchvision**: the AnimeGAN cartoonizer and everything below; `uv` takes the CUDA builds
- **diffusers**, **transformers**, **accelerate**, **sentencepiece**, **ftfy**: local image / video generation
- **requests**, **beautifulsoup4**: lyric download (Genius API, AZLyrics scraping) and the Suno gateway client
- **google-api-python-client**, **google-auth-httplib2**, **google-auth-oauthlib**: YouTube upload

### Development Dependencies (group `dev`, installed by `uv sync`)
- **pytest**, **pytest-cov**: tests and coverage
- **ruff**: lint and format · **pyrefly**: type checking

### External tools
- **FFmpeg / FFprobe** (`generate-video`, `render`, `pipeline`; with NVENC for `cartoon`), **Docker** (Suno gateway), an LLM/embedding backend of your choice (e.g. **Ollama**), **Selenium** (optional, `bots`)

## Configuration

Each setting is looked up in this order, and the first value found is used:

1. the option of the command, e.g. `--steps 25`
2. the environment variable, e.g. `APEXMUSIC_VIDEO_STEPS=25`, also from a [`.env` file](#the-env-file)
3. the [configuration file](#configuration-file) `apexmusic.toml`
4. the built-in default

### Configuration File

`apexmusic.toml` holds the settings that should apply to every run. It is optional.

```bash
apexmusic config init    # write a commented apexmusic.toml in the current folder; it never replaces one
apexmusic config         # list every setting, its value and where that comes from
apexmusic config path    # print the file in use
```

```toml
[llm]
provider = "ollama"
ollama_model = "qwen3.5:9b-q4_K_M"

[paths]
output = "output"          # a relative path starts at the folder of this file

[video]
steps = 25

[render]
mode = "stills"

[youtube]
privacy = "unlisted"
```

[`apexmusic.example.toml`](apexmusic.example.toml) lists every setting with its description, allowed values, default and
environment variable. The sections are `paths`, `llm`, `embeddings`, `image`, `video`, `render`, `cartoon`, `lyrics`, `suno`,
`youtube`, `pipeline` and `bots`.

- **Where it is searched:** the current folder, the folders above it, the source checkout, `~/.apexmusic`. The first file found is
  used alone. `APEXMUSIC_CONFIG` names another file, or switches this off with `off`.
- **Mistakes:** an unknown name, a wrong type or an invalid value stops every command, with the name of the setting.
- **Secrets** (API keys, tokens, cookies) are refused: put them in `.env`.
- **pyllmrouter:** its own `~/.llmrouter/config.toml` still works; a setting of `apexmusic.toml` wins over it.
- **Windows paths:** write `"d:/music"` or `'d:\music'`.

### The .env File

Environment variables can be written, without `export`, in a file called `.env`, which is loaded when it exists. Apex reads the
one of a source checkout and then the one of the current folder (or the nearest folder above it); pyllmrouter also reads
`~/.llmrouter/.env`. A variable that is already set always wins. Never commit this file.

### Environment Variables

```bash
# Provider selection (all optional; unset = auto-detect, see "LLM providers")
export LLM_BACKEND="ollama"            # same names as --provider; or LLMROUTER_PROVIDER

# Credentials / servers, one block per provider you use
export CLAUDE_CODE_OAUTH_TOKEN="..."   # claude-agent-token   (claude setup-token)
export ANTHROPIC_API_KEY="sk-ant-..."  # claude (API)
export GEMINI_API_KEY="..."            # gemini
export OLLAMA_SERVER="http://localhost:11434"
export LLAMACPP_SERVER="http://localhost:8080"

# Model overrides (rank below --model, above the application defaults)
export CLAUDE_MODEL="claude-sonnet-4-6"
export OLLAMA_MODEL="qwen3:8b"
export GEMINI_MODEL="gemini-3.5-flash"

# Images and video
export LLMROUTER_IMAGE_PROVIDER="diffusers"      # diffusers (default) | gemini | openai | antigravity | claude | codex | auto
export DIFFUSERS_IMAGE_MODEL="stable-diffusion-v1-5/stable-diffusion-v1-5"   # default: stabilityai/sdxl-turbo (non-commercial)
export GEMINI_IMAGE_MODEL="gemini-2.5-flash-image"
export OPENAI_API_KEY="sk-..."                   # openai image backend
export OPENAI_IMAGE_MODEL="gpt-image-2.5"
export APEXMUSIC_VIDEO_MODEL="Efficient-Large-Model/SANA-Video_2B_480p_diffusers"   # generate-video, render, pipeline

# Folders
export APEXMUSIC_HOME="$HOME/apexmusic"          # default folders of lyrics, index and output (see "Paths")

# Other pipeline steps
export EMBEDDING_BACKEND="ollama"                # embedding provider (gemini | ollama | llamacpp); unset = auto-detect
export OLLAMA_EMBED_MODEL="qwen3-embedding:4b"   # embedding model per provider
export GEMINI_EMBED_MODEL="gemini-embedding-001"
export GENIUS_API_KEY="..."                      # download-lyrics (otherwise AZLyrics scraping)
export SUNO_COOKIE="..."                         # generate-music / suno-gateway
export SUNO_API_URL="http://localhost:3000"      # Suno gateway URL used by generate-music and pipeline
export SUNO_DOCKER_IMAGE="gcui/suno-api:latest"  # image started by suno-gateway
export YOUTUBE_CLIENT_SECRET="client_secret.json"   # upload-youtube, pipeline (OAuth client secret)
```

[`apexmusic.example.toml`](apexmusic.example.toml) names the variable of every other setting. The complete LLM variable list (`AGY_CLI_*`, `CODEX_*`, llama.cpp key, ...) is in the
[pyllmrouter README](https://github.com/fortalbrz/pyllmrouter#environment-variables).

### Default Settings

See [apexmusic.constants](src/apexmusic/constants.py) for default configuration values.

## Testing

```bash
uv run pytest                                  # all offline tests (coverage gate: 90 % on src/apexmusic/llm)
uv run pytest tests/test_llm.py --no-cov       # one file (the gate would fail it)
uv run pytest -x                               # stop at the first failure
uv run pytest -m live --no-cov -s              # live tests: real models on this machine
```

The **offline tests** use fakes, tiny random models on the CPU and real FFmpeg on tiny clips. They never touch the network, the
GPU or your credentials; the provider backends themselves are tested in the
[pyllmrouter](https://github.com/fortalbrz/pyllmrouter) project.

The **live tests** make pictures, clips, a short music video and a cartoon with real models, and check the finished
files. They need an NVIDIA GPU and FFmpeg, and download several GB on the first run (AnimeGAN and RAFT, SDXL Turbo, Stable
Diffusion 1.5, and two small video models). A test is skipped, with the reason, when the GPU, enough free GPU memory, FFmpeg or
the weights are missing.

| Variable | Effect |
|---|---|
| `APEXMUSIC_LIVE_OUTPUT` | Folder that keeps the results (default: a temporary one) |
| `APEXMUSIC_LIVE_VIDEO_MODEL`, `APEXMUSIC_LIVE_IMAGE_TO_VIDEO_MODEL` | Other video models |
| `DIFFUSERS_IMAGE_MODEL` | Another text-to-image model. The default, SDXL Turbo, needs about 9 GiB (6.5 GiB on Windows, which swaps the rest); a smaller one is `stable-diffusion-v1-5/stable-diffusion-v1-5` |

## Usage Examples

### Generate Music Video Concept

```python
from apexmusic.processing.video import MusicVideoGenerator
from datetime import timedelta

generator = MusicVideoGenerator(llm_service=None)
plan = generator.run(
    clip_description="Dark synthwave journey through abandoned city",
    song_title="Neon Nights",
    lyrics="Your song lyrics...",
    duration=timedelta(minutes=3, seconds=30),
    language="english"
)
print(plan)                          # render it with: apexmusic render <this file> --audio song.mp3
```

### Chat with any LLM provider

```python
from apexmusic.llm.chat import create_llm

chat = create_llm()                  # nothing set -> the first available provider (see `apexmusic providers`)
# chat = create_llm("gemini")        # or choose one; create_llm("ollama", "qwen3:8b") also picks the model
chat.set_system_message("You are a music production expert")

while (user_input := input("You: ")).lower() != "exit":
    print(f"Assistant: {chat.chat(user_input)}\n")

# streaming and async are built in:
#   for token in chat.chat_stream("..."): ...        reply = await chat.achat("...")
```

### Generate Images from Text

```python
from apexmusic.llm.image import ImageGenerator

generator = ImageGenerator()

images = generator.generate_from_prompt(
    prompt="Dark cyberpunk music venue with holographic stage",
    negative_prompt="bright, colorful, daytime",
    num_inference_steps=50,
    guidance_scale=7.5
)

images[0].save("music_venue.png")
```

To use any other backend, call `generate_image` instead (see `apexmusic.llm.image` above).

### Browser Automation for YouTube

```python
from apexmusic.processing.bots import BrowserBot

bot = BrowserBot(use_selenium=True)

# Open 10 instances of a YouTube video for 2 minutes
bot.open_browsers(
    urls="https://www.youtube.com/watch?v=YOUR_VIDEO_ID",
    num_instances=10,
    duration_seconds=120
)
```

## Development

Quality tooling is configured in [`ruff.toml`](ruff.toml) and [`pyproject.toml`](pyproject.toml); the contributor rules are
in [AGENTS.md](AGENTS.md). When CI fails, fix in this order:

```bash
uv run ruff format .
uv run ruff check . --fix
uv run pyrefly check
uv run pytest -x
```

### Building

```bash
uv build                        # sdist + wheel in dist/
batches\build.bat               # Windows: builds, regenerates docs/index.html with Pandoc and updates .venv
```

`docs/index.html` is generated from this README by `batches\build.bat` (`pandoc README.md … -o docs/index.html`).

`run.bat COMMAND …` runs `apexmusic --verbose COMMAND …` from this checkout, in the folder you call it from.

## Author

- **[Jorge Albuquerque](mailto:quantamentalguy@gmail.com)**, Ph.D. [[LinkedIn](https://www.linkedin.com/in/jorgealbuquerque)] [[X](https://x.com/quantamentalguy)]
- GitHub: [fortalbrz/apexmusicmachine](https://github.com/fortalbrz/apexmusicmachine)
- Companion project: [fortalbrz/pyllmrouter](https://github.com/fortalbrz/pyllmrouter) (the LLM layer, reusable in other projects)
- Also, check out the [ollama2cpp](https://github.com/fortalbrz/ollama2cpp) project for a simple and optimized migration from the local LLM server [ollama](https://ollama.com/) to [llama-cpp](https://llama-cpp.com/) (increase your local token generation rate by tunning algorithm).

## License

 [`MIT`](LICENSE) 
 
 The companion project [pyllmrouter](https://github.com/fortalbrz/pyllmrouter) is MIT-licensed too.

## Support

For issues, questions, or feature requests:
1. Check existing [issues](https://github.com/fortalbrz/apexmusicmachine/issues) 
2. Create a new issue with detailed information
3. Include error messages, Python version, and OS information (and the output of `apexmusic providers` for LLM problems)

## Changelog

### Unreleased
- **New configuration file `apexmusic.toml`** and `config` command; environment variables and `.env` win over it. New variables for
  settings that only had an option, and `--no-keep-clips` / `--no-optical-flow` to override them
- **New `image` command**: pictures through pyllmrouter (local `diffusers` by default, or Gemini, OpenAI, Antigravity, Claude,
  Codex) and variations of reference pictures with Stable Diffusion
- **New `generate-video` command**: text-to-video and picture-to-video with local models (SANA-Video 2B by default)
- **New `render` command**: turns a video plan into an MP4 with the song, as moving clips or animated stills; resumes after an
  interruption
- `pipeline` now renders the video and uploads exactly that file (before, it uploaded the newest `.mp4` it found); new
  `--language`, `--render-mode` and `--skip-render`; the video has the length of the song; videos with failed scenes are not uploaded
- `video`: `-f` takes a music file, new `-o` and `--language`, the plan path is printed, `language` is honoured and scenes
  cover the whole song
- `cartoon`: new `--batch-size` and `--codec`, `.mov` and `.mkv` output, automatic smaller batches when GPU memory runs out,
  correct rotation, colours and aspect ratio, and no more hangs when FFmpeg fails
- `infer-lyrics` prints the lyrics when there is no `-o`; `lyrics` never overwrites an earlier package
- Lyric index: edited songs are updated and `--reindex` removes deleted ones. **The first run after the upgrade embeds every
  song once more**; llama.cpp indexes are now named after the loaded model and have to be built again
- `upload-youtube` reads `YOUTUBE_CLIENT_SECRET`; `suno-gateway --port` works; new `SUNO_DOCKER_IMAGE`
- New `APEXMUSIC_HOME` for the default folders and `APEXMUSIC_VIDEO_MODEL`; `.env` is also read from the current folder
- Expected failures are one error message with exit code 1 (traceback with `--verbose`); `test` checks PyTorch and FFmpeg
- Requires pyllmrouter 0.4.7. Web search is off except in `chat`; `--model` needs `--provider` when router failover is on
- `uv sync` installs the CUDA build of PyTorch on Windows and Linux, and the development tools (a dependency group instead of
  the `dev` extra)
- `ImageGenerator` and `VideoGenerator` load on first use and have `close()`; their default models changed to
  `stable-diffusion-v1-5/stable-diffusion-v1-5` and SANA-Video 2B
- Live tests with real models (`pytest -m live --no-cov`)
- All LLM access now goes through [pyllmrouter](https://github.com/fortalbrz/pyllmrouter): 8 providers (Claude Agent SDK token/login,
  Claude API, Gemini API, Antigravity CLI, OpenAI Codex, Ollama, llama.cpp) with auto-detection when no provider is set
- `--provider` and `lyrics --backend` no longer default to `ollama` / `claude`; global `--provider` / `--model` also apply to
  `lyrics` and `infer-lyrics`
- Lyric embeddings now go through pyllmrouter as well (`gemini`, `ollama` or `llamacpp`, auto-detected when not set): new
  `--embedding-provider` / `--embedding-model` options, one ChromaDB collection per embedding space (that of Ollama
  `qwen3-embedding:4b` keeps its name), and a test that forbids direct model-SDK imports anywhere in `src/`
- The `pipeline` lyric step now honours the global `--provider` / `--model`
- New `apexmusic providers` command (`--embeddings` for the embedding providers); `apexmusic test` reports provider availability
- Removed the direct `ollama` dependency (it is only used through pyllmrouter)
- Fixed a stray space in the default Ollama model name

### Version 0.1.0 (Alpha)
- Initial release
- Chat interface with Ollama support
- Image generation with Stable Diffusion
- Music video concept and scene generation
- Browser automation utilities
- Command-line interface

# Apex Music Machine

A dark music brand leveraging AI to generate creative music videos with LLM-powered concepts and image generation.

## Overview

Apex Music Machine is a Python package that orchestrates the creation of music videos by combining:
- **LLM services** (any of 8 providers via [`llmrouter`](https://github.com/fortalbrz/llmrouter): Claude Agent SDK / API, Gemini API, Antigravity CLI, OpenAI Codex, Ollama, llama.cpp) for creative analysis and concept generation
- **Image generation** (Stable Diffusion via Hugging Face) for visual asset creation
- **Video processing** for assembling music video concepts and sequences

## Installation

### Prerequisites
- Python 3.8+
- At least one LLM provider (see [LLM providers](#llm-providers-llmrouter)): a Claude login/token/API key, a Gemini key or CLI login, a local Ollama or a llama.cpp server
- CUDA-capable GPU (recommended for image generation)

### Setup

1. Install the package:
```bash
pip install -e .
```

2. Install optional development dependencies:
```bash
pip install -e ".[dev]"
```

3. Set up at least one LLM provider. `pip install` already pulls
   [`llmrouter`](https://github.com/fortalbrz/llmrouter) (with all provider SDKs) straight from GitHub; you only
   need credentials or a server. Check what is usable with `apexmusic providers`. Examples:
```bash
# local: Ollama
ollama pull qwen3:8b && ollama serve
# cloud: Claude API key / Gemini API key / Claude subscription token (claude setup-token) ...
export ANTHROPIC_API_KEY=sk-ant-...      # or GEMINI_API_KEY, CLAUDE_CODE_OAUTH_TOKEN
```
   Full guide: [LLM providers](#llm-providers-llmrouter).

## Quick Start

### Command Line Interface

```bash
# Interactive chat with AI assistant
apexmusic chat

# Generate music video from a file
apexmusic video -f ./path/to/song.mp3

# Run system tests
apexmusic test

# Show version and help
apexmusic --version
apexmusic --help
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

Commands:
  providers              Show which LLM providers are available
  chat                   Chat with the AI assistant
  video                  Create a music video from a music file
  test                   Run system tests
```

## Module Documentation

### apexmusic Package

Main package initialization and metadata.

**File**: `src/apexmusic/__init__.py`

Version: 0.1.0  
Author: Jorge Albuquerque  
Email: sonoriabr@gmail.com

### apexmusic.__main__

Command-line interface implementation for Apex Music Machine.

**File**: `src/apexmusic/__main__.py`

**Main Functions**:

#### `create_parser() -> argparse.ArgumentParser`
Creates and configures the argument parser for the CLI.

**Features**:
- Handles version information
- Supports verbose output flag
- Configurable LLM provider (8 backends, auto-detected when not set; see `apexmusic providers`)
- Model selection
- Subcommands for different operations (chat, video, test)

#### `main()`
Main entry point for the CLI application. Parses arguments and dispatches to appropriate handlers.

**Example Usage**:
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
- `DEFAULT_OLLAMA_SERVER = 'http://localhost:11434'`: Default Ollama API endpoint
- `DEFAULT_CLAUDE_MODEL = 'claude-sonnet-4-6'`: Default model of the `claude` (Anthropic API) provider

---

## LLM Package (apexmusic.llm)

Handles interaction with language models and document processing.

### apexmusic.llm.chat

Thin integration layer over [`llmrouter`](https://github.com/fortalbrz/llmrouter), the reusable package that
holds every LLM provider implementation.

**File**: `src/apexmusic/llm/chat.py`

| Symbol | Description |
|---|---|
| `create_llm(provider=None, model=None, **kwargs)` | Create the chat backend. **Use this instead of instantiating provider classes.** |
| `AbstractChat` | Alias of `llmrouter.BaseChat`: `chat()`, `chat_stream()`, `achat()`, `set_system_message()`, `get_history()`, `reset_conversation()`, `verify_connection()` |
| `LLMError` | Raised for every LLM failure (alias of `llmrouter.LLMError`) |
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

All history, streaming and error semantics are those of `llmrouter.BaseChat` (a failed or aborted turn is rolled
back; every failure is an `LLMError`). See the [llmrouter README](https://github.com/fortalbrz/llmrouter#readme)
for the complete API.

## LLM providers (llmrouter)

Every LLM-backed command (`chat`, `video`, `infer`, `lyrics`, ...) resolves its provider the same way.

**Provider selection**

1. A provider is set - `--backend NAME` (`infer` / `lyrics` only) or the global `--provider NAME`, else the
   `LLM_BACKEND` environment variable, else `LLMROUTER_PROVIDER` (first one wins) -> that provider is used and
   nothing is probed. `--model` works the same way (`--model` on the command, else the global `--model`).
2. **Nothing is set** -> auto-detection: all providers are checked in the priority order below and the first
   available one is used. If none works, the error lists the reason for each.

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
LLM_BACKEND=ollama apexmusic infer "midnight rain"
```

**Models** - precedence, highest first: `--model` -> the provider's environment variable (`CLAUDE_MODEL`,
`OLLAMA_MODEL`, `GEMINI_MODEL`, `LLAMACPP_MODEL`) -> the application default (`DEFAULT_CLAUDE_MODEL` for
`claude`, `DEFAULT_OLLAMA_MODEL` for `ollama`) -> the provider's own default. Providers 1, 2, 4, 5 and 7 use
their own default unless you pass a model.

> **Behaviour change.** `--provider` used to default to `ollama` and `lyrics --backend` to `claude`. Both are now
> *unset*, so the first available provider is auto-detected. To pin the old behaviour, pass
> `--provider ollama` / `--backend claude` or set `LLM_BACKEND`.

Notes: Google ended "Sign in with Google" in the legacy Gemini CLI for individual accounts on 2026-06-18, so `gemini-cli`
was replaced by `antigravity` (`agy`; the old name still works as a deprecated alias). The Agent SDK tiers, `antigravity` and `codex` do not support `temperature` / `max_tokens` (ignored); the Claude API
tier never sends `temperature` (current Claude models reject it). See the
[llmrouter provider guides](https://github.com/fortalbrz/llmrouter#provider-guides) for details.

### apexmusic.llm.image

Image generation using Hugging Face diffusers models (Stable Diffusion).

**File**: `src/apexmusic/llm/image.py`

#### ImageGenerator

Generate images from text prompts with optional reference image guidance.

**Features**:
- Text-to-image generation using Stable Diffusion
- Reference image guidance for conditional generation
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
    model_id: str = "runwayml/stable-diffusion-v1-5",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32,
    enable_attention_slicing: bool = True,
)
```

**Parameters**:
- `model_id` (str): Hugging Face model identifier. Default: "runwayml/stable-diffusion-v1-5"
- `device` (str): Compute device ("cuda" for GPU or "cpu"). Automatically selects CUDA if available
- `dtype` (torch.dtype): Data type for inference
  - `torch.float16`: Faster, uses less memory (for CUDA)
  - `torch.float32`: Higher precision, slower (recommended for CPU)
- `enable_attention_slicing` (bool): Enable for memory-efficient inference. Default: True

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
- `strength` (float): How much the output resembles the reference (0.0 to 1.0). Default: 0.75
  - Lower values: Preserve more of reference image structure
  - Higher values: More creative deviation from reference
- `num_inference_steps` (int): Number of denoising steps. Default: 50
- `guidance_scale` (float): Strength of prompt guidance. Default: 7.5
- `num_images_per_prompt` (int): Number of images to generate. Default: 1
- `seed` (int, optional): Random seed for reproducibility

**Returns**: List of PIL Image objects

**Example**:
```python
# Use reference image to guide generation
images = generator.generate_from_reference(
    prompt="Transform to dark cyberpunk style",
    reference_image="original_photo.jpg",
    strength=0.75,
    guidance_scale=7.5
)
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
- `duration` (timedelta): Scene duration
- `section_type` (str): Type of music section (from MusicSection)
- `description` (str): Detailed scene description
- `visual_elements` (List[str]): Visual components in the scene
- `mood` (str): Emotional mood of the scene
- `camera_movement` (str): Camera movement description
- `kling_prompt` (str, optional): Prompt for Kling video generation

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
- `duration` (float): Total song duration in seconds
- `clip_description` (str): General description or creative direction
- `chat_service` (AbstractChat): LLM service instance for analysis
- `artist_name` (str): Artist name for context (default: "Apex Music Machine")

**Constructor**:
```python
def __init__(self, llm_service: AbstractChat, artist_name: str = "Apex Music Machine") -> None
```

**Parameters**:
- `llm_service` (AbstractChat): Initialized chat service (OllamaChat, etc.)
- `artist_name` (str): Artist name for video context

**Example**:
```python
from apexmusic.llm.chat import OllamaChat
from apexmusic.llm.musicvideo import MusicVideoDirector

llm = OllamaChat()
director = MusicVideoDirector(llm, artist_name="Your Band Name")

# Analyze song and create concepts
director.run(
    clip_description="A dark, atmospheric journey through midnight",
    song_title="Midnight Dreams",
    lyrics="Your song lyrics here...",
    duration=timedelta(minutes=4),
    language="english"
)

# Get results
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

Responsible for creating music videos based on music files and optional lyrics.

**Features**:
- Analyzes music using LLM services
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
- `llm_service` (AbstractChat, optional): Initialized chat service. Auto-creates OllamaChat if None
- **Keyword Arguments**:
  - `model` (str): Model name if creating OllamaChat
  - `base_url` (str): Ollama server URL if creating OllamaChat
  - `artist_name` (str): Artist name for context (default: "Apex Music Machine")

##### `run(clip_description: str, **kwargs) -> None`

Run the music video generation process.

**Parameters**:
- `clip_description` (str): General description or creative direction for the video

**Keyword Arguments**:
- `song_title` (str): Title of the song (default: "unknown")
- `lyrics` (str): Full lyrics of the song (default: "")
- `duration` (timedelta): Total song duration (default: 4 minutes)
- `prompt` (str): Additional creative prompt (default: "")
- `language` (str): Language for analysis (default: "portuguese")

**Example**:
```python
from apexmusic.processing.video import MusicVideoGenerator
from apexmusic.llm.chat import OllamaChat
from datetime import timedelta

# With existing LLM service
llm = OllamaChat()
generator = MusicVideoGenerator(llm, artist_name="Apex Band")

# Run video generation
generator.run(
    clip_description="Dark atmospheric visuals with neon accents",
    song_title="Midnight Echo",
    lyrics="Your full song lyrics...",
    duration=timedelta(minutes=3, seconds=45),
    language="english"
)

# Or with auto-creation of LLM service
generator = MusicVideoGenerator(
    llm_service=None,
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

**Output**:
- Generates comprehensive music video plan
- Saves plan to `c:\temp\{song_title}_music_video_plan.json`
- Prints full plan with scenes, concepts, and generation prompts

---

## Project Structure

```
apexmusicmachine/
├── src/
│   └── apexmusic/
│       ├── __init__.py                 # Package metadata
│       ├── __main__.py                 # CLI entry point
│       ├── constants.py                # Configuration constants
│       ├── llm/
│       │   ├── chat.py                 # Chat interfaces (OllamaChat, AbstractChat)
│       │   ├── image.py                # Image generation (ImageGenerator)
│       │   └── musicvideo.py           # Video director (MusicVideoDirector)
│       └── processing/
│           ├── bots.py                 # Browser automation (BrowserBot)
│           └── video.py                # Video generator (MusicVideoGenerator)
├── tests/
│   ├── test_image.py                   # Image generation tests
│   ├── test_llm.py                     # LLM tests
│   └── test_musicvideo.py              # Music video tests
├── build/                              # Build artifacts
├── docs/                               # Documentation and samples
├── pyproject.toml                      # Project configuration
├── Makefile                            # Build automation
└── README.md                           # This file
```

## Dependencies

### Core Dependencies
- **requests** (>=2.32.0): HTTP library for API calls
- **ollama** (>=0.6.0): Ollama Python client (also used for embeddings)
- **llmrouter[all]** (from GitHub): provider-agnostic LLM chat - Claude Agent SDK / API, Gemini API / CLI, Ollama, llama.cpp ([repo](https://github.com/fortalbrz/llmrouter))
- **diffusers** (>=0.36.0): Hugging Face diffusion models
- **transformers** (>=5.2.0): Hugging Face transformers library
- **accelerate** (>=1.12.0): PyTorch training optimization
- **torch** (>=2.10.0): PyTorch deep learning framework

### Optional Development Dependencies
- **pytest** (>=7.0): Testing framework
- **pytest-cov** (>=4.0): Code coverage measurement
- **black** (>=23.0): Code formatter
- **flake8** (>=6.0): Linter
- **mypy** (>=1.0): Static type checker

### Optional Runtime Dependencies
- **selenium**: Browser automation (recommended for BrowserBot)

## Configuration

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
```

The complete variable list (`AGY_CLI_*`, `CODEX_*`, llama.cpp key, ...) is in the
[llmrouter README](https://github.com/fortalbrz/llmrouter#environment-variables).

### Default Settings

See [apexmusic.constants](src/apexmusic/constants.py) for default configuration values.

## Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=apexmusic

# Run specific test file
pytest tests/test_llm.py

# Run with verbose output
pytest -v
```

## Usage Examples

### Generate Music Video Concept

```python
from apexmusic.processing.video import MusicVideoGenerator
from datetime import timedelta

generator = MusicVideoGenerator(llm_service=None)
generator.run(
    clip_description="Dark synthwave journey through abandoned city",
    song_title="Neon Nights",
    lyrics="Your song lyrics...",
    duration=timedelta(minutes=3, seconds=30),
    language="english"
)
```

### Interactive Chat Session

```python
from apexmusic.llm.chat import OllamaChat

chat = OllamaChat()
chat.set_system_message("You are a music production expert")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    
    response = chat.chat(user_input)
    print(f"Assistant: {response}\n")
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

### Code Quality

Format code with Black:
```bash
black src/ tests/
```

Lint with Flake8:
```bash
flake8 src/ tests/
```

Type check with mypy:
```bash
mypy src/
```

### Building

```bash
# Build distribution packages
python -m build

# Or using Makefile
make build
```

## Author

- **Jorge Albuquerque**
- Email: sonoriabr@gmail.com
- GitHub: [apexmusicmachine](https://github.com/yourusername/apexmusicmachine)

## License

[Add your license here]

## Support

For issues, questions, or feature requests:
1. Check existing [issues](https://github.com/yourusername/apexmusicmachine/issues)
2. Create a new issue with detailed information
3. Include error messages, Python version, and OS information

## Changelog

### Version 0.1.0 (Alpha)
- Initial release
- Chat interface with Ollama support
- Image generation with Stable Diffusion
- Music video concept and scene generation
- Browser automation utilities
- Command-line interface






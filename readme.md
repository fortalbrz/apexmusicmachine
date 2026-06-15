# Apex Music Machine

A dark music brand leveraging AI to generate creative music videos with LLM-powered concepts and image generation.

## Overview

Apex Music Machine is a Python package that orchestrates the creation of music videos by combining:
- **LLM services** (Ollama or Claude) for creative analysis and concept generation
- **Image generation** (Stable Diffusion via Hugging Face) for visual asset creation
- **Video processing** for assembling music video concepts and sequences

## Installation

### Prerequisites
- Python 3.8+
- Ollama (for local LLM support) or Claude API key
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

3. Install Ollama (if using local model):
```bash
# Visit https://ollama.ai for installation instructions
# Then pull a model:
ollama pull qwen3:8b
```

4. Start Ollama server:
```bash
ollama serve
```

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
  --provider {ollama,claude}
                         AI provider to use (default: ollama)
  --model MODEL          AI model to use (default: qwen3:8b)

Commands:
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
- Configurable AI provider (Ollama or Claude)
- Model selection
- Subcommands for different operations (chat, video, test)

#### `main()`
Main entry point for the CLI application. Parses arguments and dispatches to appropriate handlers.

**Example Usage**:
```bash
apexmusic --verbose chat
apexmusic --provider ollama --model qwen3:8b video -f song.mp3
```

### apexmusic.constants

Configuration constants and defaults.

**File**: `src/apexmusic/constants.py`

**Constants**:
- `DEFAULT_OLLAMA_MODEL = 'qwen3:8b'`: Default Ollama model name
- `DEFAULT_OLLAMA_SERVER = 'http://localhost:11434'`: Default Ollama API endpoint

---

## LLM Package (apexmusic.llm)

Handles interaction with language models and document processing.

### apexmusic.llm.chat

Interactive chat interface for language models via Ollama or Claude API.

**File**: `src/apexmusic/llm/chat.py`

#### AbstractChat (Abstract Base Class)

Base class defining the interface for different chat implementations.

**Abstract Methods**:

##### `_verify_connection() -> bool`
Verify connection to the chat service.

**Returns**: `bool` - True if connection successful, False otherwise.

##### `chat_stream(user_message: str, temperature: float = 0.7, max_tokens: Optional[int] = None) -> Generator[str, None, None]`
Send message and stream response tokens.

**Parameters**:
- `user_message` (str): User's input message
- `temperature` (float, optional): Sampling temperature (0.0 to 2.0). Default: 0.7
  - Lower values (0.0): More deterministic/focused
  - Higher values (1.5+): More creative/random
- `max_tokens` (int, optional): Maximum tokens in response. None for no limit

**Yields**: Individual response tokens as they arrive

**Example**:
```python
for token in chat.chat_stream("What is music?", temperature=0.8):
    print(token, end="")
```

##### `chat(user_message: str, temperature: float = 0.7, max_tokens: Optional[int] = None) -> str`
Send message and get complete response (non-streaming).

**Parameters**:
- `user_message` (str): User's input message
- `temperature` (float, optional): Sampling temperature. Default: 0.7
- `max_tokens` (int, optional): Maximum tokens in response

**Returns**: Complete response from the model

**Example**:
```python
response = chat.chat("Tell me about music generation")
print(response)
```

#### Instance Methods (Available in all implementations)

##### `reset_conversation() -> None`
Clear conversation history.

**Example**:
```python
chat.reset_conversation()  # Start fresh conversation
```

##### `get_history() -> List[Dict[str, str]]`
Get conversation history.

**Returns**: List of message dictionaries with "role" and "content" keys

**Example**:
```python
history = chat.get_history()
for message in history:
    print(f"{message['role']}: {message['content']}")
```

##### `set_system_message(system_message: str) -> None`
Set or update system message to guide model behavior.

**Parameters**:
- `system_message` (str): System prompt to guide model behavior

**Example**:
```python
chat.set_system_message("You are a music theory expert. Be concise and educational.")
```

#### OllamaChat (Concrete Implementation)

Chat interface for Ollama-hosted language models running locally.

**Attributes**:
- `model` (str): Name of the model to use (default: "qwen3:8b")
- `base_url` (str): Base URL for Ollama API (default: "http://localhost:11434")
- `client` (ollama.Client): Ollama client with 20-minute timeout
- `conversation_history` (List[Dict[str, str]]): Chat history with role and content

**Constructor**:
```python
def __init__(
    self, 
    model: str = DEFAULT_OLLAMA_MODEL, 
    base_url: str = DEFAULT_OLLAMA_SERVER
) -> None
```

**Parameters**:
- `model` (str): Name of the Ollama model to use
  - Can be set via environment variable `OLLAMA_MODEL`
- `base_url` (str): Base URL for the Ollama API endpoint
  - Can be set via environment variable `OLLAMA_SERVER`

**Example**:
```python
from apexmusic.llm.chat import OllamaChat

# Using defaults
chat = OllamaChat()

# Custom configuration
chat = OllamaChat(
    model="mistral:latest",
    base_url="http://192.168.1.100:11434"
)

# Single message
response = chat.chat("Write a song chorus about midnight")

# Streaming response
for token in chat.chat_stream("What is the future of AI in music?"):
    print(token, end="", flush=True)

# Maintain conversation context
chat.set_system_message("You are a music producer")
chat.chat("What makes a good beat?")
chat.chat("How do I layer vocals?")  # Context maintained from previous message
```

---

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
- **ollama** (>=0.6.0): Ollama Python client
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
# Ollama settings
export OLLAMA_MODEL="qwen3:8b"
export OLLAMA_SERVER="http://localhost:11434"
```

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






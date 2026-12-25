"""Settings of the project: the ``apexmusic.toml`` file and the environment variables behind it.

Every setting has an environment variable. Loading the file copies its values into the variables that are not set, so
the order is: command option, environment variable (``.env`` files included), ``apexmusic.toml``, built-in default.

Environment:
    APEXMUSIC_CONFIG: The file to use instead of searching for ``apexmusic.toml``; ``off`` uses none.
"""

import difflib
import os
import re
import sys
import textwrap
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from apexmusic.common import parse_size

if sys.version_info >= (3, 11):  # noqa: UP036 - the package supports 3.10, the linter is set to a later version
    import tomllib
else:
    import tomli as tomllib

FILE_NAME = "apexmusic.toml"
CONFIG_ENV = "APEXMUSIC_CONFIG"

#: Variables that hold secrets. They belong in ``.env``, never in the TOML file.
SECRETS = (
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "LLAMACPP_API_KEY",
    "GENIUS_API_KEY",
    "SUNO_COOKIE",
)

_OFF = frozenset({"0", "off", "false", "no"})
_TRUE = frozenset({"1", "true", "yes", "on"})
_SECRET_KEY = re.compile(r"(^|[._])(key|token|secret|cookie|password)$")

Kind = Literal["text", "path", "size", "integer", "number", "boolean"]


class ConfigError(ValueError):
    """The configuration file or a setting in the environment is invalid."""


@dataclass(frozen=True)
class Setting:
    """One setting.

    Attributes:
        key: Name in the TOML file, ``section.name``.
        env: Environment variable with the same meaning.
        help: Description.
        kind: Type of the value. Relative paths in the file start at the folder of the file.
        default: Built-in default as text; blank when there is no fixed one.
        unset: What happens without a value, when there is no fixed default.
        example: Value shown in the example file when there is no fixed default.
        choices: Allowed values.
        minimum: Smallest allowed number.
        also: Other environment variables that select the same thing; the file does not override them either.
    """

    key: str
    env: str
    help: str
    kind: Kind = "text"
    default: str = ""
    unset: str = ""
    example: str = ""
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    also: tuple[str, ...] = ()


SECTIONS = {
    "paths": "Folders. A relative path starts at the folder of this file; ~ is your home folder.",
    "llm": "Text generation: lyrics, chat, translation and the video plan. API keys go in .env.",
    "embeddings": "Text embeddings: the index of the lyrics.",
    "image": "Pictures: 'image' and 'render --mode stills'.",
    "video": "Clips: 'generate-video', 'render' and 'pipeline'.",
    "render": "The finished music video: 'render'.",
    "cartoon": "Video to cartoon: 'cartoon' (always on the local GPU).",
    "lyrics": "Lyrics download: 'download-lyrics'.",
    "suno": "Music generation: 'suno-gateway' and 'generate-music'. SUNO_COOKIE goes in .env.",
    "youtube": "Upload: 'upload-youtube' and 'pipeline'.",
    "pipeline": "Defaults of 'pipeline'.",
    "bots": "Browser bots: 'bots'.",
}

SETTINGS = (
    Setting(
        "paths.home",
        "APEXMUSIC_HOME",
        "Folder that holds the default lyrics, index and output folders.",
        "path",
        unset="d:/dev/bots/apex if it exists, else the current folder",
        example="~/apexmusic",
    ),
    Setting(
        "paths.lyrics",
        "APEXMUSIC_LYRICS_DIR",
        "Lyrics used as the source of style (.md files).",
        "path",
        unset="<home>/lyrics",
        example="~/apexmusic/lyrics",
    ),
    Setting(
        "paths.index",
        "APEXMUSIC_INDEX_DIR",
        "ChromaDB index of the lyrics.",
        "path",
        unset="<home>/.chromadb",
        example="~/apexmusic/.chromadb",
    ),
    Setting(
        "paths.output",
        "APEXMUSIC_OUTPUT_DIR",
        "Generated lyrics, plans, pictures and clips.",
        "path",
        unset="<home>/output",
        example="~/apexmusic/output",
    ),
    Setting(
        "llm.provider",
        "LLM_BACKEND",
        "claude-agent-token | claude-agent-login | claude | gemini | antigravity | codex | ollama | llamacpp.",
        unset="the first one available, in that order",
        example="ollama",
        also=("LLMROUTER_PROVIDER",),
    ),
    Setting(
        "llm.claude_model",
        "CLAUDE_MODEL",
        "Model of the Anthropic API and, unless claude_agent_model is set, of the Claude agent.",
        unset="claude-sonnet-4-6",
        example="claude-sonnet-4-6",
        also=("ANTHROPIC_MODEL",),
    ),
    Setting(
        "llm.claude_agent_model",
        "CLAUDE_AGENT_MODEL",
        "Model of claude-agent-token and claude-agent-login.",
        unset="claude_model",
        example="claude-sonnet-4-6",
        also=("CLAUDE_MODEL",),
    ),
    Setting(
        "llm.gemini_model",
        "GEMINI_MODEL",
        "Model of the Gemini API.",
        unset="that of pyllmrouter",
        example="gemini-3.5-flash",
    ),
    Setting(
        "llm.antigravity_model",
        "AGY_CLI_MODEL",
        "Model of the Antigravity CLI.",
        unset="that of the CLI",
        example="gemini-3.5-flash",
    ),
    Setting(
        "llm.codex_model",
        "CODEX_MODEL",
        "Model of Codex.",
        unset="that of pyllmrouter",
        example="gpt-5.5",
    ),
    Setting(
        "llm.ollama_model",
        "OLLAMA_MODEL",
        "Model of Ollama; it must be installed.",
        unset="qwen3.5:9b-q4_K_M",
        example="qwen3.5:9b-q4_K_M",
    ),
    Setting(
        "llm.llamacpp_model",
        "LLAMACPP_MODEL",
        "Model of the llama.cpp server.",
        unset="the one it has loaded",
        example="my-model",
    ),
    Setting(
        "llm.ollama_server",
        "OLLAMA_SERVER",
        "Address of Ollama.",
        unset="that of pyllmrouter, on this computer",
        example="http://my-server:1234",
        also=("OLLAMA_HOST",),
    ),
    Setting(
        "llm.llamacpp_server",
        "LLAMACPP_SERVER",
        "Address of the llama.cpp server.",
        unset="that of pyllmrouter, on this computer",
        example="http://my-server:1234",
    ),
    Setting(
        "embeddings.provider",
        "EMBEDDING_BACKEND",
        "gemini | ollama | llamacpp.",
        unset="the first one available, in that order",
        example="ollama",
        also=("LLMROUTER_EMBEDDING_PROVIDER",),
    ),
    Setting(
        "embeddings.gemini_model",
        "GEMINI_EMBED_MODEL",
        "Embedding model of the Gemini API.",
        unset="gemini-embedding-001",
        example="gemini-embedding-001",
    ),
    Setting(
        "embeddings.ollama_model",
        "OLLAMA_EMBED_MODEL",
        "Embedding model of Ollama.",
        unset="qwen3-embedding:4b",
        example="qwen3-embedding:4b",
    ),
    Setting(
        "embeddings.llamacpp_model",
        "LLAMACPP_EMBED_MODEL",
        "Embedding model of the llama.cpp server.",
        unset="the one it has loaded",
        example="my-embedding-model",
    ),
    Setting(
        "image.provider",
        "LLMROUTER_IMAGE_PROVIDER",
        "diffusers (own GPU) | gemini | openai | antigravity | claude | codex | auto.",
        unset="diffusers",
        example="diffusers",
    ),
    Setting(
        "image.diffusers_model",
        "DIFFUSERS_IMAGE_MODEL",
        "Hugging Face model. The default is for non-commercial use only.",
        unset="stabilityai/sdxl-turbo",
        example="stable-diffusion-v1-5/stable-diffusion-v1-5",
    ),
    Setting(
        "image.gemini_model",
        "GEMINI_IMAGE_MODEL",
        "Image model of the Gemini API.",
        unset="that of pyllmrouter",
        example="gemini-2.5-flash-image",
    ),
    Setting(
        "image.openai_model",
        "OPENAI_IMAGE_MODEL",
        "Image model of OpenAI.",
        unset="that of pyllmrouter",
        example="gpt-image-2.5",
    ),
    Setting(
        "image.size",
        "APEXMUSIC_IMAGE_SIZE",
        "WIDTHxHEIGHT of 'image' (multiples of 8 for diffusers).",
        "size",
        unset="that of the model",
        example="768x512",
    ),
    Setting(
        "video.model",
        "APEXMUSIC_VIDEO_MODEL",
        "Hugging Face video model.",
        unset="Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
        example="Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
    ),
    Setting(
        "video.variant",
        "APEXMUSIC_VIDEO_VARIANT",
        "Weight files of the model, for models that offer several.",
        unset="the main ones",
        example="fp16",
    ),
    Setting(
        "video.size",
        "APEXMUSIC_VIDEO_SIZE",
        "WIDTHxHEIGHT of 'generate-video'.",
        "size",
        unset="that of the model",
        example="832x480",
    ),
    Setting(
        "video.frames",
        "APEXMUSIC_VIDEO_FRAMES",
        "Frames generated per clip: fewer is faster.",
        "integer",
        unset="that of the model",
        example="81",
        minimum=1,
    ),
    Setting(
        "video.steps",
        "APEXMUSIC_VIDEO_STEPS",
        "Denoising steps: fewer is faster, more is cleaner.",
        "integer",
        unset="that of the model",
        example="25",
        minimum=1,
    ),
    Setting(
        "video.guidance",
        "APEXMUSIC_VIDEO_GUIDANCE",
        "How closely to follow the prompt.",
        "number",
        unset="that of the model",
        example="6.0",
        minimum=0,
    ),
    Setting(
        "video.fps",
        "APEXMUSIC_VIDEO_FPS",
        "Frame rate of the file written by 'generate-video'.",
        "number",
        unset="that of the model",
        example="16",
        minimum=1,
    ),
    Setting(
        "video.offload",
        "APEXMUSIC_VIDEO_OFFLOAD",
        "GPU memory: none keeps the whole model there, model only the part in use, sequential only the layer in use "
        "(slowest); auto chooses from the free memory.",
        default="auto",
        choices=("auto", "none", "model", "sequential"),
    ),
    Setting(
        "render.mode",
        "APEXMUSIC_RENDER_MODE",
        "video = moving clips; stills = slow zoom into one picture per scene (much faster).",
        default="video",
        choices=("video", "stills"),
    ),
    Setting("render.size", "APEXMUSIC_RENDER_SIZE", "WIDTHxHEIGHT, both even.", "size", default="832x480"),
    Setting("render.fps", "APEXMUSIC_RENDER_FPS", "Frame rate.", "integer", default="16", minimum=1),
    Setting(
        "render.keep_clips",
        "APEXMUSIC_RENDER_KEEP_CLIPS",
        "Keep the clip of every scene after a complete render.",
        "boolean",
        default="false",
    ),
    Setting(
        "cartoon.optical_flow",
        "APEXMUSIC_CARTOON_OPTICAL_FLOW",
        "Use optical flow to reduce flicker (slower).",
        "boolean",
        default="false",
    ),
    Setting(
        "cartoon.batch_size",
        "APEXMUSIC_CARTOON_BATCH_SIZE",
        "Frames processed at once; reduced when GPU memory runs out.",
        "integer",
        default="8",
        minimum=1,
    ),
    Setting(
        "cartoon.codec",
        "APEXMUSIC_CARTOON_CODEC",
        "Encoder of FFmpeg.",
        default="h264_nvenc",
        choices=("h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265"),
    ),
    Setting(
        "lyrics.delay",
        "APEXMUSIC_LYRICS_DELAY",
        "Seconds between HTTP requests.",
        "number",
        default="1.5",
        minimum=0,
    ),
    Setting(
        "suno.api_url",
        "SUNO_API_URL",
        "Address of the gateway.",
        unset="http://localhost:<port>",
        example="http://localhost:3000",
    ),
    Setting("suno.port", "APEXMUSIC_SUNO_PORT", "Local port of the gateway.", "integer", default="3000", minimum=1),
    Setting(
        "suno.docker_image",
        "SUNO_DOCKER_IMAGE",
        "Image started by 'suno-gateway'.",
        unset="gcui/suno-api:latest",
        example="gcui/suno-api:latest",
    ),
    Setting(
        "suno.output",
        "APEXMUSIC_MUSIC_DIR",
        "Folder of the MP3 files of 'generate-music'.",
        "path",
        unset="output/music in the current folder",
        example="~/apexmusic/output/music",
    ),
    Setting(
        "youtube.privacy",
        "APEXMUSIC_YOUTUBE_PRIVACY",
        "Who can see an uploaded video.",
        default="public",
        choices=("public", "unlisted", "private"),
    ),
    Setting(
        "youtube.client_secret_file",
        "YOUTUBE_CLIENT_SECRET",
        "Path of the OAuth client file downloaded from Google (never commit that file).",
        "path",
        unset="client_secret.json in the current folder",
        example="~/apexmusic/client_secret.json",
    ),
    Setting("pipeline.topic", "APEXMUSIC_PIPELINE_TOPIC", "Theme of the song.", default="dark metal journey"),
    Setting(
        "pipeline.style",
        "APEXMUSIC_PIPELINE_STYLE",
        "Style tags for Suno.",
        default="dark metal, aggressive, atmospheric",
    ),
    Setting("pipeline.language", "APEXMUSIC_PIPELINE_LANGUAGE", "Language of the song.", default="english"),
    Setting(
        "pipeline.output",
        "APEXMUSIC_PIPELINE_OUTPUT_DIR",
        "Folder of everything a run makes.",
        "path",
        unset="output in the current folder",
        example="~/apexmusic/output",
    ),
    Setting(
        "bots.urls_file",
        "BOTS_FILE",
        "List of addresses, one per line.",
        "path",
        unset="docs/bots.txt of the project",
        example="~/apexmusic/bots.txt",
    ),
)

_BY_KEY = {setting.key: setting for setting in SETTINGS}


@dataclass(frozen=True)
class LoadedConfig:
    """What :func:`load` did.

    Attributes:
        path: The file used, if any.
        applied: Environment variables that got their value from it.
        error: Why the file cannot be used; blank when it is fine. Nothing is applied then.
    """

    path: Path | None = None
    applied: frozenset[str] = frozenset()
    error: str = ""


_loaded = LoadedConfig()


def _checkout() -> list[Path]:
    """Folder of the source checkout this package runs from.

    Returns:
        The folder, or nothing for an installed package.
    """
    root = Path(__file__).resolve().parents[2]
    return [root] if (root / "pyproject.toml").is_file() else []


def find_file(environ: Mapping[str, str], cwd: Path) -> Path | None:
    """Find the configuration file.

    Args:
        environ: Environment variables.
        cwd: Current folder.

    Returns:
        ``APEXMUSIC_CONFIG``, else the first ``apexmusic.toml`` in the current folder and those above it, the source
        checkout and ``~/.apexmusic``; ``None`` when there is none or it is switched off.
    """
    chosen = environ.get(CONFIG_ENV, "").strip()
    if chosen:
        return None if chosen.lower() in _OFF else Path(chosen).expanduser()
    folders = [cwd, *cwd.parents, *_checkout(), Path("~/.apexmusic").expanduser()]
    return next((folder / FILE_NAME for folder in folders if (folder / FILE_NAME).is_file()), None)


def _parse(setting: Setting, text: str) -> str | int | float | bool:
    """Check a value written as text.

    Args:
        setting: The setting.
        text: The value.

    Returns:
        The typed value.

    Raises:
        ValueError: If the value is invalid; the message completes "<name> ...".
    """
    if setting.kind == "boolean":
        if text.lower() not in _TRUE | _OFF:
            raise ValueError(f"must be true or false, not {text!r}")
        return text.lower() in _TRUE
    if setting.kind in {"integer", "number"}:
        try:
            number = int(text) if setting.kind == "integer" else float(text)
        except ValueError:
            wanted = "a whole number" if setting.kind == "integer" else "a number"
            raise ValueError(f"must be {wanted}, not {text!r}") from None
        if not abs(number) < float("inf") or (setting.minimum is not None and number < setting.minimum):
            raise ValueError(f"must be at least {setting.minimum:g}, not {text}")
        return number
    if setting.kind == "size":
        width, height = parse_size(text)
        return f"{width}x{height}"
    if setting.choices:
        if text.lower() not in setting.choices:
            raise ValueError(f"must be one of {', '.join(setting.choices)}, not {text!r}")
        return text.lower()
    return text


def _to_text(setting: Setting, raw: object, folder: Path) -> str:
    """Convert a TOML value into the text of an environment variable.

    Args:
        setting: The setting.
        raw: Parsed TOML value.
        folder: Folder of the file.

    Returns:
        The text; blank means "not set".

    Raises:
        ValueError: If the value is invalid.
    """
    expected: dict[str, tuple[type | tuple[type, ...], str]] = {
        "boolean": (bool, "true or false, without quotes"),
        "integer": (int, "a whole number, without quotes"),
        "number": ((int, float), "a number, without quotes"),
    }
    types, wanted = expected.get(setting.kind, (str, "a text in quotes"))
    if not isinstance(raw, types) or (isinstance(raw, bool) and setting.kind != "boolean"):
        raise ValueError(f"must be {wanted}, not {raw!r}")
    if isinstance(raw, bool):
        return str(raw).lower()
    text = str(raw).strip()
    if not text:
        return ""
    if setting.kind == "path":
        return str(folder / Path(text).expanduser())
    return str(_parse(setting, text))


def _unknown(name: str, known: list[str]) -> str:
    """Explain an unknown name.

    Args:
        name: Name in the file, ``section`` or ``section.key``.
        known: Valid names.

    Returns:
        The message.
    """
    if _SECRET_KEY.search(name.lower()):
        return f"{name}: secrets do not belong in this file, put them in .env"
    close = difflib.get_close_matches(name, known, n=1)
    return f"{name}: unknown setting" + (f", did you mean {close[0]}?" if close else "")


def _entries(data: Mapping[str, Any]) -> Iterator[tuple[str, object]]:
    """List the settings of a parsed file.

    Args:
        data: The file.

    Yields:
        ``section.key`` and its value; a name alone for anything outside the known sections.
    """
    for section, content in data.items():
        if isinstance(content, Mapping) and section in SECTIONS:
            for name, raw in content.items():
                yield f"{section}.{name}", raw
        else:
            yield section, content


def read_file(path: Path) -> dict[str, str]:
    """Read and check a configuration file.

    Args:
        path: The file.

    Returns:
        Text of each setting that has a value, by key.

    Raises:
        ConfigError: If the file cannot be read, or listing everything that is wrong in it.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ConfigError(f"cannot read the configuration file {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:  # TOML syntax or encoding
        hint = " (write Windows paths with / or in 'single quotes')" if "\\" in str(exc) or "escape" in str(exc) else ""
        raise ConfigError(f"{path} is not a valid TOML file: {exc}{hint}") from exc
    values: dict[str, str] = {}
    problems: list[str] = []
    folder = path.absolute().parent
    for key, raw in _entries(data):
        setting = _BY_KEY.get(key)
        if setting is None:
            problems.append(_unknown(key, [*_BY_KEY] if "." in key else [*SECTIONS]))
            continue
        try:
            text = _to_text(setting, raw, folder)
        except ValueError as exc:
            problems.append(f"{key}: {exc}")
        else:
            if text:
                values[key] = text
    if problems:
        raise ConfigError(f"invalid settings in {path}:\n" + "\n".join(f"  {problem}" for problem in problems))
    return values


def load(environ: MutableMapping[str, str] | None = None, cwd: Path | None = None) -> LoadedConfig:
    """Copy the settings of the configuration file into the environment variables that are not set.

    A file with an error changes nothing: the error is stored, and :func:`check` and :func:`value` raise it.

    Args:
        environ: Environment variables (default: those of the process).
        cwd: Current folder.

    Returns:
        What was done; also available from :func:`loaded`.
    """
    global _loaded  # noqa: PLW0603
    environ = os.environ if environ is None else environ
    path = None
    try:
        path = find_file(environ, cwd or Path.cwd())
        values = read_file(path) if path else {}
    except (ConfigError, OSError, RuntimeError) as exc:  # also a deleted current folder or an unknown home folder
        _loaded = LoadedConfig(path, error=str(exc))
        return _loaded
    # Compare with the variables as they were: one setting of the file must not hide another one.
    before = {name for name, text in environ.items() if text.strip()}
    applied = {
        setting.env: values[setting.key]
        for setting in SETTINGS
        if setting.key in values and before.isdisjoint((setting.env, *setting.also))
    }
    environ.update(applied)
    _loaded = LoadedConfig(path, frozenset(applied))
    return _loaded


def loaded() -> LoadedConfig:
    """Tell what the last :func:`load` did.

    Returns:
        Its result.
    """
    return _loaded


def check() -> None:
    """Stop when the configuration file is invalid.

    Raises:
        ConfigError: With everything that is wrong in it.
    """
    if _loaded.error:
        raise ConfigError(_loaded.error)


def value(key: str) -> Any:
    """Look up a setting.

    Args:
        key: ``section.name``.

    Returns:
        The typed value of its environment variable (where the file's values are too), else the built-in default, else
        ``None``.

    Raises:
        ConfigError: If the value or the configuration file is invalid.
    """
    check()
    setting = _BY_KEY[key]
    text = os.environ.get(setting.env, "").strip() or setting.default
    if not text:
        return None
    try:
        return _parse(setting, text)
    except ValueError as exc:
        raise ConfigError(f"{setting.env} {exc}") from exc


def describe() -> list[tuple[str, str, str]]:
    """List every setting with its current value.

    Returns:
        Key, value and origin (``file``, ``environment``, ``default``) of each one.
    """
    rows = []
    for setting in SETTINGS:
        text = os.environ.get(setting.env, "").strip()
        if text:
            origin = "file" if setting.env in _loaded.applied else "environment"
            rows.append((setting.key, text, f"{origin} ({setting.env})" if origin == "environment" else origin))
        else:
            rows.append((setting.key, setting.default or f"({setting.unset})", "default"))
    return rows


def _toml(setting: Setting) -> str:
    """Write the example value of a setting.

    Args:
        setting: The setting.

    Returns:
        TOML text.
    """
    text = setting.default or setting.example
    return text if setting.kind in {"integer", "number", "boolean"} else f'"{text}"'


def example_text() -> str:
    """Write a configuration file with every setting explained and commented out.

    Returns:
        The text of ``apexmusic.example.toml``.
    """
    lines = [
        "# Configuration of Apex Music Machine.",
        "#",
        f"# Copy this file to {FILE_NAME} (or run 'apexmusic config init') and remove the # of the lines you want to",
        "# change. The file is searched in the current folder and those above it, in the source checkout and in",
        f"# ~/.apexmusic; {CONFIG_ENV} names another one.",
        "#",
        "# Order, highest first: command option, environment variable (.env files included), this file, built-in",
        "# default.",
        "# Secrets (API keys, tokens, cookies) are not accepted here: put them in .env.",
        "# 'apexmusic config show' lists the values in use and where each one comes from.",
    ]
    for section, title in SECTIONS.items():
        lines += ["", "", f"# {title}", f"[{section}]"]
        for setting in SETTINGS:
            if setting.key.partition(".")[0] != section:
                continue
            lines.append("")
            lines += textwrap.wrap(setting.help, 117, initial_indent="# ", subsequent_indent="# ")
            if setting.choices:
                lines.append(f"# Values: {', '.join(setting.choices)}")
            lines.append(f"# Default: {setting.default or setting.unset}. Variable: {setting.env}")
            lines.append(f"#{setting.key.partition('.')[2]} = {_toml(setting)}")
    return "\n".join(lines) + "\n"

#!/usr/bin/env python3
"""Apex Music Machine processing package.

_ __ ___   _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine — command line interface.

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

import json
import logging
import os
import shutil
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import typer

from apexmusic import config
from apexmusic.common import parse_duration, parse_size, safe_filename as _safe_filename
from apexmusic.constants import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_LYRICS_DIR,
    DEFAULT_SAMPLE_LYRICS_DIR,
    DEFAULT_VECTORDB_DIR,
)

if TYPE_CHECKING:
    from apexmusic.processing.render import RenderReport

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
__all__ = ["app", "main"]

_ARTIST = "Apex Music Machine"
_DEFAULT_DURATION = 240.0  # seconds, when nothing tells the length of a song
_PICTURE_FORMATS = (".png", ".jpg", ".jpeg", ".webp")


class _Privacy(Enum):
    """Who can see a YouTube video."""

    PUBLIC = "public"
    UNLISTED = "unlisted"
    PRIVATE = "private"


class _RenderMode(Enum):
    """How the scenes of a plan are drawn."""

    VIDEO = "video"
    STILLS = "stills"


class _ConfigAction(Enum):
    """What 'config' does."""

    SHOW = "show"
    INIT = "init"
    PATH = "path"


# ---------------------------------------------------------------------------
# Global state — populated by the @app.callback before each command
# ---------------------------------------------------------------------------


@dataclass
class _State:
    verbose: bool = False
    provider: str = ""  # "" = not set → auto-detect the first available LLM provider
    model: str = ""  # "" = provider default
    embedding_provider: str = ""  # "" = not set → auto-detect the first embedding-capable provider
    embedding_model: str = ""  # "" = embedding provider default


_state = _State()

app = typer.Typer(
    name="apexmusic",
    help="Apex Music Machine - AI Music with Soul",
    no_args_is_help=True,
    invoke_without_command=True,
    add_completion=True,
    rich_markup_mode="rich",
)


@app.callback()
def _configure(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose output")] = False,
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            help=(
                "LLM provider: claude-agent-token | claude-agent-login | claude (Anthropic API) | gemini | "
                "antigravity | codex | ollama | llamacpp. Not set = auto-detect the first available, in that order. "
                "For text only: 'image' and 'generate-video' have their own options after the command name."
            ),
        ),
    ] = "",
    model: Annotated[
        str,
        typer.Option("--model", help="LLM of the provider (default: provider default); not the image or video model"),
    ] = "",
    embedding_provider: Annotated[
        str,
        typer.Option(
            "--embedding-provider",
            help=(
                "Provider for text embeddings (lyric RAG): gemini | ollama | llamacpp. "
                "Not set = auto-detect the first available, in that order."
            ),
        ),
    ] = "",
    embedding_model: Annotated[
        str, typer.Option("--embedding-model", help="Embedding model (default: provider default)")
    ] = "",
    version: Annotated[bool, typer.Option("--version", help="Show version")] = False,
) -> None:
    """Apex Music Machine — AI Music with Soul."""
    if version:
        from apexmusic import __version__

        typer.echo(f"apexmusic {__version__}")
        raise typer.Exit(code=0)

    _state.verbose = verbose
    _state.provider = provider
    _state.model = model
    _state.embedding_provider = embedding_provider
    _state.embedding_model = embedding_model
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def _is_expected(exc: Exception) -> bool:
    """Tell failures of the environment or the input from programming errors.

    Args:
        exc: What a handler raised.

    Returns:
        True for LLM, media, file, network, configuration, missing package and Google errors.
    """
    # LLMError and MediaError are RuntimeErrors, and requests' errors are OSErrors
    if isinstance(exc, (RuntimeError, OSError, ValueError, ImportError)):
        return True
    return type(exc).__module__.partition(".")[0] in {"google", "googleapiclient", "oauthlib"}


def _describe(exc: Exception) -> str:
    """Put an expected failure into words.

    Args:
        exc: The failure.

    Returns:
        Its message, or its type when it has none.
    """
    if type(exc).__module__ == "googleapiclient.errors" and hasattr(exc, "status_code"):
        # an HttpError: its own text contains the private address of an upload session
        return f"Google refused the request (HTTP {getattr(exc, 'status_code', '?')}): {getattr(exc, 'reason', '')}"
    return str(exc) or type(exc).__name__


def _report(exc: Exception) -> None:
    """Log one error line, with the traceback only after ``--verbose``.

    Args:
        exc: The failure.
    """
    logger.error("%s", _describe(exc), exc_info=exc if _state.verbose else None)


def _run(handler: Callable[..., int], **options: Any) -> NoReturn:
    """Run a command and leave the program with its exit code.

    Args:
        handler: Function that does the work and returns the exit code.
        **options: Its arguments.

    Raises:
        Exit: Always; with code 1 after an expected failure. Programming errors keep their traceback.
    """
    try:
        if handler is not _handle_config:  # that one shows a bad file
            config.check()
        code = handler(**options)
    except (typer.Exit, typer.Abort):  # RuntimeErrors too
        raise
    except Exception as exc:
        if not _is_expected(exc):
            raise
        _report(exc)
        code = 1
    raise typer.Exit(code=code)


@contextmanager
def _step(name: str) -> Iterator[None]:
    """Name the pipeline step in the error message.

    Args:
        name: Name of the step.

    Yields:
        Nothing.

    Raises:
        RuntimeError: Instead of an expected failure.
    """
    try:
        yield
    except Exception as exc:
        if not _is_expected(exc):
            raise
        raise RuntimeError(f"pipeline step '{name}' failed: {_describe(exc)}") from exc


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_llm(provider: str = "", model: str = "", **options: Any):
    """Instantiate the configured LLM chat backend (auto-detected when no provider is set)."""
    from apexmusic.llm.chat import create_llm

    return create_llm(provider or _state.provider, model or _state.model, **options)


def _read_text(path: str | Path) -> str:
    """Read a text file.

    Args:
        path: UTF-8 file, with or without a byte order mark.

    Returns:
        Its text.

    Raises:
        ValueError: If it is not UTF-8.
    """
    try:
        return Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not a UTF-8 text file") from exc


def _read_json_object(path: str | Path) -> dict[str, Any]:
    """Read a JSON file that holds one object.

    Args:
        path: The file.

    Returns:
        The object.

    Raises:
        ValueError: If the file holds anything else.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"{path} is not a JSON text file: {exc}") from exc
    if isinstance(data, dict):
        return data
    raise ValueError(f"{path} must contain one JSON object, not a {type(data).__name__}")


def _free_path(path: Path) -> Path:
    """Find a name that is not in use.

    Args:
        path: Wanted file.

    Returns:
        The same path, or one with ``_2``, ``_3``, ... after the name.
    """
    candidate, number = path, 1
    while candidate.exists():
        number += 1
        candidate = path.with_stem(f"{path.stem}_{number}")
    return candidate


def _save_or_print(text: str, target: Path) -> None:
    """Write generated text; when that fails print it, because it was expensive to make.

    Args:
        text: Content.
        target: Output file.
    """
    try:
        target.write_text(text, encoding="utf-8")
    except OSError:
        typer.echo("\n" + text)
        raise


def _require_tools(*names: str) -> None:
    """Check that FFmpeg is installed before spending time or money on something that needs it.

    Args:
        *names: ``ffmpeg`` and/or ``ffprobe``.

    Raises:
        OSError: If one is not on PATH.
    """
    missing = [name for name in names if shutil.which(name) is None]
    if missing:
        raise OSError(f"{' and '.join(missing)} not found on PATH: install FFmpeg (https://ffmpeg.org/download.html)")


def _require_file(path: str, what: str) -> None:
    """Check that an input file exists.

    Args:
        path: The file.
        what: What it is, for the message.

    Raises:
        FileNotFoundError: If it does not exist.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"{what} not found: {path}")


# ---------------------------------------------------------------------------
# Chat helpers — extracted to stay within McCabe complexity limit
# ---------------------------------------------------------------------------


def _process_chat_cmd(user_input: str, chat, system_prompt: str) -> bool | None:
    """Dispatch a special chat command.

    Args:
        user_input: Raw user text (already stripped).
        chat: Active AbstractChat instance.
        system_prompt: Current system prompt (may be empty).

    Returns:
        ``True`` if a command was handled and the loop should continue,
        ``False`` if the user wants to exit, ``None`` if the input
        should be streamed to the LLM.
    """
    match user_input.lower():
        case "quit" | "exit" | "bye" | "q":
            typer.echo("\nGoodbye!")
            return False
        case "reset":
            chat.reset_conversation()
            if system_prompt:
                chat.set_system_message(system_prompt)
            typer.echo("Conversation cleared.")
            return True
        case "history":
            history = chat.get_history()
            if not history:
                typer.echo("(empty)")
            else:
                for i, msg in enumerate(history, 1):
                    snippet = msg["content"][:100]
                    if len(msg["content"]) > 100:
                        snippet += "…"
                    typer.echo(f"\n{i}. [{msg['role'].upper()}]\n{snippet}")
            return True
    return None


def _answer(chat, user_input: str) -> None:
    """Stream one answer; a failed or interrupted one does not end the conversation.

    Args:
        chat: Active AbstractChat instance.
        user_input: What the user typed.
    """
    typer.echo("\nAssistant: ", nl=False)
    try:
        for token in chat.chat_stream(user_input):
            typer.echo(token, nl=False)
    except KeyboardInterrupt:
        logger.warning("Interrupted — type 'quit' to exit.")
    except Exception as exc:
        if _is_expected(exc):
            _report(exc)
        else:
            logger.exception("Chat error")
    typer.echo("\n")


def _chat_loop(chat, system_prompt: str) -> int:
    """Run the interactive chat loop until the user exits or the input ends.

    Args:
        chat: Active AbstractChat instance.
        system_prompt: Current system prompt (may be empty).

    Returns:
        Exit code (always 0 — errors are logged and the loop continues).
    """
    while True:
        try:
            user_input = typer.prompt("\nYou").strip()
        except typer.Abort:  # end of the input, or Ctrl-C at the prompt
            typer.echo("\nGoodbye!")
            return 0
        if not user_input:
            continue
        handled = _process_chat_cmd(user_input, chat, system_prompt)
        if handled is False:
            return 0
        if handled is None:
            _answer(chat, user_input)


# ---------------------------------------------------------------------------
# Handler functions (pure logic, no Typer coupling)
# ---------------------------------------------------------------------------


def _handle_chat(
    provider: str = "",
    model: str = "",
    verbose: bool = False,
) -> int:
    """Run the interactive chat session.

    Args:
        provider: LLM provider name; blank auto-detects the first available one.
        model: Model identifier; blank uses the provider default.
        verbose: Print extra status messages.

    Returns:
        Exit code (0 = success).
    """
    from apexmusic.llm.chat import AbstractChat, LLMError

    try:
        # web_search=None: the user's own setting applies to a conversation (it is off for generated texts)
        chat: AbstractChat = _get_llm(provider, model, web_search=None)
    except LLMError as exc:
        # a plain error line (no traceback) is the right CLI output for a configuration problem
        logger.error("%s - run 'apexmusic providers' to see what is available.", exc)  # noqa: TRY400
        return 1

    name = chat.provider.value
    typer.echo(f"Verifying connection to {name} ({chat.model or f'default model of {name}'})…")
    if not chat.verify_connection():
        logger.error("Cannot connect to %s.", name)
        if name == "ollama":
            typer.echo("Run: ollama serve")
            typer.echo(f"Then: ollama pull {chat.model or '<model>'}")
        return 1
    if verbose:
        typer.echo("Connected.")

    system_prompt = typer.prompt("\nSystem prompt (Enter to skip)", default="").strip()
    if system_prompt:
        chat.set_system_message(system_prompt)
    if verbose:
        typer.echo("\nType 'quit' to exit, 'reset' to clear, 'history' to view.")
        typer.echo("=" * 70)

    return _chat_loop(chat, system_prompt)


def _print_provider_table(title: str, statuses) -> None:
    """Print one availability table.

    Args:
        title: Heading line.
        statuses: ``ProviderStatus`` rows in priority order.
    """
    typer.echo(title)
    for index, status in enumerate(statuses, start=1):
        mark = "OK " if status.available else "-- "
        typer.echo(f"  {index}. [{mark}] {status.provider.value:<20} {status.detail}")


def _handle_providers(as_json: bool = False, embeddings: bool = False) -> int:
    """Show which LLM (and embedding) providers are usable right now, in auto-detection priority order.

    Args:
        as_json: Emit one list as JSON instead of tables: the LLM providers, or with ``embeddings`` those.
        embeddings: Show only the embedding providers (the default table shows chat and embeddings).

    Returns:
        Exit code (0 when at least one provider of the shown kind is available, 1 otherwise).
    """
    from pyllmrouter import probe_embedders, probe_providers

    chat = [] if embeddings else probe_providers()
    embed = probe_embedders() if embeddings or not as_json else []
    if as_json:
        typer.echo(json.dumps([s.to_dict() for s in (embed if embeddings else chat)], indent=2))
    else:
        if not embeddings:
            _print_provider_table("LLM providers (auto-detection picks the first available, top to bottom):", chat)
        _print_provider_table(
            "Embedding providers (lyric RAG; auto-detection picks the first available, top to bottom):", embed
        )
    return 0 if any(s.available for s in (embed if embeddings else chat)) else 1


def _song_lyrics(info: dict[str, Any], lyrics_file: str) -> str:
    """Take the lyrics from a text file or from the song info.

    Args:
        info: Song info.
        lyrics_file: Text file; blank uses the song info.

    Returns:
        The lyrics, possibly empty.

    Raises:
        ValueError: If they are neither text nor a list of lines.
    """
    if lyrics_file:
        return _read_text(lyrics_file)
    lyrics = info.get("lyrics") or ""
    if isinstance(lyrics, list):
        return "\n".join(str(line) for line in lyrics)
    if isinstance(lyrics, str):
        return lyrics
    raise ValueError("'lyrics' in the song info must be text or a list of lines")


def _song_audio(info: dict[str, Any], music_file: str) -> tuple[float, str | None]:
    """Find out how long the song is.

    Args:
        info: Song info.
        music_file: The song itself; blank uses the song info.

    Returns:
        The duration in seconds and the audio file, if there is one.
    """
    from apexmusic.media import probe_duration

    if music_file:
        return probe_duration(music_file), str(Path(music_file).resolve())
    audio = str(info.get("audio_file") or "") or None
    exists = audio is not None and Path(audio).is_file()
    if audio and not exists:
        logger.warning("The audio file of the song info does not exist: %s", audio)
    if audio and exists:
        audio = str(Path(audio).resolve())  # 'render' may run in another folder
    duration = info.get("duration")
    if duration is not None and str(duration).strip():
        return parse_duration(duration), audio
    if audio and exists:
        return probe_duration(audio), audio
    logger.warning("The song info has no duration: planning for %d s", _DEFAULT_DURATION)
    return _DEFAULT_DURATION, audio


def _plan_video(
    info: dict[str, Any],
    *,
    music_file: str = "",
    lyrics_file: str = "",
    output_dir: str = "",
    language: str = "",
    provider: str = "",
    model: str = "",
) -> Path:
    """Plan a music video; everything is checked before the first LLM call.

    Args:
        info: Song info: ``song_title`` (or ``title``), ``lyrics``, ``clip_description``, ``duration``, ``prompt``,
            ``language`` and ``audio_file``, all optional.
        music_file: The song; its length wins over the one in ``info``.
        lyrics_file: Text file that replaces the lyrics of ``info``.
        output_dir: Folder of the plan; blank uses the default output folder.
        language: Language of the song; blank uses the one in ``info``, else the default.
        provider: LLM provider override.
        model: LLM model override.

    Returns:
        The plan file.
    """
    from apexmusic.processing.video import MusicVideoGenerator

    duration, audio = _song_audio(info, music_file)
    lyrics = _song_lyrics(info, lyrics_file)
    title = str(info.get("song_title") or info.get("title") or Path(music_file).stem.replace("_", " ")).strip()
    if not title:
        title = "untitled"
        logger.warning("The song has no title: the plan is called '%s'", title)

    generator = MusicVideoGenerator(llm_service=_get_llm(provider, model), artist_name=_ARTIST)
    return generator.run(
        str(info.get("clip_description") or ""),
        output_dir=output_dir or None,
        song_title=title,
        lyrics=lyrics,
        duration=duration,
        prompt=str(info.get("prompt") or ""),
        language=language or info.get("language") or None,
        audio_file=audio,
    )


def _handle_video(
    info_file: str,
    music_file: str = "",
    lyrics_file: str = "",
    output_dir: str = "",
    language: str = "",
    provider: str = "",
    model: str = "",
) -> int:
    """Plan a music video from a song-info JSON file, a music file, or both.

    Args:
        info_file: Path to the song info JSON.
        music_file: The song. A ``.json`` file given alone is read as the song info.
        lyrics_file: Optional path to a plain-text lyrics file.
        output_dir: Folder of the plan.
        language: Language of the song; blank uses the one in the song info, else the default.
        provider: LLM provider override.
        model: LLM model override.

    Returns:
        Exit code.
    """
    if not info_file and music_file.lower().endswith(".json"):
        info_file, music_file = music_file, ""
    if not info_file and not music_file:
        logger.error("Provide --info <song.json>, -f <music_file>, or both.")
        return 1
    plan = _plan_video(
        _read_json_object(info_file) if info_file else {},
        music_file=music_file,
        lyrics_file=lyrics_file,
        output_dir=output_dir,
        language=language,
        provider=provider,
        model=model,
    )
    typer.echo(f"Video plan: {plan}")
    return 0


def _save_picture(picture: Any, target: Path) -> None:
    """Write a picture in the format its file name asks for.

    Args:
        picture: A ``GeneratedImage`` or a PIL image.
        target: Output file.
    """
    from PIL import Image

    if isinstance(picture, Image.Image):
        picture.convert("RGB").save(target)
    elif picture.suffix == target.suffix.lower():
        picture.save(target)  # the original bytes
    else:
        with Image.open(BytesIO(picture.data)) as image:
            image.convert("RGB").save(target)


def _handle_image(
    prompt: str,
    output: str,
    provider: str,
    model: str,
    size: str,
    seed: int | None,
    references: list[str],
    strength: float | None,
    negative: str,
) -> int:
    """Draw a picture, or one per reference picture.

    Args:
        prompt: What to draw.
        output: Picture file; blank makes a new one in the default output folder.
        provider: Image backend (not the LLM); blank uses the configured one, else the local diffusers.
        model: Image model.
        size: ``WIDTHxHEIGHT``.
        seed: Random seed.
        references: Pictures to start from; they are always processed by the local Stable Diffusion.
        strength: How far to move away from the reference, 0 to 1.
        negative: What to avoid.

    Returns:
        Exit code.

    Raises:
        ValueError: If the options cannot work together or the file type is unknown.
    """
    from apexmusic.llm import image

    target = (
        Path(output)
        if output
        else _free_path(Path(DEFAULT_OUTPUT_DIR) / "images" / f"{_safe_filename(prompt, 'image', 60)}.png")
    )
    if target.suffix.lower() not in _PICTURE_FORMATS:
        raise ValueError(f"unsupported picture file {target}: use {', '.join(_PICTURE_FORMATS)}")
    dimensions = parse_size(size) if size else None
    if not references and (negative or strength is not None):
        raise ValueError("--negative and --strength only work together with --reference")
    if references and provider.lower() not in {"", "local", "diffusers"}:
        raise ValueError(f"--reference works with the local diffusers model only, not with '{provider}'")
    for reference in references:
        _require_file(reference, "reference picture")
    target.parent.mkdir(parents=True, exist_ok=True)

    if not references:
        answer = image.generate_image(
            prompt, provider=provider or None, model=model or None, size=size or None, seed=seed
        )
        _save_picture(answer, target)
        typer.echo(f"Picture ({answer.provider}, {answer.model}): {target}")
        return 0

    options: dict[str, Any] = {"negative_prompt": negative or None, "seed": seed}
    if dimensions:
        options |= {"width": dimensions[0], "height": dimensions[1]}
    if strength is not None:
        options["strength"] = strength
    with image.ImageGenerator(model or image.DEFAULT_IMAGE_MODEL) as generator:
        pictures = generator.generate(prompt, reference_images=references, **options)
    for number, picture in enumerate(pictures, 1):
        path = target
        if len(pictures) > 1:
            path = target.with_stem(f"{target.stem}_{number}")
            if not output:
                path = _free_path(path)
        _save_picture(picture, path)
        typer.echo(f"Picture: {path}")
    return 0


def _handle_generate_video(
    prompt: str,
    output: str,
    image: str,
    model: str,
    variant: str,
    size: str,
    frames: int | None,
    fps: float | None,
    steps: int | None,
    guidance: float | None,
    seed: int | None,
    audio: str,
    offload: str,
) -> int:
    """Generate a short clip with a local video model.

    Args:
        prompt: What to show.
        output: The ``.mp4``; blank makes a new one in the default output folder.
        image: Picture to animate.
        model: Video model (not the LLM); blank uses ``APEXMUSIC_VIDEO_MODEL``, else the default one.
        variant: Weight files of the model, e.g. ``fp16``.
        size: ``WIDTHxHEIGHT``.
        frames: Number of frames.
        fps: Frame rate of the file.
        steps: Denoising steps.
        guidance: Guidance scale.
        seed: Random seed.
        audio: Soundtrack.
        offload: Memory mode.

    Returns:
        Exit code.

    Raises:
        ValueError: If the output is not an ``.mp4`` or the soundtrack is silent.
    """
    from apexmusic import media
    from apexmusic.llm.image import VideoGenerator

    target = (
        Path(output)
        if output
        else _free_path(Path(DEFAULT_OUTPUT_DIR) / "videos" / f"{_safe_filename(prompt, 'video', 60)}.mp4")
    )
    if target.suffix.lower() != ".mp4":
        raise ValueError(f"the output must be an .mp4 file, not {target}")
    width, height = parse_size(size) if size else (None, None)
    _require_tools("ffmpeg", "ffprobe")
    if image:
        _require_file(image, "picture")
    if audio and not any(stream.get("codec_type") == "audio" for stream in media.probe(audio)["streams"]):
        raise ValueError(f"{audio} has no audio stream")
    target.parent.mkdir(parents=True, exist_ok=True)

    with VideoGenerator(model or None, variant=variant or None, offload=offload or None) as generator:
        pictures = generator.generate(
            prompt,
            reference_image=image or None,
            num_frames=frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=width,
            height=height,
            seed=seed,
        )
        generator.frames_to_video(pictures, target, fps=fps, audio_path=audio or None)
    typer.echo(f"Video ({len(pictures)} frames): {target}")
    return 0


def _render_plan(plan: Path, output: Path, *, audio: str | None, **options: Any) -> "RenderReport":
    """Render a plan and tell how it went.

    Args:
        plan: Plan JSON file.
        output: Target ``.mp4``.
        audio: Soundtrack.
        **options: Other settings of :meth:`MusicVideoRenderer.render`.

    Returns:
        The report; failed scenes are black.
    """
    from apexmusic.processing.render import MusicVideoRenderer

    report = MusicVideoRenderer().render(plan, output, audio=audio, **options)
    typer.echo(f"Video ({report.n_success} of {report.n_total} scenes): {report.output}")
    for scene, reason in report.failures:
        logger.warning("%s: %s", scene, reason)
    if report.n_failed:
        logger.warning("Failed scenes are black. Render the same plan again to generate only those.")
    return report


def _handle_render(
    plan: str,
    output: str,
    audio: str,
    mode: str,
    size: str,
    fps: int,
    seed: int | None,
    max_scenes: int | None,
    keep_clips: bool,
) -> int:
    """Turn a video plan into an MP4.

    Args:
        plan: Plan JSON file.
        output: Target ``.mp4``; blank names it after the plan, in the same folder.
        audio: Soundtrack; blank uses the ``audio_file`` of the plan when that file exists.
        mode: ``video`` or ``stills``.
        size: ``WIDTHxHEIGHT``.
        fps: Frame rate.
        seed: Random seed.
        max_scenes: Render only the first scenes.
        keep_clips: Keep the clip of each scene.

    Returns:
        Exit code (0 when the video was written, even if some scenes failed).
    """
    source = Path(plan)
    metadata = _read_json_object(source).get("metadata")
    if not audio and isinstance(metadata, dict) and metadata.get("audio_file"):
        audio = str(metadata["audio_file"])
        if not Path(audio).is_file():
            logger.warning("The audio file of the plan does not exist, the video will be silent: %s", audio)
            audio = ""
    _render_plan(
        source,
        Path(output) if output else source.with_name(f"{source.stem.removesuffix('_music_video_plan')}.mp4"),
        audio=audio or None,
        mode=mode,
        size=parse_size(size),
        fps=fps,
        seed=seed,
        max_scenes=max_scenes,
        keep_clips=keep_clips,
    )
    return 0


def _handle_config(action: str) -> int:
    """Show or create the configuration file.

    Args:
        action: ``show``, ``init`` or ``path``.

    Returns:
        Exit code.
    """
    if action == "init":
        target = Path(config.FILE_NAME).absolute()
        with target.open("x", encoding="utf-8", newline="\n") as file:  # never replaces a file
            file.write(config.example_text())
        typer.echo(f"Created {target}: remove the # of the lines you want to change.")
        return 0
    path = config.loaded().path
    if action == "path":
        typer.echo(path or f"no {config.FILE_NAME} found ('apexmusic config init' creates one)")
        config.check()
        return 0
    typer.echo(f"Configuration file: {path or 'none'}")
    config.check()
    rows = config.describe()
    width = max(len(key) for key, _, _ in rows)
    for key, text, origin in rows:
        typer.echo(f"{key:<{width}}  {text}  [{origin}]")
    typer.echo("\nSecrets (environment or .env):")
    for name in config.SECRETS:
        typer.echo(f"{name:<{width}}  {'set' if os.environ.get(name, '').strip() else 'not set'}")
    return 0


def _handle_bots(verbose: bool = False, urls_file: str = "") -> int:
    """Open browser bots for every URL in the bots file.

    Args:
        verbose: Print extra status messages.
        urls_file: Override path for the URL list.

    Returns:
        Exit code.
    """
    default = os.environ.get(
        "BOTS_FILE",
        str(Path(__file__).parent.parent.parent / "docs" / "bots.txt"),
    )
    bots_file = urls_file or default

    try:
        lines = Path(bots_file).read_text(encoding="utf-8").splitlines()
    except OSError:
        logger.exception("Bots file not found: %s", bots_file)
        return 1

    urls = [ln.strip() for ln in lines if ln.strip().startswith("http")]
    if not urls:
        logger.error("No URLs found in %s", bots_file)
        return 1

    if verbose:
        typer.echo(f"Found {len(urls)} URLs")

    from apexmusic.processing.bots import BrowserBot

    bot = BrowserBot(
        use_selenium=False,
        max_parallel_instances=10,
        whatchdog_timer=5 * 60,
        minimize_windows=True,
    )
    bot.open_browsers(urls, num_instances=1, duration_seconds=290)
    bot.wait_for_completion()
    bot.close_all()
    if verbose:
        typer.echo("Bot operation completed.")
    return 0


def _gpu_status() -> str:
    """Try the GPU with the library that image, video and cartoon generation use.

    Returns:
        One line of text.
    """
    import torch

    if not torch.cuda.is_available():
        return f"-- GPU: no CUDA GPU usable by torch {torch.__version__} (CUDA build: {torch.version.cuda})"
    total = int(torch.arange(10, device="cuda").sum())
    mark = "OK" if total == 45 else "--"
    return f"{mark} GPU: {torch.cuda.get_device_name()} (torch {torch.__version__})"


def _provider_status(kind: str) -> str:
    """Probe the providers of one kind.

    Args:
        kind: ``LLM`` or ``embedding``.

    Returns:
        One line per provider.
    """
    from pyllmrouter import probe_embedders, probe_providers

    chat = kind == "LLM"
    statuses = probe_providers() if chat else probe_embedders()
    if not any(status.available for status in statuses):
        logger.error("No %s provider available — run: apexmusic providers%s", kind, "" if chat else " --embeddings")
    return "\n".join(
        f"{'OK' if s.available else '--'} {kind} provider {s.provider.value}: {s.detail}" for s in statuses
    )


def _ffmpeg_status() -> str:
    """Look for the FFmpeg tools.

    Returns:
        One line of text.
    """
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    return f"-- FFmpeg: {' and '.join(missing)} not found on PATH" if missing else "OK FFmpeg"


def _handle_test(verbose: bool = False) -> int:
    """Run system health checks for the GPU, FFmpeg and the LLM providers.

    Args:
        verbose: Print extra status messages.

    Returns:
        Exit code (always 0 — individual failures are logged, not fatal).
    """
    if verbose:
        typer.echo("Apex Music Machine — System Test")
    checks: dict[str, Callable[[], str]] = {
        "GPU": _gpu_status,
        "FFmpeg": _ffmpeg_status,
        "LLM provider": lambda: _provider_status("LLM"),
        "embedding provider": lambda: _provider_status("embedding"),
    }
    for name, check in checks.items():
        try:
            typer.echo(check())
        except Exception as exc:
            logger.error("The %s check failed: %s", name, exc, exc_info=verbose)  # noqa: TRY400
    if verbose:
        typer.echo("System test completed.")
    return 0


def _handle_download_lyrics(band: str, output_dir: str, delay: float) -> int:
    """Scrape and save all lyrics for *band* as markdown files.

    Args:
        band: Artist or band name.
        output_dir: Target directory for ``.md`` files.
        delay: Polite delay in seconds between HTTP requests.

    Returns:
        Exit code.
    """
    from apexmusic.processing.lyrics import LyricsScraper

    scraper = LyricsScraper(output_dir=output_dir, delay=delay)
    typer.echo(f"Downloading lyrics for '{band}' → {output_dir}/")
    files = scraper.download_band_lyrics(band)
    typer.echo(f"Saved {len(files)} lyric file(s).")
    return 0 if files else 1


def _generate_lyrics(
    *,
    topic: str,
    lyrics_dir: str,
    db_path: str,
    model: str | None,
    reindex: bool,
    backend: str | None,
    embedding_provider: str | None,
    embedding_model: str | None,
) -> str:
    """Index the lyric library and write new lyrics (ChromaDB + LLM RAG).

    Args:
        topic: Theme or description for the new song.
        lyrics_dir: Folder containing indexed ``.md`` lyric files.
        db_path: ChromaDB storage directory.
        model: Model override (model ID of the selected provider).
        reindex: Force re-embedding of all lyrics.
        backend: LLM provider name (``"claude"``, ``"gemini"``, ``"ollama"``, ...); blank auto-detects.
        embedding_provider: Embedding provider (``gemini``, ``ollama``, ``llamacpp``); blank auto-detects.
        embedding_model: Embedding model of that provider; blank uses the default.

    Returns:
        The lyrics.

    Raises:
        RuntimeError: If the library is empty.
    """
    from apexmusic.processing.inference import LyricInferenceEngine

    engine = LyricInferenceEngine(
        lyrics_dir=lyrics_dir,
        db_path=db_path,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
    )

    typer.echo("Indexing lyrics…")
    indexed = engine.index_lyrics(force=reindex)
    total = engine._collection.count()
    if total == 0:
        raise RuntimeError(f"No lyrics indexed from {lyrics_dir}. Run 'download-lyrics' first.")
    if indexed:
        typer.echo(f"Indexed {indexed} new song(s) ({total} total chunks).")

    typer.echo(f"Generating lyrics about: {topic}")
    return engine.generate(topic=topic, model=model, backend=backend)


def _handle_infer_lyrics(
    topic: str,
    lyrics_dir: str,
    db_path: str,
    model: str | None,
    reindex: bool,
    output_file: str,
    backend: str | None = None,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
) -> int:
    """Generate new lyrics via ChromaDB + LLM RAG.

    Args:
        topic: Theme or description for the new song.
        lyrics_dir: Folder containing indexed ``.md`` lyric files.
        db_path: ChromaDB storage directory.
        model: Model override (model ID of the selected provider).
        reindex: Force re-embedding of all lyrics.
        output_file: Write generated lyrics here (stdout if empty).
        backend: LLM provider name (``"claude"``, ``"gemini"``, ``"ollama"``, ...); blank auto-detects.
        embedding_provider: Embedding provider (``gemini``, ``ollama``, ``llamacpp``); blank auto-detects.
        embedding_model: Embedding model of that provider; blank uses the default.

    Returns:
        Exit code.
    """
    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    lyrics = _generate_lyrics(
        topic=topic,
        lyrics_dir=lyrics_dir,
        db_path=db_path,
        model=model,
        reindex=reindex,
        backend=backend,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
    )
    if output_file:
        _save_or_print(lyrics, Path(output_file))
        typer.echo(f"Lyrics saved to {output_file}")
    else:
        typer.echo("\n" + lyrics)
    return 0


def _handle_new_lyrics_data(
    topic: str,
    lyrics_dir: str,
    db_path: str,
    model: str | None,
    reindex: bool,
    output_path: str,
    backend: str | None = None,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
) -> int:
    """Generate new lyrics via ChromaDB + LLM RAG (with translations).

    Args:
        topic: Theme or description for the new song.
        lyrics_dir: Folder containing indexed ``.md`` lyric files.
        db_path: ChromaDB storage directory.
        model: Model override (model ID of the selected provider).
        reindex: Force re-embedding of all lyrics.
        output_path: Directory to write the ``<title>.json`` package into (stdout if empty).
        backend: LLM provider name (``"claude"``, ``"gemini"``, ``"ollama"``, ...); blank auto-detects.
        embedding_provider: Embedding provider (``gemini``, ``ollama``, ``llamacpp``); blank auto-detects.
        embedding_model: Embedding model of that provider; blank uses the default.

    Returns:
        Exit code (1 when the LLM produced nothing but the lyrics, which are saved all the same).
    """
    from apexmusic.processing.translation import LyricsTranslationService

    if output_path:
        Path(output_path).mkdir(parents=True, exist_ok=True)
    lyrics = _generate_lyrics(
        topic=topic,
        lyrics_dir=lyrics_dir,
        db_path=db_path,
        model=model,
        reindex=reindex,
        backend=backend,
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
    )

    typer.echo("translating lyrics")
    data = LyricsTranslationService(backend=backend, model=model).process(lyrics=lyrics)
    json_data = json.dumps(data, indent=4, ensure_ascii=False)

    if output_path:
        filepath = _free_path(Path(output_path) / f"{_safe_filename(data['title'] or topic)}.json")
        _save_or_print(json_data, filepath)
        typer.echo(f"Lyrics data saved to {filepath}")
    else:
        typer.echo("\n" + json_data)

    results = {name: bool(data[name]) for name in ("title", "analysis", "brief")}
    for item in data["translations"]:
        results[f"translation {item['language']}"] = any(text for key, text in item.items() if key != "language")
    empty = [name for name, filled in results.items() if not filled]
    if empty:
        logger.warning("The LLM returned nothing for: %s", ", ".join(empty))
    return 1 if len(empty) == len(results) else 0


def _handle_suno_gateway(action: str, port: int) -> int:
    """Start, stop, or report status of the Suno Docker gateway.

    Args:
        action: One of ``start``, ``stop``, ``status``.
        port: Host port to bind.

    Returns:
        Exit code.
    """
    from apexmusic.processing.suno import SunoGateway

    gateway = SunoGateway(port=port)
    match action:
        case "start":
            typer.echo(f"Starting Suno gateway on port {port}…")
            if gateway.start():
                typer.echo(f"Gateway ready → http://localhost:{port}")
                return 0
            return 1
        case "stop":
            if not gateway.stop():
                return 1
            typer.echo("Gateway stopped.")
            return 0
        case "status":
            if gateway._is_ready():
                typer.echo(f"Gateway is running at http://localhost:{port}")
            else:
                typer.echo("Gateway is NOT running. Use: apexmusic suno-gateway start")
            return 0
        case _:
            logger.error("Unknown action '%s'. Use: start | stop | status", action)
            return 1


def _generate_music(
    prompt: str, *, lyrics: str | None, title: str, style: str, output_dir: str, api_url: str = ""
) -> list[Path]:
    """Generate a music track via the Suno Docker gateway.

    Args:
        prompt: Music style / description.
        lyrics: Lyrics to sing.
        title: Song title.
        style: Comma-separated Suno style tags.
        output_dir: Directory for downloaded MP3 files.
        api_url: Gateway base URL; blank uses ``SUNO_API_URL``, else the local gateway.

    Returns:
        The downloaded files (Suno makes several versions), at least one.

    Raises:
        RuntimeError: If there is no file.
    """
    from apexmusic.processing.suno import SunoClient

    typer.echo(f"Generating music: '{title}'…")
    files = SunoClient(api_url=api_url or None).generate(
        prompt=prompt, lyrics=lyrics, title=title, style=style, output_dir=output_dir
    )
    if not files:
        raise RuntimeError("Music generation failed or timed out.")
    for fp in files:
        typer.echo(f"Generated: {fp}")
    return files


def _handle_generate_music(
    prompt: str,
    lyrics_file: str,
    title: str,
    style: str,
    output_dir: str,
    api_url: str,
) -> int:
    """Generate a music track via the Suno Docker gateway.

    Args:
        prompt: Music style / description.
        lyrics_file: Optional path to a lyrics text file.
        title: Song title.
        style: Comma-separated Suno style tags.
        output_dir: Directory for downloaded MP3 files.
        api_url: Override for the gateway base URL.

    Returns:
        Exit code.
    """
    lyrics = _read_text(lyrics_file) if lyrics_file else None
    _generate_music(prompt, lyrics=lyrics, title=title, style=style, output_dir=output_dir, api_url=api_url)
    return 0


def _handle_upload_youtube(
    video_path: str,
    title: str,
    description: str,
    tags: list[str],
    privacy: str,
    oauth_file: str,
) -> int:
    """Upload a video file to YouTube.

    Args:
        video_path: Local path to the video file.
        title: Video title (defaults to filename stem).
        description: Video description text.
        tags: Keyword tags.
        privacy: ``public``, ``unlisted``, or ``private``.
        oauth_file: Path to ``client_secret.json``.

    Returns:
        Exit code.

    Raises:
        RuntimeError: If the upload failed.
    """
    from apexmusic.processing.youtube import YouTubeUploader

    uploader = YouTubeUploader(client_secret_file=oauth_file)
    video_title = title or Path(video_path).stem
    typer.echo(f"Uploading '{video_title}' to YouTube…")
    video_id = uploader.upload(
        video_path=video_path,
        title=video_title,
        description=description,
        tags=tags,
        privacy=privacy,
    )
    if not video_id:
        raise RuntimeError("YouTube upload failed.")
    typer.echo(f"Published: https://youtu.be/{video_id}")
    return 0


def _handle_cartoonize(
    input_path: str,
    output_path: str,
    optical_flow: bool = True,
    batch_size: int = 8,
    codec: str = "h264_nvenc",
) -> int:
    """Convert a video to a cartoon.

    Args:
        input_path: Local path to the video file.
        output_path: Local path to the cartoonized video file.
        optical_flow: True to use temporal stabilization.
        batch_size: Frames processed at once (reduced automatically when the GPU memory is not enough).
        codec: FFmpeg video encoder.

    Returns:
        Exit code.
    """
    _require_file(input_path, "input video")  # importing the models takes a while
    from apexmusic.processing.cartoonizer import CartoonizerPipeline, PipelineConfig

    typer.echo(f"Cartoonizing '{input_path}'…")
    config = PipelineConfig(
        input_path=input_path,
        output_path=output_path,
        encoder_codec=codec,
        batch_size=batch_size,
        use_temporal_stabilization=optical_flow,
        verbose=_state.verbose,
    )
    CartoonizerPipeline(config).execute()
    typer.echo(f"Finished '{output_path}'…")
    return 0


def _check_youtube_login(oauth_file: str) -> None:
    """Check that an upload can log in, without contacting Google.

    Args:
        oauth_file: Path to ``client_secret.json``.

    Raises:
        FileNotFoundError: If there is neither that file nor a saved login.
    """
    from apexmusic.processing.youtube import YouTubeUploader

    token_file = YouTubeUploader(client_secret_file=oauth_file).token_file
    if not Path(oauth_file).is_file() and not Path(token_file).is_file():
        raise FileNotFoundError(
            f"no YouTube login: {oauth_file} (YOUTUBE_CLIENT_SECRET) does not exist. "
            "Download it from Google Cloud Console, or use --skip-upload"
        )


def _handle_pipeline(
    band: str,
    topic: str,
    style: str,
    output_dir: str,
    privacy: str,
    lyrics_dir: str,
    language: str,
    render_mode: str,
    skip_download: bool,
    skip_render: bool,
    skip_upload: bool,
) -> int:
    """Execute the full music-machine pipeline end-to-end.

    Steps: download lyrics → write new lyrics → generate music → plan the video → render it → upload to YouTube.
    Every step gets the exact files the step before it made.

    Args:
        band: Band name used as lyrics source; it is never published.
        topic: Theme for the generated song.
        style: Suno style tags (comma-separated).
        output_dir: Base directory for all artefacts.
        privacy: YouTube privacy setting.
        lyrics_dir: Directory holding indexed lyric ``.md`` files.
        language: Language of the song, for the video plan.
        render_mode: ``video`` or ``stills``.
        skip_download: Skip the lyrics-download step.
        skip_render: Stop after the video plan; there is nothing to upload then.
        skip_upload: Skip the YouTube-upload step.

    Returns:
        Exit code.

    Raises:
        RuntimeError: If a step failed, or some scenes of a video to upload did.
    """
    from apexmusic.media import probe_duration

    upload = not (skip_upload or skip_render)
    oauth_file = os.environ.get("YOUTUBE_CLIENT_SECRET") or "client_secret.json"
    if upload:
        _check_youtube_login(oauth_file)
    _require_tools("ffprobe", *([] if skip_render else ["ffmpeg"]))

    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    # not str.title(): it writes "Don'T" and "Nyc"
    song_title = f"{' '.join(word[:1].upper() + word[1:] for word in topic.split())} - {_ARTIST}"

    if not skip_download:
        typer.echo(f"\n[1/6] Downloading lyrics for '{band}'…")
        try:
            found = _handle_download_lyrics(band=band, output_dir=lyrics_dir, delay=1.5) == 0
        except Exception as exc:
            logger.warning("%s", _describe(exc))
            found = False
        if not found:
            logger.warning("No lyrics were downloaded — continuing with the existing files.")

    typer.echo(f"\n[2/6] Generating lyrics about '{topic}'…")
    with _step("lyrics"):
        lyrics = _generate_lyrics(
            topic=topic,
            lyrics_dir=lyrics_dir,
            db_path=str(base / ".chromadb"),
            model=_state.model or None,
            reindex=False,
            backend=_state.provider or None,
            embedding_provider=_state.embedding_provider or None,
            embedding_model=_state.embedding_model or None,
        )
        _save_or_print(lyrics, base / "generated_lyrics.txt")

    typer.echo("\n[3/6] Generating music track via Suno…")
    with _step("music"):
        track = _generate_music(
            f"{style} — {topic}", lyrics=lyrics, title=song_title, style=style, output_dir=str(base / "music")
        )[0]
        duration = probe_duration(track)
    typer.echo(f"Using {track} ({duration:.0f} s)")

    typer.echo("\n[4/6] Planning the music video…")
    with _step("video plan"):
        song_info = {
            "song_title": song_title,
            "lyrics": lyrics,
            "clip_description": f"A music video for '{song_title}' — {style}.",
            "duration": duration,
            "prompt": style,
            "language": language,
            "audio_file": str(track.resolve()),
        }
        (base / "song_info.json").write_text(json.dumps(song_info, indent=2, ensure_ascii=False), encoding="utf-8")
        # tracks have unique names: a second song about the same topic must not replace the plan of the first
        plan = _plan_video(song_info, output_dir=str(base)).replace(base / f"{track.stem}_music_video_plan.json")
    typer.echo(f"Video plan: {plan}")

    if skip_render:
        typer.echo("\nPipeline complete! Nothing was uploaded: the video was not rendered (--skip-render).")
        return 0

    typer.echo(f"\n[5/6] Rendering the music video ({render_mode})…")
    output = base / f"{track.stem}.mp4"
    resume = f'apexmusic render "{plan}" -o "{output}" --mode {render_mode}'
    typer.echo(f"If this is interrupted, continue with: {resume}")
    with _step("render"):
        report = _render_plan(plan, output, audio=str(track), mode=render_mode)

    if not upload:
        typer.echo("\nPipeline complete! Nothing was uploaded (--skip-upload).")
        return 0
    if report.n_failed:
        raise RuntimeError(
            f"{report.n_failed} of {report.n_total} scenes failed, so the video was not uploaded. "
            f"Finish it with: {resume}"
        )

    typer.echo(f"\n[6/6] Uploading to YouTube (privacy={privacy})…")
    with _step("upload"):
        text = (_read_json_object(plan).get("social") or {}).get("video_description") or ""
        credits_text = f"Generated by {_ARTIST}\nStyle: {style}\nTheme: {topic}"
        _handle_upload_youtube(
            video_path=str(report.output),
            title=song_title,
            description=f"{text}\n\n{credits_text}".strip(),
            tags=["AI music", "generated", *(tag.strip() for tag in style.split(",") if tag.strip())],
            privacy=privacy,
            oauth_file=oauth_file,
        )

    typer.echo("\nPipeline complete!")
    return 0


# ---------------------------------------------------------------------------
# Typer commands
# ---------------------------------------------------------------------------


@app.command("ver")
def version_cmd() -> None:
    """Show version."""
    from apexmusic import __version__

    typer.echo(f"apexmusic {__version__}")
    raise typer.Exit(code=0)


@app.command()
def providers(
    as_json: Annotated[
        bool, typer.Option("--json", help="Machine-readable list of the LLM providers (add --embeddings for those)")
    ] = False,
    embeddings: Annotated[
        bool, typer.Option("--embeddings", help="Show only the embedding providers (lyric RAG)")
    ] = False,
) -> None:
    """Show which LLM and embedding providers are available (see --provider / --embedding-provider)."""
    _run(_handle_providers, as_json=as_json, embeddings=embeddings)


@app.command()
def chat() -> None:
    """Interactive chat with the AI assistant."""
    _run(_handle_chat, provider=_state.provider, model=_state.model, verbose=_state.verbose)


@app.command()
def video(
    info: Annotated[str, typer.Option("--info", help="Song info JSON file")] = "",
    lyrics: Annotated[str, typer.Option("--lyrics", help="Plain-text lyrics file (optional)")] = "",
    music_file: Annotated[
        str,
        typer.Option("-f", "--file", help="Music file: gives the duration, and the title when there is no --info"),
    ] = "",
    output: Annotated[
        str, typer.Option("--output", "-o", help="Folder of the plan (default: the default output folder)")
    ] = "",
    language: Annotated[
        str,
        typer.Option("--language", help="Language of the song (default: that of the song info, else portuguese)"),
    ] = "",
) -> None:
    """Plan a music video from a song-info JSON file and/or a music file (see 'render' to make the video)."""
    _run(
        _handle_video,
        info_file=info,
        music_file=music_file,
        lyrics_file=lyrics,
        output_dir=output,
        language=language.strip(),
        provider=_state.provider,
        model=_state.model,
    )


@app.command("image")
def image_cmd(
    prompt: Annotated[str, typer.Argument(help="What to draw")],
    output: Annotated[
        str, typer.Option("--output", "-o", help="Picture file: .png, .jpg or .webp (default: a new file)")
    ] = "",
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            help=(
                "Image backend: diffusers (local) | gemini | openai | antigravity | claude | codex | auto. "
                "Not the LLM of the global --provider. Default: LLMROUTER_IMAGE_PROVIDER, else diffusers"
            ),
        ),
    ] = "",
    model: Annotated[
        str, typer.Option("--model", help="Image model of the backend (not the LLM of the global --model)")
    ] = "",
    size: Annotated[
        str,
        typer.Option(
            "--size", envvar="APEXMUSIC_IMAGE_SIZE", help="WIDTHxHEIGHT, e.g. 768x512 (multiples of 8 for diffusers)"
        ),
    ] = "",
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Repeatable result (diffusers only)")] = None,
    reference: Annotated[
        list[str] | None,
        typer.Option(
            "--reference",
            help="Picture to start from; repeat it for one result per picture. Uses the local Stable Diffusion",
        ),
    ] = None,
    strength: Annotated[
        float | None,
        typer.Option("--strength", min=0, max=1, help="With --reference: 0 keeps the picture, 1 ignores it"),
    ] = None,
    negative: Annotated[str, typer.Option("--negative", help="With --reference: what to avoid")] = "",
) -> None:
    """Draw a picture with a local or cloud image model."""
    _run(
        _handle_image,
        prompt=prompt,
        output=output,
        provider=provider.strip(),
        model=model,
        size=size,
        seed=seed,
        references=reference or [],
        strength=strength,
        negative=negative,
    )


@app.command("generate-video")
def generate_video_cmd(
    prompt: Annotated[str, typer.Argument(help="What to show")],
    output: Annotated[str, typer.Option("--output", "-o", help="The .mp4 file (default: a new file)")] = "",
    image: Annotated[str, typer.Option("--image", help="Picture to animate, for models that support it")] = "",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help=(
                "Hugging Face video model (not the LLM of the global --model). "
                "Default: APEXMUSIC_VIDEO_MODEL, else SANA-Video 2B"
            ),
        ),
    ] = "",
    variant: Annotated[
        str, typer.Option("--variant", help="Weight files of the model, e.g. fp16 (default: APEXMUSIC_VIDEO_VARIANT)")
    ] = "",
    size: Annotated[
        str, typer.Option("--size", envvar="APEXMUSIC_VIDEO_SIZE", help="WIDTHxHEIGHT (default: that of the model)")
    ] = "",
    frames: Annotated[
        int | None, typer.Option("--frames", min=1, help="Number of frames (default: APEXMUSIC_VIDEO_FRAMES)")
    ] = None,
    fps: Annotated[
        float | None,
        typer.Option("--fps", min=1, envvar="APEXMUSIC_VIDEO_FPS", help="Frame rate (default: that of the model)"),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option("--steps", min=1, help="Denoising steps: more is slower (default: APEXMUSIC_VIDEO_STEPS)"),
    ] = None,
    guidance: Annotated[
        float | None,
        typer.Option("--guidance", min=0, help="How closely to follow the prompt (default: APEXMUSIC_VIDEO_GUIDANCE)"),
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Repeatable result")] = None,
    audio: Annotated[str, typer.Option("--audio", help="Soundtrack; it is cut to the length of the clip")] = "",
    offload: Annotated[
        str,
        typer.Option(
            "--offload",
            help="GPU memory: auto | none | model | sequential (slowest). Default: APEXMUSIC_VIDEO_OFFLOAD",
        ),
    ] = "",
) -> None:
    """Generate a short clip from a text or a picture with a local video model."""
    _run(
        _handle_generate_video,
        prompt=prompt,
        output=output,
        image=image,
        model=model,
        variant=variant,
        size=size,
        frames=frames,
        fps=fps,
        steps=steps,
        guidance=guidance,
        seed=seed,
        audio=audio,
        offload=offload,
    )


@app.command("render")
def render_cmd(
    plan: Annotated[str, typer.Argument(help="Plan JSON file made by the 'video' command")],
    output: Annotated[
        str, typer.Option("--output", "-o", help="The .mp4 file (default: named after the plan, next to it)")
    ] = "",
    audio: Annotated[
        str, typer.Option("--audio", help="Soundtrack; it decides the length (default: the audio file of the plan)")
    ] = "",
    mode: Annotated[
        _RenderMode,
        typer.Option(
            "--mode",
            envvar="APEXMUSIC_RENDER_MODE",
            help=(
                "video = moving clips (model: APEXMUSIC_VIDEO_MODEL); "
                "stills = slow zoom into one picture per scene (backend: LLMROUTER_IMAGE_PROVIDER)"
            ),
        ),
    ] = _RenderMode.VIDEO,
    size: Annotated[
        str, typer.Option("--size", envvar="APEXMUSIC_RENDER_SIZE", help="WIDTHxHEIGHT, both even")
    ] = "832x480",
    fps: Annotated[int, typer.Option("--fps", min=1, envvar="APEXMUSIC_RENDER_FPS", help="Frame rate")] = 16,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Repeatable result")] = None,
    max_scenes: Annotated[
        int | None, typer.Option("--max-scenes", min=1, help="Render only the first scenes (a preview)")
    ] = None,
    keep_clips: Annotated[
        bool,
        typer.Option(
            "--keep-clips/--no-keep-clips", envvar="APEXMUSIC_RENDER_KEEP_CLIPS", help="Keep the clip of every scene"
        ),
    ] = False,
) -> None:
    """Render a video plan to an MP4 with the song as its soundtrack.

    Run it again after an interruption or a failed scene: finished clips are reused. The global --provider and --model
    select the LLM and have no effect here.
    """
    _run(
        _handle_render,
        plan=plan,
        output=output,
        audio=audio,
        mode=mode.value,
        size=size,
        fps=fps,
        seed=seed,
        max_scenes=max_scenes,
        keep_clips=keep_clips,
    )


@app.command("config")
def config_cmd(
    action: Annotated[_ConfigAction, typer.Argument(help="show | init | path")] = _ConfigAction.SHOW,
) -> None:
    """Show the settings in use and their origin, or create an apexmusic.toml to edit.

    show lists every setting; init writes a commented apexmusic.toml in the current folder; path prints the file in use.
    """
    _run(_handle_config, action=action.value)


@app.command()
def bots(
    urls_file: Annotated[str, typer.Option("--urls-file", "-u", help="Override path to URL list")] = "",
) -> None:
    """Run browser bots to visit music streaming URLs."""
    _run(_handle_bots, verbose=_state.verbose, urls_file=urls_file)


@app.command()
def test() -> None:
    """Run system health checks (GPU, FFmpeg, LLM providers)."""
    _run(_handle_test, verbose=_state.verbose)


@app.command("download-lyrics")
def download_lyrics_cmd(
    band: Annotated[str, typer.Argument(help="Band or artist name")],
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory")] = DEFAULT_SAMPLE_LYRICS_DIR,
    delay: Annotated[
        float, typer.Option("--delay", envvar="APEXMUSIC_LYRICS_DELAY", help="Seconds between HTTP requests")
    ] = 1.5,
) -> None:
    """Download all lyrics for a band and save as markdown files.

    Uses Genius API (``GENIUS_API_KEY`` env) or falls back to AZLyrics.
    """
    if output_dir in {"", None}:
        output_dir = DEFAULT_SAMPLE_LYRICS_DIR
    _run(_handle_download_lyrics, band=band, output_dir=output_dir, delay=delay)


@app.command("infer-lyrics")
def infer_lyrics_cmd(
    topic: Annotated[str, typer.Argument(help="Theme or topic for the new lyrics")],
    lyrics_dir: Annotated[
        str, typer.Option("--lyrics-dir", "-d", help="Directory with .md lyric files")
    ] = DEFAULT_SAMPLE_LYRICS_DIR,
    db_path: Annotated[str, typer.Option("--db-path", help="ChromaDB storage directory")] = DEFAULT_VECTORDB_DIR,
    model: Annotated[
        str | None, typer.Option("--model", help="Model override (model ID of the selected provider)")
    ] = None,
    reindex: Annotated[bool, typer.Option("--reindex", help="Force re-index all lyrics")] = False,
    output: Annotated[
        str, typer.Option("--output", "-o", help="Save the lyrics to this file (default: print them)")
    ] = "",
    backend: Annotated[
        str | None,
        typer.Option("--backend", "-b", help="LLM provider (same names as --provider); not set = auto-detect"),
    ] = None,
) -> None:
    """Generate new lyrics via RAG (ChromaDB + any LLM provider).

    Run ``download-lyrics`` first to populate the lyrics directory.
    Multiple lyric sets can coexist — index them all before inferring.
    Pick the LLM with ``--backend``/``--provider`` (e.g. ``claude``, ``gemini``, ``ollama``); when none is set the
    first available provider is auto-detected (see ``apexmusic providers``).
    """
    if lyrics_dir in {"", None}:
        lyrics_dir = DEFAULT_SAMPLE_LYRICS_DIR
    if db_path in {"", None}:
        db_path = DEFAULT_VECTORDB_DIR

    _run(
        _handle_infer_lyrics,
        topic=topic,
        lyrics_dir=lyrics_dir,
        db_path=db_path,
        model=model or _state.model or None,
        reindex=reindex,
        output_file=output,
        backend=backend or _state.provider or None,
        embedding_provider=_state.embedding_provider or None,
        embedding_model=_state.embedding_model or None,
    )


@app.command("lyrics")
def new_lyrics_cmd(
    topic: Annotated[str, typer.Argument(help="Theme or topic for the new lyrics")],
    lyrics_dir: Annotated[
        str, typer.Option("--lyrics-dir", "-d", help="Directory with .md lyric files")
    ] = DEFAULT_SAMPLE_LYRICS_DIR,
    db_path: Annotated[str, typer.Option("--db-path", help="ChromaDB storage directory")] = DEFAULT_VECTORDB_DIR,
    model: Annotated[
        str | None, typer.Option("--model", help="Model override (model ID of the selected provider)")
    ] = None,
    reindex: Annotated[bool, typer.Option("--reindex", help="Force re-index all lyrics")] = False,
    output: Annotated[
        str, typer.Option("--output", "-o", help="Directory to save the generated lyrics package (<title>.json) in")
    ] = "",
    backend: Annotated[
        str | None,
        typer.Option("--backend", "-b", help="LLM provider (same names as --provider); not set = auto-detect"),
    ] = None,
) -> None:
    """Generate new lyrics via RAG (ChromaDB + any LLM provider).

    Run ``download-lyrics`` first to populate the lyrics directory.
    Multiple lyric sets can coexist — index them all before inferring.
    Pick the LLM with ``--backend``/``--provider`` (e.g. ``claude``, ``gemini``, ``ollama``); when none is set the
    first available provider is auto-detected (see ``apexmusic providers``).
    """
    if lyrics_dir in {"", None}:
        lyrics_dir = DEFAULT_SAMPLE_LYRICS_DIR
    if db_path in {"", None}:
        db_path = DEFAULT_VECTORDB_DIR
    if output in {"", None}:
        output = DEFAULT_OUTPUT_LYRICS_DIR

    _run(
        _handle_new_lyrics_data,
        topic=topic,
        lyrics_dir=lyrics_dir,
        db_path=db_path,
        model=model or _state.model or None,
        reindex=reindex,
        output_path=output,
        backend=backend or _state.provider or None,
        embedding_provider=_state.embedding_provider or None,
        embedding_model=_state.embedding_model or None,
    )


@app.command("suno-gateway")
def suno_gateway_cmd(
    action: Annotated[str, typer.Argument(help="start | stop | status")] = "start",
    port: Annotated[int, typer.Option("--port", envvar="APEXMUSIC_SUNO_PORT", help="Host port for the gateway")] = 3000,
) -> None:
    """Manage the Suno AI music-generation Docker gateway.

    Requires Docker and the ``SUNO_COOKIE`` environment variable.
    """
    _run(_handle_suno_gateway, action=action, port=port)


@app.command("generate-music")
def generate_music_cmd(
    prompt: Annotated[str, typer.Argument(help="Music style / description prompt")],
    lyrics_file: Annotated[str, typer.Option("--lyrics-file", "-l", help="Lyrics file to embed")] = "",
    title: Annotated[str, typer.Option("--title", "-t", help="Song title")] = "Generated Song",
    style: Annotated[str, typer.Option("--style", "-s", help="Suno style tags (comma-separated)")] = "",
    output_dir: Annotated[
        str, typer.Option("--output-dir", "-o", envvar="APEXMUSIC_MUSIC_DIR", help="Directory for MP3 files")
    ] = "output/music",
    api_url: Annotated[str, typer.Option("--api-url", help="Suno gateway URL override")] = "",
) -> None:
    """Generate a music track via the Suno Docker gateway.

    Start the gateway first with: ``apexmusic suno-gateway start``
    """
    _run(
        _handle_generate_music,
        prompt=prompt,
        lyrics_file=lyrics_file,
        title=title,
        style=style,
        output_dir=output_dir,
        api_url=api_url,
    )


@app.command("cartoon")
def cartoonize_video_cmd(
    input_file: Annotated[str, typer.Option("--input", "-i", help="Input video")],
    output_file: Annotated[str, typer.Option("--output", "-o", help="Output video: .mp4, .mov or .mkv")],
    optical_flow: Annotated[
        bool,
        typer.Option(
            "--optical_flow/--no-optical_flow",
            "--optical-flow/--no-optical-flow",
            envvar="APEXMUSIC_CARTOON_OPTICAL_FLOW",
            help="Use optical flow to reduce flicker (slower)",
        ),
    ] = False,
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            min=1,
            envvar="APEXMUSIC_CARTOON_BATCH_SIZE",
            help="Frames processed at once; reduced when GPU memory runs out",
        ),
    ] = 8,
    codec: Annotated[
        str,
        typer.Option(
            "--codec",
            envvar="APEXMUSIC_CARTOON_CODEC",
            help="Encoder: h264_nvenc | hevc_nvenc | av1_nvenc | libx264 | libx265",
        ),
    ] = "h264_nvenc",
) -> None:
    """Convert a video to a cartoon (needs an NVIDIA GPU)."""
    _run(
        _handle_cartoonize,
        input_path=input_file,
        output_path=output_file,
        optical_flow=optical_flow,
        batch_size=batch_size,
        codec=codec,
    )


@app.command("upload-youtube")
def upload_youtube_cmd(
    video_path: Annotated[str, typer.Argument(help="Path to the video file")],
    title: Annotated[str, typer.Option("--title", "-t", help="Video title (defaults to filename)")] = "",
    description: Annotated[str, typer.Option("--description", "-d", help="Video description")] = "",
    tags: Annotated[str, typer.Option("--tags", help="Comma-separated keyword tags")] = "",
    privacy: Annotated[
        _Privacy, typer.Option("--privacy", envvar="APEXMUSIC_YOUTUBE_PRIVACY", help="Who can see the video")
    ] = _Privacy.PUBLIC,
    oauth_file: Annotated[
        str,
        typer.Option("--oauth-file", envvar="YOUTUBE_CLIENT_SECRET", help="Path to OAuth client secret JSON"),
    ] = "client_secret.json",
) -> None:
    """Upload a generated video to YouTube.

    OAuth credentials are cached after the first browser-based consent flow.
    Set ``YOUTUBE_CLIENT_SECRET`` env var to override the default path.
    """
    _run(
        _handle_upload_youtube,
        video_path=video_path,
        title=title,
        description=description,
        tags=[t.strip() for t in tags.split(",") if t.strip()],
        privacy=privacy.value,
        oauth_file=oauth_file,
    )


@app.command()
def pipeline(
    band: Annotated[str, typer.Argument(help="Band name whose lyrics are the style source")],
    topic: Annotated[
        str, typer.Option("--topic", envvar="APEXMUSIC_PIPELINE_TOPIC", help="Theme for the generated song")
    ] = "dark metal journey",
    style: Annotated[
        str, typer.Option("--style", envvar="APEXMUSIC_PIPELINE_STYLE", help="Suno style tags")
    ] = "dark metal, aggressive, atmospheric",
    output_dir: Annotated[
        str, typer.Option("--output-dir", "-o", envvar="APEXMUSIC_PIPELINE_OUTPUT_DIR", help="Base output directory")
    ] = "output",
    privacy: Annotated[
        _Privacy, typer.Option("--privacy", envvar="APEXMUSIC_YOUTUBE_PRIVACY", help="YouTube privacy setting")
    ] = _Privacy.PUBLIC,
    lyrics_dir: Annotated[
        str, typer.Option("--lyrics-dir", help="Directory with indexed lyrics")
    ] = DEFAULT_SAMPLE_LYRICS_DIR,
    language: Annotated[
        str,
        typer.Option(
            "--language", envvar="APEXMUSIC_PIPELINE_LANGUAGE", help="Language of the song, for the video plan"
        ),
    ] = "english",
    render_mode: Annotated[
        _RenderMode,
        typer.Option(
            "--render-mode",
            envvar="APEXMUSIC_RENDER_MODE",
            help="video = moving clips; stills = one picture per scene (much faster)",
        ),
    ] = _RenderMode.VIDEO,
    skip_download: Annotated[bool, typer.Option("--skip-download", help="Skip lyrics download")] = False,
    skip_render: Annotated[
        bool, typer.Option("--skip-render", help="Stop after the video plan; nothing is uploaded")
    ] = False,
    skip_upload: Annotated[bool, typer.Option("--skip-upload", help="Skip YouTube upload")] = False,
) -> None:
    """Run the complete pipeline: lyrics → music → video plan → video → YouTube.

    The song is published as "<Topic> - Apex Music Machine"; the band is only the source of the style.
    The global --provider and --model select the LLM, not the image or video model.

    Environment variables consumed:
    ``GENIUS_API_KEY``, ``SUNO_API_URL``, ``YOUTUBE_CLIENT_SECRET``, ``APEXMUSIC_VIDEO_MODEL``,
    ``LLMROUTER_IMAGE_PROVIDER``, ``OLLAMA_MODEL``, ``OLLAMA_SERVER``, ``OLLAMA_EMBED_MODEL``.
    """
    _run(
        _handle_pipeline,
        band=band,
        topic=topic,
        style=style,
        output_dir=output_dir,
        privacy=privacy.value,
        lyrics_dir=lyrics_dir,
        language=language,
        render_mode=render_mode.value,
        skip_download=skip_download,
        skip_render=skip_render,
        skip_upload=skip_upload,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point registered in pyproject.toml."""
    for stream in (sys.stdout, sys.stderr):
        # redirected output uses the old code page on Windows, which has no arrows and few alphabets; so does NUL,
        # which calls itself a terminal (None keeps the encoding: a real one has its own)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding=None if stream.isatty() else "utf-8", errors="replace")
    app()


if __name__ == "__main__":
    main()

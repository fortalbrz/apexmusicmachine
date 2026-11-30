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
import re
import warnings
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import typer

from apexmusic.constants import DEFAULT_OUTPUT_LYRICS_DIR, DEFAULT_SAMPLE_LYRICS_DIR, DEFAULT_VECTORDB_DIR

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
__all__ = ["app", "main"]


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

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _safe_filename(title: str | None, default: str = "sample", max_length: int = 100) -> str:
    """Turn an arbitrary (LLM-generated) title into a safe file name stem.

    Removes characters that are illegal on Windows, collapses whitespace to
    underscores, strips trailing dots/underscores, caps the length, and avoids
    reserved device names (``CON``, ``NUL``, ...).

    Args:
        title: Raw title; may be empty or ``None`` when generation failed.
        default: Name used when nothing usable remains.
        max_length: Maximum length of the returned stem.

    Returns:
        A non-empty file name stem without an extension added.
    """
    cleaned = _INVALID_FILENAME_CHARS.sub("", title or "")
    cleaned = re.sub(r"\s+", "_", cleaned.strip())[:max_length].rstrip("._")
    if not cleaned:
        return default
    if cleaned.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES:
        return f"_{cleaned}"
    return cleaned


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
                "antigravity | codex | ollama | llamacpp. Not set = auto-detect the first available, in that order."
            ),
        ),
    ] = "",
    model: Annotated[str, typer.Option("--model", help="Model for the provider (default: provider default)")] = "",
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
# Internal helpers
# ---------------------------------------------------------------------------


def _get_llm(provider: str = "", model: str = ""):
    """Instantiate the configured LLM chat backend (auto-detected when no provider is set)."""
    from apexmusic.llm.chat import create_llm

    return create_llm(provider or _state.provider, model or _state.model)


class _PipelineError(Exception):
    """Raised when a pipeline step returns a non-zero exit code."""


def _pipeline_step(code: int, step: str) -> None:
    """Assert a pipeline step succeeded; raise ``_PipelineError`` otherwise."""
    if code != 0:
        raise _PipelineError(f"Step '{step}' failed with exit code {code}")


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


def _chat_loop(chat, system_prompt: str) -> int:
    """Run the interactive chat loop until the user exits.

    Args:
        chat: Active AbstractChat instance.
        system_prompt: Current system prompt (may be empty).

    Returns:
        Exit code (always 0 — errors are logged and the loop continues).
    """
    while True:
        try:
            user_input = typer.prompt("\nYou").strip()
            if not user_input:
                continue
            result = _process_chat_cmd(user_input, chat, system_prompt)
            if result is False:
                return 0
            if result is True:
                continue
            typer.echo("\nAssistant: ", nl=False)
            for token in chat.chat_stream(user_input):
                typer.echo(token, nl=False)
            typer.echo("\n")
        except KeyboardInterrupt:
            logger.warning("Interrupted — type 'quit' to exit.")
            continue
        except Exception:
            logger.exception("Chat error")
            continue


def _find_latest_video(base: Path) -> Path | None:
    """Search common output locations for the most-recently modified .mp4."""
    for d in (Path("c:/temp"), base):
        candidates = sorted(d.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if candidates:
            return candidates[-1]
    return None


def _require_mp3(music_dir: Path) -> Path:
    """Return the newest MP3 in *music_dir* or raise ``_PipelineError``."""
    files = sorted(music_dir.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise _PipelineError(f"No MP3 files found in {music_dir}")
    return files[-1]


def _require_video(base: Path) -> Path:
    """Return the newest .mp4 near *base* or raise ``_PipelineError``."""
    video = _find_latest_video(base)
    if video is None:
        raise _PipelineError("No .mp4 file found after video generation")
    return video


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
        chat: AbstractChat = _get_llm(provider, model)
    except LLMError as exc:
        # a plain error line (no traceback) is the right CLI output for a configuration problem
        logger.error("%s - run 'apexmusic providers' to see what is available.", exc)  # noqa: TRY400
        return 1

    name = chat.provider.value
    typer.echo(f"Verifying connection to {name} ({chat.model or 'default model'})…")
    if not chat.verify_connection():
        logger.error("Cannot connect to %s.", name)
        if name == "ollama":
            typer.echo("Run: ollama serve")
            typer.echo(f"Then: ollama pull {chat.model}")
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
        as_json: Emit machine-readable JSON instead of a table.
        embeddings: Show only the embedding providers (the default shows chat and embeddings).

    Returns:
        Exit code (0 when at least one provider of the shown kind is available, 1 otherwise).
    """
    from pyllmrouter import probe_embedders, probe_providers

    chat = [] if embeddings else probe_providers()
    embed = probe_embedders()
    if as_json:
        typer.echo(json.dumps([s.to_dict() for s in (embed if embeddings else chat)], indent=2))
    else:
        if not embeddings:
            _print_provider_table("LLM providers (auto-detection picks the first available, top to bottom):", chat)
        _print_provider_table(
            "Embedding providers (lyric RAG; auto-detection picks the first available, top to bottom):", embed
        )
    return 0 if any(s.available for s in (embed if embeddings else chat)) else 1


def _handle_video(
    filename: str,
    lyrics_file: str = "",
    provider: str = "",
    model: str = "",
    verbose: bool = False,
) -> int:
    """Generate a music video plan from a song-info JSON file.

    Args:
        filename: Path to the song info JSON.
        lyrics_file: Optional path to a plain-text lyrics file.
        provider: LLM provider override.
        model: LLM model override.
        verbose: Print extra status messages.

    Returns:
        Exit code.
    """
    from apexmusic.llm.chat import AbstractChat
    from apexmusic.processing.video import MusicVideoGenerator

    def _parse_mmss(s: str) -> timedelta:
        minutes, seconds = map(float, s.split(":"))
        return timedelta(minutes=minutes, seconds=seconds)

    if verbose:
        typer.echo(f"Loading song info from: {filename}")

    try:
        with Path(filename).open(encoding="utf-8") as fh:
            song_info = json.load(fh)
    except FileNotFoundError:
        logger.exception("File not found: %s", filename)
        return 1
    except json.JSONDecodeError:
        logger.exception("Invalid JSON in: %s", filename)
        return 1

    llm: AbstractChat = _get_llm(provider, model)
    engine = MusicVideoGenerator(llm_service=llm, artist_name="Apex Music Machine")

    lyrics: str = song_info.get("lyrics", "")
    if lyrics_file:
        try:
            lyrics = Path(lyrics_file).read_text(encoding="utf-8")
        except OSError:
            logger.exception("Cannot read lyrics file: %s", lyrics_file)
            return 1

    if isinstance(lyrics, list):
        lyrics = "\n".join(lyrics)

    engine.run(
        song_info.get("clip_description", ""),
        song_title=song_info.get("song_title", "untitled"),
        lyrics=lyrics,
        duration=_parse_mmss(song_info.get("duration", "4:00")),
        prompt=song_info.get("prompt", ""),
        language=song_info.get("language", "portuguese"),
    )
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


def _handle_test(verbose: bool = False) -> int:
    """Run system health checks for the GPU and the LLM providers.

    Args:
        verbose: Print extra status messages.

    Returns:
        Exit code (always 0 — individual failures are logged, not fatal).
    """
    if verbose:
        typer.echo("Apex Music Machine — System Test")

    try:
        import cupy as cp  # type: ignore[import-untyped]
        import numpy as np

        result = cp.asnumpy(cp.sum(cp.asarray(np.arange(10))))
        assert result == 45, f"Unexpected GPU result: {result}"  # noqa: S101
        logger.info("GPU verification passed!")
    except Exception:
        logger.exception("GPU verification failed")

    try:
        from pyllmrouter import probe_providers

        statuses = probe_providers()
        for status in statuses:
            logger.info(
                "LLM provider %-20s %s: %s", status.provider.value, "OK" if status.available else "--", status.detail
            )
        if not any(status.available for status in statuses):
            logger.error("No LLM provider available — run: apexmusic providers")
        from pyllmrouter import probe_embedders

        embedders = probe_embedders()
        for status in embedders:
            mark = "OK" if status.available else "--"
            logger.info("Embedding provider %-17s %s: %s", status.provider.value, mark, status.detail)
        if not any(status.available for status in embedders):
            logger.error("No embedding provider available (lyric RAG) — run: apexmusic providers --embeddings")
    except Exception:
        logger.exception("LLM provider check failed")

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
        logger.error("No lyrics indexed. Run 'download-lyrics' first.")
        return 1
    if indexed:
        typer.echo(f"Indexed {indexed} new song(s) ({total} total chunks).")

    typer.echo(f"Generating lyrics about: {topic}")
    try:
        lyrics = engine.generate(topic=topic, model=model, backend=backend)
    except RuntimeError:
        logger.exception("Lyric generation failed.")
        return 1

    if output_file:
        Path(output_file).write_text(lyrics, encoding="utf-8")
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
        Exit code.
    """
    from apexmusic.processing.inference import LyricInferenceEngine
    from apexmusic.processing.translation import LyricsTranslationService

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
        logger.error("No lyrics indexed. Run 'download-lyrics' first.")
        return 1
    if indexed:
        typer.echo(f"Indexed {indexed} new song(s) ({total} total chunks).")

    typer.echo(f"Generating lyrics about: {topic}")
    try:
        lyrics = engine.generate(topic=topic, model=model, backend=backend)
    except RuntimeError:
        logger.exception("Lyric generation failed.")
        return 1

    translator = LyricsTranslationService(backend=backend, model=model)

    typer.echo("translating lyrics")
    try:
        data = translator.process(lyrics=lyrics)
    except RuntimeError:
        logger.exception("Lyric translation failed.")
        return 1

    typer.echo("encoding json data")
    json_data = json.dumps(data, indent=4, ensure_ascii=False)

    if output_path:
        filepath = Path(output_path) / f"{_safe_filename(data.get('title'))}.json"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(json_data, encoding="utf-8")
        typer.echo(f"Lyrics data saved to {filepath}")
    else:
        typer.echo("\n" + json_data)
    return 0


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
            gateway.stop()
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
    from apexmusic.processing.suno import SunoClient

    url = api_url or os.environ.get("SUNO_API_URL", "http://localhost:3000")
    client = SunoClient(api_url=url)

    lyrics: str | None = None
    if lyrics_file:
        try:
            lyrics = Path(lyrics_file).read_text(encoding="utf-8")
        except OSError:
            logger.exception("Cannot read lyrics file: %s", lyrics_file)
            return 1

    typer.echo(f"Generating music: '{title}'…")
    files = client.generate(
        prompt=prompt,
        lyrics=lyrics,
        title=title,
        style=style,
        output_dir=output_dir,
    )
    if not files:
        logger.error("Music generation failed or timed out.")
        return 1
    for fp in files:
        typer.echo(f"Generated: {fp}")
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
        logger.error("YouTube upload failed.")
        return 1
    typer.echo(f"Published: https://youtu.be/{video_id}")
    return 0


def _handle_cartoonize(input_path: str, output_path: str, optical_flow: bool = True):
    """Convets a video to a cartoon.

    Args:
        input_path (str): Local path to the video file.
        output_path (str): Local path to the cartoonized video file.
        optical_flow (bool, optional): True to use temporal_stabilization. Defaults to True.

    Returns:
        Exit code.
    """
    from apexmusic.processing.cartoonizer import CartoonizerPipeline, PipelineConfig

    typer.echo(f"Cartoonizing '{input_path}'…")
    config = PipelineConfig(input_path=input_path, output_path=output_path, use_temporal_stabilization=optical_flow)
    CartoonizerPipeline(config).execute()
    typer.echo(f"Finished '{output_path}'…")
    return 0


def _handle_pipeline(
    band: str,
    topic: str,
    style: str,
    output_dir: str,
    privacy: str,
    lyrics_dir: str,
    skip_download: bool,
    skip_upload: bool,
) -> int:
    """Execute the full music-machine pipeline end-to-end.

    Steps: download lyrics → infer new lyrics → generate music → generate
    video → upload to YouTube.

    Args:
        band: Band name used as lyrics source.
        topic: Theme for the generated song.
        style: Suno style tags (comma-separated).
        output_dir: Base directory for all artefacts.
        privacy: YouTube privacy setting.
        lyrics_dir: Directory holding indexed lyric ``.md`` files.
        skip_download: Skip the lyrics-download step.
        skip_upload: Skip the YouTube-upload step.

    Returns:
        Exit code.
    """
    base = Path(output_dir)
    music_dir = base / "music"
    db_path = base / ".chromadb"
    lyrics_file = base / "generated_lyrics.txt"
    song_info_file = base / "song_info.json"

    for d in (base, music_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        if not skip_download:
            typer.echo(f"\n[1/5] Downloading lyrics for '{band}'…")
            try:
                _pipeline_step(
                    _handle_download_lyrics(band=band, output_dir=lyrics_dir, delay=1.5),
                    "download-lyrics",
                )
            except _PipelineError as exc:
                logger.warning("%s — continuing with existing files.", exc)

        typer.echo(f"\n[2/5] Generating lyrics about '{topic}'…")
        _pipeline_step(
            _handle_infer_lyrics(
                topic=topic,
                lyrics_dir=lyrics_dir,
                db_path=str(db_path),
                model=_state.model or None,
                reindex=False,
                output_file=str(lyrics_file),
                backend=_state.provider or None,
                embedding_provider=_state.embedding_provider or None,
                embedding_model=_state.embedding_model or None,
            ),
            "infer-lyrics",
        )
        generated_lyrics = lyrics_file.read_text(encoding="utf-8")
        song_title = f"{band} - {topic.title()}"

        typer.echo("\n[3/5] Generating music track via Suno…")
        _pipeline_step(
            _handle_generate_music(
                prompt=f"{style} — {topic}",
                lyrics_file=str(lyrics_file),
                title=song_title,
                style=style,
                output_dir=str(music_dir),
                api_url="",
            ),
            "generate-music",
        )
        audio_file = _require_mp3(music_dir)

        typer.echo("\n[4/5] Generating music video…")
        song_info = {
            "song_title": song_title,
            "lyrics": generated_lyrics,
            "clip_description": f"A music video for '{song_title}' — {style}.",
            "duration": "4:00",
            "prompt": style,
            "language": "english",
            "audio_file": str(audio_file),
        }
        song_info_file.write_text(json.dumps(song_info, indent=2), encoding="utf-8")
        _pipeline_step(
            _handle_video(
                filename=str(song_info_file),
                lyrics_file=str(lyrics_file),
                provider=_state.provider,
                model=_state.model,
                verbose=_state.verbose,
            ),
            "video",
        )
        video_file = _require_video(base)

        if not skip_upload:
            typer.echo(f"\n[5/5] Uploading to YouTube (privacy={privacy})…")
            client_secret = os.environ.get("YOUTUBE_CLIENT_SECRET", "client_secret.json")
            tag_list = [band, "AI music", "generated"] + [s.strip() for s in style.split(",") if s.strip()]
            _pipeline_step(
                _handle_upload_youtube(
                    video_path=str(video_file),
                    title=song_title,
                    description=(f"Generated by Apex Music Machine\nBand: {band}\nStyle: {style}\nTheme: {topic}"),
                    tags=tag_list,
                    privacy=privacy,
                    oauth_file=client_secret,
                ),
                "upload-youtube",
            )
    except _PipelineError:
        logger.exception("Pipeline failed")
        return 1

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
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output")] = False,
    embeddings: Annotated[
        bool, typer.Option("--embeddings", help="Show only the embedding providers (lyric RAG)")
    ] = False,
) -> None:
    """Show which LLM and embedding providers are available (see --provider / --embedding-provider)."""
    raise typer.Exit(code=_handle_providers(as_json=as_json, embeddings=embeddings))


@app.command()
def chat() -> None:
    """Interactive chat with the AI assistant."""
    raise typer.Exit(
        code=_handle_chat(
            provider=_state.provider,
            model=_state.model,
            verbose=_state.verbose,
        )
    )


@app.command()
def video(
    info: Annotated[str, typer.Option("--info", help="Song info JSON file")] = "",
    lyrics: Annotated[str, typer.Option("--lyrics", help="Plain-text lyrics file (optional)")] = "",
    music_file: Annotated[str, typer.Option("-f", "--file", help="Music file path")] = "",
) -> None:
    """Create a music video plan from a song-info JSON file."""
    target = info or music_file
    if not target:
        logger.error("Provide --info <song.json> or -f <music_file>.")
        raise typer.Exit(1)
    raise typer.Exit(
        code=_handle_video(
            filename=target,
            lyrics_file=lyrics,
            provider=_state.provider,
            model=_state.model,
            verbose=_state.verbose,
        )
    )


@app.command()
def bots(
    urls_file: Annotated[str, typer.Option("--urls-file", "-u", help="Override path to URL list")] = "",
) -> None:
    """Run browser bots to visit music streaming URLs."""
    raise typer.Exit(code=_handle_bots(verbose=_state.verbose, urls_file=urls_file))


@app.command()
def test() -> None:
    """Run system health checks (GPU, LLM providers)."""
    raise typer.Exit(code=_handle_test(verbose=_state.verbose))


@app.command("download-lyrics")
def download_lyrics_cmd(
    band: Annotated[str, typer.Argument(help="Band or artist name")],
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Output directory")] = DEFAULT_SAMPLE_LYRICS_DIR,
    delay: Annotated[float, typer.Option("--delay", help="Seconds between HTTP requests")] = 1.5,
) -> None:
    """Download all lyrics for a band and save as markdown files.

    Uses Genius API (``GENIUS_API_KEY`` env) or falls back to AZLyrics.
    """
    if output_dir in {"", None}:
        output_dir = DEFAULT_SAMPLE_LYRICS_DIR
    raise typer.Exit(code=_handle_download_lyrics(band=band, output_dir=output_dir, delay=delay))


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
    output: Annotated[str, typer.Option("--output", "-o", help="Save generated lyrics to this file")] = "",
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
        output = DEFAULT_OUTPUT_LYRICS_DIR + "sample.txt"

    raise typer.Exit(
        code=_handle_infer_lyrics(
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

    raise typer.Exit(
        code=_handle_new_lyrics_data(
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
    )


@app.command("suno-gateway")
def suno_gateway_cmd(
    action: Annotated[str, typer.Argument(help="start | stop | status")] = "start",
    port: Annotated[int, typer.Option("--port", help="Host port for the gateway")] = 3000,
) -> None:
    """Manage the Suno AI music-generation Docker gateway.

    Requires Docker and the ``SUNO_COOKIE`` environment variable.
    """
    raise typer.Exit(code=_handle_suno_gateway(action=action, port=port))


@app.command("generate-music")
def generate_music_cmd(
    prompt: Annotated[str, typer.Argument(help="Music style / description prompt")],
    lyrics_file: Annotated[str, typer.Option("--lyrics-file", "-l", help="Lyrics file to embed")] = "",
    title: Annotated[str, typer.Option("--title", "-t", help="Song title")] = "Generated Song",
    style: Annotated[str, typer.Option("--style", "-s", help="Suno style tags (comma-separated)")] = "",
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Directory for MP3 files")] = "output/music",
    api_url: Annotated[str, typer.Option("--api-url", help="Suno gateway URL override")] = "",
) -> None:
    """Generate a music track via the Suno Docker gateway.

    Start the gateway first with: ``apexmusic suno-gateway start``
    """
    raise typer.Exit(
        code=_handle_generate_music(
            prompt=prompt,
            lyrics_file=lyrics_file,
            title=title,
            style=style,
            output_dir=output_dir,
            api_url=api_url,
        )
    )


@app.command("cartoon")
def cartoonize_video_cmd(
    input_file: Annotated[str, typer.Option("--input", "-i", help="Input video")] = "",
    output_file: Annotated[str, typer.Option("--output", "-o", help="Output video")] = "",
    optical_flow: Annotated[bool, typer.Option("--optical_flow", help="Use optical flow")] = False,
) -> None:
    """Converts a video to cartoon."""
    raise typer.Exit(
        code=_handle_cartoonize(
            input_path=input_file,
            output_path=output_file,
            optical_flow=optical_flow,
        )
    )


@app.command("upload-youtube")
def upload_youtube_cmd(
    video_path: Annotated[str, typer.Argument(help="Path to the video file")],
    title: Annotated[str, typer.Option("--title", "-t", help="Video title (defaults to filename)")] = "",
    description: Annotated[str, typer.Option("--description", "-d", help="Video description")] = "",
    tags: Annotated[str, typer.Option("--tags", help="Comma-separated keyword tags")] = "",
    privacy: Annotated[str, typer.Option("--privacy", help="public | unlisted | private")] = "public",
    oauth_file: Annotated[
        str,
        typer.Option("--oauth-file", help="Path to OAuth client secret JSON"),
    ] = "client_secret.json",
) -> None:
    """Upload a generated video to YouTube.

    OAuth credentials are cached after the first browser-based consent flow.
    Set ``YOUTUBE_CLIENT_SECRET`` env var to override the default path.
    """
    raise typer.Exit(
        code=_handle_upload_youtube(
            video_path=video_path,
            title=title,
            description=description,
            tags=[t.strip() for t in tags.split(",") if t.strip()],
            privacy=privacy,
            oauth_file=oauth_file,
        )
    )


@app.command()
def pipeline(
    band: Annotated[str, typer.Argument(help="Band name whose lyrics are the style source")],
    topic: Annotated[str, typer.Option("--topic", help="Theme for the generated song")] = "dark metal journey",
    style: Annotated[str, typer.Option("--style", help="Suno style tags")] = "dark metal, aggressive, atmospheric",
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="Base output directory")] = "output",
    privacy: Annotated[str, typer.Option("--privacy", help="YouTube privacy setting")] = "public",
    lyrics_dir: Annotated[str, typer.Option("--lyrics-dir", help="Directory with indexed lyrics")] = "lyrics",
    skip_download: Annotated[bool, typer.Option("--skip-download", help="Skip lyrics download")] = False,
    skip_upload: Annotated[bool, typer.Option("--skip-upload", help="Skip YouTube upload")] = False,
) -> None:
    """Run the complete pipeline: lyrics → music → video → YouTube.

    Environment variables consumed:
    ``GENIUS_API_KEY``, ``SUNO_COOKIE``, ``SUNO_API_URL``,
    ``YOUTUBE_CLIENT_SECRET``, ``OLLAMA_MODEL``, ``OLLAMA_SERVER``,
    ``OLLAMA_EMBED_MODEL``.
    """
    raise typer.Exit(
        code=_handle_pipeline(
            band=band,
            topic=topic,
            style=style,
            output_dir=output_dir,
            privacy=privacy,
            lyrics_dir=lyrics_dir,
            skip_download=skip_download,
            skip_upload=skip_upload,
        )
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point registered in pyproject.toml."""
    app()


if __name__ == "__main__":
    main()

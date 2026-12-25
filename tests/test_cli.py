"""Tests of the command line: every command is run through Typer with the services behind it replaced."""

import inspect
import json
import logging
import os
import re
import shutil
import subprocess  # noqa: S404
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, create_autospec, patch

import pytest
import requests
import typer
from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import HttpError
from PIL import Image
from pyllmrouter import LLMError
from typer.testing import CliRunner, Result

from apexmusic import __main__ as cli, media
from apexmusic.llm.image import DEFAULT_IMAGE_MODEL, ImageGenerator, VideoGenerator
from apexmusic.processing.inference import LyricInferenceEngine
from apexmusic.processing.render import MusicVideoRenderer, RenderReport
from apexmusic.processing.suno import SunoClient, SunoGateway
from apexmusic.processing.video import MusicVideoGenerator
from apexmusic.processing.youtube import YouTubeUploader

pytestmark = pytest.mark.usefixtures("_isolated")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
LYRICS = "[Verse]\nla la la"


def run(*args: object, stdin: str | None = None) -> Result:
    """Run the command line; programming errors are raised, not hidden in the result."""
    result = CliRunner().invoke(cli.app, [str(arg) for arg in args], input=stdin)
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result


def errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Messages logged as errors."""
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]


def tone(path: Path, seconds: float = 2.0) -> Path:
    """Write a real audio file."""
    media.run_ffmpeg(["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)])
    return path


def plan_data(count: int = 2, **metadata: object) -> dict:
    """Build a small music video plan."""
    return {
        "metadata": {"duration": float(count), **metadata},
        "scenes": [
            {"timing": {"start": i, "end": i + 1, "duration": 1}, "description": f"d{i}", "kling_prompt": f"p{i}"}
            for i in range(count)
        ],
        "social": {"video_title": "LLM title", "video_description": "A <dark> clip."},
    }


@pytest.fixture
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep the global options of one test from the next one, and all of them out of the real output folder."""
    monkeypatch.setattr(cli, "_state", cli._State())
    folder = tmp_path_factory.mktemp("output")
    monkeypatch.setattr(cli, "DEFAULT_OUTPUT_DIR", str(folder))
    monkeypatch.setattr(cli, "DEFAULT_OUTPUT_LYRICS_DIR", str(folder / "lyrics"))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

EXPECTED = [
    LLMError("no provider"),
    media.MediaError("ffmpeg failed"),
    FileNotFoundError(2, "No such file", "x.json"),
    ValueError("bad setting"),
    ImportError("No module named 'cupy'"),
    requests.ConnectionError("refused"),
    GoogleAuthError("login"),
]


@pytest.mark.parametrize("error", EXPECTED, ids=lambda e: type(e).__name__)
def test_expected_failures_are_one_line(error: Exception, caplog: pytest.LogCaptureFixture) -> None:
    with patch.object(cli, "_handle_suno_gateway", side_effect=error):
        assert run("suno-gateway", "status").exit_code == 1
    assert errors(caplog) == [str(error)]
    assert caplog.records[-1].exc_info in {None, False}


def test_verbose_adds_the_traceback(caplog: pytest.LogCaptureFixture) -> None:
    with patch.object(cli, "_handle_suno_gateway", side_effect=OSError("boom")):
        assert run("--verbose", "suno-gateway", "status").exit_code == 1
    assert "Traceback" in caplog.text


def test_google_errors_do_not_show_the_upload_address(caplog: pytest.LogCaptureFixture) -> None:
    response: Any = SimpleNamespace(status=403, reason="quota exceeded")
    error = HttpError(response, b"{}", uri="https://upload.example/secret-session")
    with patch.object(cli, "_handle_upload_youtube", side_effect=error):
        assert run("upload-youtube", "a.mp4").exit_code == 1
    assert "403" in caplog.text
    assert "quota exceeded" in caplog.text
    assert "secret-session" not in caplog.text


def test_error_without_text_shows_its_type(caplog: pytest.LogCaptureFixture) -> None:
    with patch.object(cli, "_handle_suno_gateway", side_effect=TimeoutError()):
        run("suno-gateway", "status")
    assert errors(caplog) == ["TimeoutError"]


def test_programming_errors_keep_their_traceback() -> None:
    with patch.object(cli, "_handle_suno_gateway", side_effect=KeyError("bug")), pytest.raises(KeyError):
        run("suno-gateway", "status")


@pytest.mark.parametrize(("signal", "code"), [(typer.Exit(3), 3), (typer.Abort(), 1)])
def test_exit_requests_are_not_errors(signal: Exception, code: int, caplog: pytest.LogCaptureFixture) -> None:
    with patch.object(cli, "_handle_suno_gateway", side_effect=signal):
        assert run("suno-gateway", "status").exit_code == code
    assert errors(caplog) == []


@pytest.mark.parametrize("command", [["--help"], ["pipeline", "--help"]])
def test_redirected_output_of_a_legacy_code_page(command: list[str]) -> None:
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    code = "from apexmusic.__main__ import main; main()"
    result = subprocess.run([sys.executable, "-c", code, *command], capture_output=True, env=env, check=False)  # noqa: S603
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert "\u2192" in result.stdout.decode("utf-8")


def test_discarded_output_of_a_legacy_code_page() -> None:
    """NUL calls itself a terminal on Windows."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    command = [sys.executable, "-c", "from apexmusic.__main__ import main; main()", "pipeline", "--help"]
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, check=False)  # noqa: S603
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# Chat, providers, health check
# ---------------------------------------------------------------------------


def fake_chat(*replies: object, model: str = "m1") -> MagicMock:
    """Build a chat whose replies are texts or exceptions."""
    chat = MagicMock()
    chat.provider.value = "ollama"
    chat.model = model
    chat.verify_connection.return_value = True

    def stream(_text: str) -> Iterator[str]:
        reply = next(answers)
        if isinstance(reply, BaseException):
            raise reply
        yield str(reply)

    answers = iter(replies)
    chat.chat_stream.side_effect = stream
    return chat


def test_chat_ends_with_the_input(caplog: pytest.LogCaptureFixture) -> None:
    chat = fake_chat("hi there")
    with patch("apexmusic.llm.chat.create_llm", return_value=chat) as create:
        result = run("chat", stdin="be nice\nhello\n")
    assert result.exit_code == 0
    assert "hi there" in result.output
    assert "Goodbye!" in result.output
    assert errors(caplog) == []
    assert create.call_args.kwargs == {"web_search": None}  # the user's own setting applies to a conversation


def test_chat_continues_after_a_failed_or_interrupted_answer(caplog: pytest.LogCaptureFixture) -> None:
    chat = fake_chat(LLMError("busy"), KeyboardInterrupt(), "third")
    with patch("apexmusic.llm.chat.create_llm", return_value=chat):
        result = run("chat", stdin="\none\ntwo\nthree\nquit\n")
    assert result.exit_code == 0
    assert "third" in result.output
    assert errors(caplog) == ["busy"]
    assert "Traceback" not in caplog.text


def test_chat_with_a_router_has_no_model_name(caplog: pytest.LogCaptureFixture) -> None:
    chat = fake_chat(model="")
    chat.verify_connection.return_value = False
    with patch("apexmusic.llm.chat.create_llm", return_value=chat):
        result = run("chat")
    assert result.exit_code == 1
    assert "default model of ollama" in result.output
    assert "ollama pull <model>" in result.output
    assert errors(caplog) == ["Cannot connect to ollama."]


def test_providers_json_lists_only_what_it_shows() -> None:
    status = MagicMock(available=True)
    status.to_dict.return_value = {"provider": "x"}
    with patch("pyllmrouter.probe_providers", return_value=[status]), patch("pyllmrouter.probe_embedders") as embedders:
        result = run("providers", "--json")
    assert json.loads(result.output) == [{"provider": "x"}]
    embedders.assert_not_called()


def test_health_check_reports_without_cuda(caplog: pytest.LogCaptureFixture) -> None:
    status = MagicMock(available=True, detail="ready")
    status.provider.value = "claude"
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("pyllmrouter.probe_providers", return_value=[status]),
        patch("pyllmrouter.probe_embedders", side_effect=RuntimeError("probe failed")),
    ):
        result = run("test")
    assert result.exit_code == 0
    assert "no CUDA GPU" in result.output
    assert "FFmpeg" in result.output
    assert "claude" in result.output
    assert "Traceback" not in caplog.text
    assert any("probe failed" in message for message in errors(caplog))


# ---------------------------------------------------------------------------
# Lyrics
# ---------------------------------------------------------------------------


@pytest.fixture
def engine() -> Iterator[MagicMock]:
    """Replace the lyric engine by one that always writes the same text."""
    with patch("apexmusic.processing.inference.LyricInferenceEngine", autospec=True) as cls:
        cls.return_value._collection = MagicMock()
        cls.return_value._collection.count.return_value = 3
        cls.return_value.index_lyrics.return_value = 1
        cls.return_value.generate.return_value = LYRICS
        yield cls


@pytest.mark.parametrize("command", ["infer-lyrics", "lyrics"])
@pytest.mark.parametrize("stage", ["constructor", "index_lyrics", "generate"])
def test_lyric_failures_are_reported(
    engine: MagicMock, command: str, stage: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    target = engine if stage == "constructor" else getattr(engine.return_value, stage)
    target.side_effect = LLMError("no embedding provider")
    assert run(command, "rain", "-o", tmp_path / "x").exit_code == 1
    assert errors(caplog) == ["no embedding provider"]
    assert "Traceback" not in caplog.text


@pytest.mark.parametrize("command", ["infer-lyrics", "lyrics"])
def test_empty_library(engine: MagicMock, command: str, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    engine.return_value._collection.count.return_value = 0
    assert run(command, "rain", "-o", tmp_path / "x").exit_code == 1
    assert "download-lyrics" in errors(caplog)[0]


@pytest.mark.usefixtures("engine")
def test_infer_lyrics_prints_or_creates_the_folder(tmp_path: Path) -> None:
    assert LYRICS in run("infer-lyrics", "rain").output
    target = tmp_path / "new" / "a.txt"
    assert run("infer-lyrics", "rain", "-o", target).exit_code == 0
    assert target.read_text(encoding="utf-8") == LYRICS


@pytest.mark.parametrize("command", ["infer-lyrics", "lyrics"])
def test_text_that_cannot_be_saved_is_printed(engine: MagicMock, command: str, tmp_path: Path) -> None:
    assert engine
    package = {"title": "T", "lyrics": LYRICS, "analysis": "a", "brief": "b", "translations": []}
    with (
        patch("apexmusic.processing.translation.LyricsTranslationService.process", return_value=package),
        patch.object(Path, "write_text", side_effect=PermissionError("locked")),
    ):
        result = run(command, "rain", "-o", tmp_path / "a")
    assert result.exit_code == 1
    assert "la la la" in result.output


@pytest.mark.usefixtures("engine")
class TestLyricsPackage:
    """The ``lyrics`` command, with a fake translator."""

    @staticmethod
    def _run(folder: Path, **fields: object) -> tuple[int, list[str]]:
        translation = {"language": "es", "title": "", "lyrics": "", "analysis": "", "brief": ""}
        package = {"title": "", "lyrics": LYRICS, "analysis": "", "brief": "", "translations": [translation]}
        with patch(
            "apexmusic.processing.translation.LyricsTranslationService.process", return_value={**package, **fields}
        ):
            code = run("lyrics", "Midnight rain", "-o", folder).exit_code
        return code, sorted(path.name for path in folder.iterdir())

    def test_nothing_but_the_lyrics(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        assert self._run(tmp_path) == (1, ["Midnight_rain.json"])
        assert json.loads((tmp_path / "Midnight_rain.json").read_text(encoding="utf-8"))["lyrics"] == LYRICS
        for name in ("title", "analysis", "brief", "translation es"):
            assert name in caplog.text

    def test_partly_empty(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        assert self._run(tmp_path, title="T", analysis="text") == (0, ["T.json"])
        assert "brief, translation es" in caplog.text
        assert "analysis" not in caplog.text

    def test_an_earlier_package_is_kept(self, tmp_path: Path) -> None:
        for _ in range(3):
            _code, names = self._run(tmp_path, title="T")
        assert names == ["T.json", "T_2.json", "T_3.json"]


# ---------------------------------------------------------------------------
# Suno and YouTube
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("stopped", "code"), [(True, 0), (False, 1)])
def test_gateway_stop_reports_what_happened(*, stopped: bool, code: int) -> None:
    with patch("apexmusic.processing.suno.SunoGateway", autospec=True) as gateway:
        gateway.return_value.stop.return_value = stopped
        result = run("suno-gateway", "stop")
    assert result.exit_code == code
    assert ("Gateway stopped." in result.output) == stopped


def test_gateway_status_asks_the_given_port() -> None:
    with patch.object(SunoGateway, "_is_ready", autospec=True, return_value=True) as ready:
        assert "http://localhost:3001" in run("suno-gateway", "status", "--port", "3001").output
    assert ready.call_args.args[0].api_url == "http://localhost:3001"


def test_unknown_gateway_action(caplog: pytest.LogCaptureFixture) -> None:
    assert run("suno-gateway", "restart").exit_code == 1
    assert "restart" in errors(caplog)[0]


def test_generate_music(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    text = tmp_path / "l.txt"
    text.write_text(LYRICS, encoding="utf-8-sig")
    with patch("apexmusic.processing.suno.SunoClient", autospec=True) as client:
        client.return_value.generate.return_value = [tmp_path / "a.mp3"]
        assert "a.mp3" in run("generate-music", "metal", "-l", text).output
        assert client.return_value.generate.call_args.kwargs["lyrics"] == LYRICS
        client.assert_called_once_with(api_url=None)  # the client knows SUNO_API_URL
        client.return_value.generate.return_value = []
        assert run("generate-music", "metal").exit_code == 1
        text.write_bytes(b"cora\xe7\xe3o")
        assert run("generate-music", "metal", "-l", text).exit_code == 1
    assert "UTF-8" in errors(caplog)[-1]


def test_upload_uses_the_environment_and_checks_privacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "C:/keys/mine.json")
    with patch("apexmusic.processing.youtube.YouTubeUploader", autospec=True) as uploader:
        uploader.return_value.upload.return_value = "abc"
        assert run("upload-youtube", "v.mp4", "--privacy", "pubic").exit_code == 2
        uploader.assert_not_called()
        result = run("upload-youtube", "v.mp4", "--privacy", "unlisted", "--tags", "a, b,")
    assert "https://youtu.be/abc" in result.output
    uploader.assert_called_once_with(client_secret_file="C:/keys/mine.json")
    sent = uploader.return_value.upload.call_args.kwargs
    assert (sent["privacy"], sent["tags"], sent["title"]) == ("unlisted", ["a", "b"], "v")


# ---------------------------------------------------------------------------
# Video plan
# ---------------------------------------------------------------------------


@pytest.fixture
def planner(tmp_path: Path) -> Iterator[MagicMock]:
    """Replace the LLM and the plan generator; ``planner.run`` receives the song."""
    generator = create_autospec(MusicVideoGenerator, instance=True)

    def save(_description: str, *, output_dir: str | Path | None = None, **song: Any) -> Path:
        path = Path(output_dir or tmp_path) / f"{cli._safe_filename(song['song_title'])}_music_video_plan.json"
        path.write_text(json.dumps(plan_data(audio_file=song["audio_file"])), encoding="utf-8")
        return path

    generator.run.side_effect = save
    with (
        patch("apexmusic.llm.chat.create_llm") as create,
        patch("apexmusic.processing.video.MusicVideoGenerator", return_value=generator),
    ):
        generator.create_llm = create
        yield generator


def song_file(folder: Path, content: object) -> Path:
    """Write a song info file."""
    path = folder / "song.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_video_from_song_info(planner: MagicMock, tmp_path: Path) -> None:
    song = {"song_title": "Rain", "lyrics": ["a", "b"], "duration": "1:02:03", "language": "German", "prompt": "rock"}
    result = run("video", "--info", song_file(tmp_path, song), "-o", tmp_path)
    assert result.exit_code == 0
    assert "Rain_music_video_plan.json" in result.output
    sent = planner.run.call_args.kwargs
    assert sent["duration"] == pytest.approx(3723)
    assert (sent["song_title"], sent["lyrics"], sent["language"]) == ("Rain", "a\nb", "German")
    assert sent["output_dir"] == str(tmp_path)


def test_video_reads_the_package_of_the_lyrics_command(planner: MagicMock, tmp_path: Path) -> None:
    path = song_file(tmp_path, {"title": "Broken Glass", "lyrics": LYRICS, "duration": None, "audio_file": None})
    path.write_text("\ufeff" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert run("video", "-f", path, "-o", tmp_path).exit_code == 0  # a .json is accepted as before
    sent = planner.run.call_args.kwargs
    assert sent["song_title"] == "Broken Glass"
    assert sent["duration"] == pytest.approx(240)
    assert sent["audio_file"] is None


@pytest.mark.parametrize(
    ("options", "song", "expected"),
    [
        (["--language", "French"], {"language": "German"}, "French"),
        ([], {"language": "German"}, "German"),
        (["--language", "French"], {}, "French"),
        ([], {}, None),
    ],
)
def test_video_language(
    planner: MagicMock, options: list[str], song: dict, expected: str | None, tmp_path: Path
) -> None:
    info = song_file(tmp_path, {"song_title": "T", "duration": 3, **song})
    assert run("video", "--info", info, "-o", tmp_path, *options).exit_code == 0
    assert planner.run.call_args.kwargs["language"] == expected  # None = the default of the planner


@pytest.mark.parametrize("duration", [3, pytest.param(None, marks=needs_ffmpeg)])
def test_relative_audio_of_the_song_info_is_found_from_any_folder(
    planner: MagicMock, duration: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    if duration:
        Path("s.mp3").write_bytes(b"x")
    else:
        tone(Path("s.mp3"))
    info = song_file(tmp_path, {"song_title": "T", "duration": duration, "audio_file": "s.mp3"})
    assert run("video", "--info", info, "-o", tmp_path).exit_code == 0
    assert planner.run.call_args.kwargs["audio_file"] == str((tmp_path / "s.mp3").resolve())


def test_video_without_a_title_warns(planner: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert run("video", "--info", song_file(tmp_path, {"lyrics": None}), "-o", tmp_path).exit_code == 0
    assert planner.run.call_args.kwargs["song_title"] == "untitled"
    assert not planner.run.call_args.kwargs["lyrics"]
    assert "untitled" in caplog.text


@needs_ffmpeg
def test_video_from_a_music_file(planner: MagicMock, tmp_path: Path) -> None:
    song = tone(tmp_path / "Midnight_rain.mp3", 3)
    words = tmp_path / "l.txt"
    words.write_text("words", encoding="utf-8")
    assert run("video", "-f", song, "--lyrics", words, "-o", tmp_path).exit_code == 0
    sent = planner.run.call_args.kwargs
    assert sent["duration"] == pytest.approx(3, abs=0.1)
    assert (sent["song_title"], sent["lyrics"], Path(sent["audio_file"])) == ("Midnight rain", "words", song)


@needs_ffmpeg
def test_the_music_file_decides_the_duration(planner: MagicMock, tmp_path: Path) -> None:
    song = tone(tmp_path / "a.mp3", 3)
    info = song_file(tmp_path, {"song_title": "T", "duration": "9:00", "audio_file": "old.mp3"})
    assert run("video", "--info", info, "-f", song, "-o", tmp_path).exit_code == 0
    sent = planner.run.call_args.kwargs
    assert (round(sent["duration"]), Path(sent["audio_file"]), sent["song_title"]) == (3, song, "T")
    info = song_file(tmp_path, {"song_title": "T", "audio_file": str(song)})
    assert run("video", "--info", info, "-o", tmp_path).exit_code == 0
    assert planner.run.call_args.kwargs["duration"] == pytest.approx(3, abs=0.1)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"[]", "JSON object"),
        (b"\xff\xfb\x90\x00", "not a JSON text file"),
        (b"{nope", "not a JSON text file"),
        (b'{"duration": "4m18s"}', "invalid duration"),
        (b'{"duration": 0}', "invalid duration"),
        (b'{"duration": [4, 18]}', "invalid duration"),
        (b'{"lyrics": {"a": 1}}', "lyrics"),
        (None, "song.json"),
    ],
)
def test_unusable_song_info_costs_nothing(
    planner: MagicMock, content: bytes | None, message: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "song.json"
    if content is not None:
        path.write_bytes(content)
    assert run("video", "--info", path).exit_code == 1
    assert len(errors(caplog)) == 1
    assert message in errors(caplog)[0]
    planner.create_llm.assert_not_called()


@needs_ffmpeg
def test_unusable_music_file(planner: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    song = tmp_path / "a.mp3"
    assert run("video", "-f", song).exit_code == 1
    song.write_text("not music", encoding="utf-8")
    assert run("video", "-f", song).exit_code == 1
    assert len(errors(caplog)) == 2
    planner.create_llm.assert_not_called()


def test_video_needs_a_file(caplog: pytest.LogCaptureFixture) -> None:
    assert run("video").exit_code == 1
    assert "--info" in errors(caplog)[0]


# ---------------------------------------------------------------------------
# Image and video generation
# ---------------------------------------------------------------------------


def picture(suffix: str = ".png") -> MagicMock:
    """Build the answer of an image backend."""
    result = MagicMock(suffix=suffix, provider="fake", model="fake-model")
    result.data = b""

    def save(path: Path) -> Path:
        Image.new("RGB", (8, 8), "red").save(path, format="PNG")
        return Path(path)

    result.save.side_effect = save
    return result


def png_bytes(folder: Path) -> bytes:
    """Encode a small picture."""
    Image.new("RGB", (8, 8), "red").save(folder / "source.png")
    return (folder / "source.png").read_bytes()


def test_image_ignores_the_llm_options(tmp_path: Path) -> None:
    target = tmp_path / "new" / "a.png"
    with patch("apexmusic.llm.image.generate_image", return_value=picture()) as draw:
        result = run("--provider", "claude", "--model", "sonnet", "image", "a hill", "-o", target, "--seed", 3)
    assert result.exit_code == 0
    assert str(target) in result.output
    assert target.is_file()
    draw.assert_called_once_with("a hill", provider=None, model=None, size=None, seed=3)


def test_image_backend_options_and_other_format(tmp_path: Path) -> None:
    answer = picture()
    answer.data = png_bytes(tmp_path)
    target = tmp_path / "a.jpg"
    args = ["--provider", "gemini", "--model", "m", "--size", "640x480"]
    with patch("apexmusic.llm.image.generate_image", return_value=answer) as draw:
        assert run("image", "a hill", "-o", target, *args).exit_code == 0
    assert draw.call_args.kwargs == {"provider": "gemini", "model": "m", "size": "640x480", "seed": None}
    with Image.open(target) as saved:
        assert saved.format == "JPEG"


def test_image_default_names_never_overwrite(tmp_path: Path) -> None:
    with (
        patch.object(cli, "DEFAULT_OUTPUT_DIR", str(tmp_path)),
        patch("apexmusic.llm.image.generate_image", side_effect=lambda *_a, **_k: picture()),
    ):
        for _ in range(2):
            assert run("image", "a green hill?").exit_code == 0
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["a_green_hill.png", "a_green_hill_2.png"]


def references(folder: Path, count: int) -> list[str]:
    """Create reference pictures and the options that name them."""
    options: list[str] = []
    for index in range(count):
        path = folder / f"ref{index}.png"
        Image.new("RGB", (8, 8), "blue").save(path)
        options += ["--reference", str(path)]
    return options


@pytest.mark.parametrize(("count", "names"), [(1, ["a.png"]), (2, ["a_1.png", "a_2.png"])])
def test_image_with_references(count: int, names: list[str], tmp_path: Path) -> None:
    generator = create_autospec(ImageGenerator, instance=True)
    generator.__enter__.return_value = generator
    generator.generate.return_value = [Image.new("RGB", (8, 8)) for _ in range(count)]
    options = [*references(tmp_path, count), "--strength", 0.5, "--negative", "people", "--size", "256x128"]
    out = tmp_path / "out"
    with patch("apexmusic.llm.image.ImageGenerator", return_value=generator) as cls:
        assert run("image", "a hill", "-o", out / "a.png", *options).exit_code == 0
    cls.assert_called_once_with(DEFAULT_IMAGE_MODEL)
    sent = generator.generate.call_args.kwargs
    assert (sent["strength"], sent["negative_prompt"], sent["width"], sent["height"]) == (0.5, "people", 256, 128)
    assert len(sent["reference_images"]) == count
    assert sorted(p.name for p in out.iterdir()) == names
    generator.__exit__.assert_called_once()


def test_image_default_names_never_overwrite_with_references(tmp_path: Path) -> None:
    generator = create_autospec(ImageGenerator, instance=True)
    generator.__enter__.return_value = generator
    options = references(tmp_path, 2)
    with (
        patch.object(cli, "DEFAULT_OUTPUT_DIR", str(tmp_path)),
        patch("apexmusic.llm.image.ImageGenerator", return_value=generator),
    ):
        for colour in ("red", "blue"):
            generator.generate.return_value = [Image.new("RGB", (8, 8), colour) for _ in range(2)]
            assert run("image", "a hill", *options).exit_code == 0
    colours = {}
    for path in (tmp_path / "images").iterdir():
        with Image.open(path) as saved:
            colours[path.name] = saved.getpixel((0, 0))
    red, blue = (255, 0, 0), (0, 0, 255)
    assert colours == {"a_hill_1.png": red, "a_hill_2.png": red, "a_hill_1_2.png": blue, "a_hill_2_2.png": blue}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--size", "big"], "invalid size"),
        (["-o", "a.gif"], "a.gif"),
        (["--negative", "people"], "--reference"),
        (["--strength", "0.5"], "--reference"),
        (["--reference", "missing.png"], "missing.png"),
        (["--reference", __file__, "--provider", "gemini"], "gemini"),
    ],
)
def test_impossible_image_requests(options: list[str], message: str, caplog: pytest.LogCaptureFixture) -> None:
    with (
        patch("apexmusic.llm.image.generate_image") as draw,
        patch("apexmusic.llm.image.ImageGenerator") as local,
    ):
        assert run("image", "a hill", *options).exit_code == 1
    draw.assert_not_called()
    local.assert_not_called()
    assert message in errors(caplog)[0]


@pytest.fixture
def video_model() -> Iterator[MagicMock]:
    """Replace the local video model."""
    generator = create_autospec(VideoGenerator, instance=True)
    generator.__enter__.return_value = generator
    generator.fps = 8
    generator.model_id = "fake"
    generator.generate.return_value = [Image.new("RGB", (32, 32), (9 * i, 0, 0)) for i in range(4)]
    generator.frames_to_video.side_effect = lambda frames, path, fps=None, audio_path=None: media.encode_frames(
        frames, path, fps=fps or 8, audio=audio_path
    )
    with patch("apexmusic.llm.image.VideoGenerator", return_value=generator) as cls:
        cls.instance = generator
        yield cls


@needs_ffmpeg
def test_generate_video(video_model: MagicMock, tmp_path: Path) -> None:
    song = tone(tmp_path / "a.wav", 1)
    Image.new("RGB", (8, 8)).save(tmp_path / "i.png")
    target = tmp_path / "new" / "a.mp4"
    options = ["--image", tmp_path / "i.png", "--model", "m", "--variant", "fp16", "--size", "64x48", "--frames", 5]
    options += ["--fps", 4, "--steps", 2, "--guidance", 0, "--seed", 7, "--audio", song, "--offload", "model"]
    result = run("--model", "sonnet", "generate-video", "waves", "-o", target, *options)
    assert result.exit_code == 0
    assert str(target) in result.output
    video_model.assert_called_once_with("m", variant="fp16", offload="model")
    sent = video_model.instance.generate.call_args
    assert sent.args == ("waves",)
    assert sent.kwargs == {
        "reference_image": str(tmp_path / "i.png"),
        "num_frames": 5,
        "num_inference_steps": 2,
        "guidance_scale": 0,
        "width": 64,
        "height": 48,
        "seed": 7,
    }
    assert {stream["codec_type"] for stream in media.probe(target)["streams"]} == {"video", "audio"}


@needs_ffmpeg
def test_generate_video_defaults_are_those_of_the_model(video_model: MagicMock, tmp_path: Path) -> None:
    assert run("--model", "sonnet", "generate-video", "waves", "-o", tmp_path / "a.mp4").exit_code == 0
    video_model.assert_called_once_with(None, variant=None, offload="auto")
    assert set(video_model.instance.generate.call_args.kwargs.values()) == {None}


@needs_ffmpeg
@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["-o", "a.avi"], "a.avi"),
        (["--size", "1"], "invalid size"),
        (["--image", "missing.png"], "missing.png"),
        (["--audio", "missing.mp3"], "missing.mp3"),
        (["--audio", "SILENT"], "no audio"),
    ],
)
def test_impossible_video_requests(
    video_model: MagicMock, options: list[str], message: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    silent = media.black_clip(tmp_path / "silent.mp4", frames=2, fps=2, size=(16, 16))
    options = [str(silent) if option == "SILENT" else option for option in options]
    assert run("generate-video", "waves", *options).exit_code == 1
    assert message in errors(caplog)[0]
    video_model.assert_not_called()


def test_missing_ffmpeg_is_noticed_before_the_model(video_model: MagicMock, caplog: pytest.LogCaptureFixture) -> None:
    with patch("shutil.which", return_value=None):
        assert run("generate-video", "waves", "-o", "a.mp4").exit_code == 1
    assert "FFmpeg" in errors(caplog)[0]
    video_model.assert_not_called()


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


@pytest.fixture
def renderer() -> Iterator[MagicMock]:
    """Replace the renderer; ``renderer.render`` receives the settings."""
    instance = create_autospec(MusicVideoRenderer, instance=True)
    instance.render.side_effect = lambda _plan, output, **_options: RenderReport(Path(output), 2, 2, 0, ())
    with patch("apexmusic.processing.render.MusicVideoRenderer", return_value=instance) as cls:
        instance.cls = cls
        yield instance


def test_render_options(renderer: MagicMock, tmp_path: Path) -> None:
    plan = tmp_path / "x_music_video_plan.json"
    plan.write_text(json.dumps(plan_data()), encoding="utf-8")
    options = ["--mode", "stills", "--size", "64x48", "--fps", 8, "--seed", 1, "--max-scenes", 1, "--keep-clips"]
    result = run("--provider", "claude", "--model", "sonnet", "render", plan, "--audio", "s.mp3", *options)
    assert result.exit_code == 0
    assert "2 of 2 scenes" in result.output
    renderer.cls.assert_called_once_with()  # the global options choose the LLM only
    renderer.render.assert_called_once_with(
        plan,
        tmp_path / "x.mp4",
        audio="s.mp3",
        mode="stills",
        size=(64, 48),
        fps=8,
        seed=1,
        max_scenes=1,
        keep_clips=True,
    )


@pytest.mark.parametrize("exists", [True, False])
def test_render_takes_the_audio_of_the_plan(
    renderer: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture, *, exists: bool
) -> None:
    song = tmp_path / "s.mp3"
    if exists:
        song.write_bytes(b"x")
    plan = tmp_path / "p.json"
    plan.write_text(json.dumps(plan_data(audio_file=str(song))), encoding="utf-8")
    assert run("render", plan, "-o", tmp_path / "v.mp4").exit_code == 0
    assert renderer.render.call_args.kwargs["audio"] == (str(song) if exists else None)
    assert renderer.render.call_args.kwargs["mode"] == "video"
    assert ("s.mp3" in caplog.text) != exists


def test_render_reports_failed_scenes(renderer: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    plan = tmp_path / "p.json"
    plan.write_text(json.dumps(plan_data()), encoding="utf-8")
    report = RenderReport(tmp_path / "p.mp4", 2, 1, 1, (("scene 2", "ValueError: no"),))
    renderer.render.side_effect = None
    renderer.render.return_value = report
    result = run("render", plan)
    assert result.exit_code == 0
    assert "1 of 2 scenes" in result.output
    assert "scene 2: ValueError: no" in caplog.text


def test_render_with_a_bad_plan(renderer: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert run("render", tmp_path / "none.json").exit_code == 1
    assert "none.json" in errors(caplog)[0]
    assert run("render", tmp_path / "none.json", "--mode", "film").exit_code == 2
    renderer.render.assert_not_called()


# ---------------------------------------------------------------------------
# Cartoon
# ---------------------------------------------------------------------------


def test_cartoon_needs_both_files() -> None:
    with patch.object(cli, "_handle_cartoonize", return_value=0) as handler:
        assert run("cartoon", "-i", "a.mp4").exit_code == 2
        assert run("cartoon", "-o", "a.mp4").exit_code == 2
    handler.assert_not_called()


def test_cartoon(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    source = tmp_path / "in.mp4"
    with patch("apexmusic.processing.cartoonizer.CartoonizerPipeline", autospec=True) as pipeline:
        assert run("cartoon", "-i", source, "-o", "out.mp4").exit_code == 1
        assert "in.mp4" in errors(caplog)[0]
        pipeline.assert_not_called()

        source.write_bytes(b"x")
        options = ["--batch-size", 2, "--codec", "libx264", "--optical-flow"]
        assert run("cartoon", "-i", source, "-o", "out.mp4", *options).exit_code == 0
        config = pipeline.call_args.args[0]
        assert (config.batch_size, config.encoder_codec, config.use_temporal_stabilization) == (2, "libx264", True)
        pipeline.return_value.execute.assert_called_once_with()

        assert run("cartoon", "-i", source, "-o", "out.mp4").exit_code == 0
        config = pipeline.call_args.args[0]
        assert (config.batch_size, config.encoder_codec, config.use_temporal_stabilization) == (8, "h264_nvenc", False)

        pipeline.side_effect = OSError("no CUDA")
        assert run("cartoon", "-i", source, "-o", "out.mp4").exit_code == 1
    assert errors(caplog)[-1] == "no CUDA"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class Studio:
    """All services of the pipeline, replaced; ``events`` records the order of what they did."""

    def __init__(self, folder: Path, planner: MagicMock) -> None:
        self.folder = folder
        self.planner = planner
        self.events: list[str] = []
        self.uploads: list[dict] = []
        self.songs = ["Neon_NYC_1.mp3", "Neon_NYC_2.mp3"]
        self.fail: dict[str, Exception] = {}
        self.download: list[Path] = []

    def note(self, step: str) -> None:
        self.events.append(step)
        if step in self.fail:
            raise self.fail[step]

    def make_songs(self, *, output_dir: str, **options: Any) -> list[Path]:
        self.note("music")
        self.song_options = options
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        paths = [Path(output_dir) / name for name in self.songs]
        for path in paths:
            if not path.exists():
                shutil.copyfile(self.folder / "tone.mp3", path)
        return paths

    def get_lyrics(self, *_args: object) -> list[Path]:
        self.note("download")
        return self.download

    def write_lyrics(self, *_args: object, **_options: object) -> str:
        self.note("lyrics")
        return LYRICS

    def upload(self, uploader: YouTubeUploader, **options: Any) -> str:
        self.note("upload")
        self.uploads.append({"client_secret_file": uploader.client_secret_file, **options})
        return "vid"

    def draw(self, prompt: str, **_options: object) -> MagicMock:
        self.note(f"draw {prompt}")
        return picture()


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: MagicMock, planner: MagicMock) -> Studio:
    """Run the pipeline with fake services, the real renderer and the real FFmpeg."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    monkeypatch.chdir(tmp_path)
    studio = Studio(tmp_path, planner)
    tone(tmp_path / "tone.mp3", 2.0)
    (tmp_path / "client_secret.json").write_text("{}", encoding="utf-8")
    engine.return_value.generate.side_effect = studio.write_lyrics

    def make_songs(_client: SunoClient, **options: Any) -> list[Path]:
        return studio.make_songs(**options)

    def upload(uploader: YouTubeUploader, **options: Any) -> str:
        return studio.upload(uploader, **options)

    monkeypatch.setattr("apexmusic.processing.lyrics.LyricsScraper.download_band_lyrics", studio.get_lyrics)
    monkeypatch.setattr(SunoClient, "generate", make_songs)
    monkeypatch.setattr(YouTubeUploader, "upload", upload)
    monkeypatch.setattr("apexmusic.llm.image.generate_image", studio.draw)
    return studio


def pipeline(*options: object) -> Result:
    """Run the pipeline into ``out`` with still pictures."""
    settings = [
        "--topic",
        "neon NYC, don't stop",
        "--style",
        "dark metal, slow",
        "-o",
        "out",
        "--render-mode",
        "stills",
    ]
    return run("pipeline", "Radiohead", *settings, *options)


def test_pipeline_uploads_the_rendered_video(studio: Studio) -> None:
    decoy = Path("out") / "music" / "newer.mp3"
    decoy.parent.mkdir(parents=True)
    decoy.write_bytes(b"not the song")
    Path("out/holiday.mp4").write_bytes(b"private")
    result = pipeline("--language", "german")
    assert result.exit_code == 0, result.output
    assert studio.events == ["download", "lyrics", "music", "draw p0", "draw p1", "upload"]

    song = studio.planner.run.call_args.kwargs
    assert song["song_title"] == "Neon NYC, Don't Stop - Apex Music Machine"
    assert song["duration"] == pytest.approx(2.0, abs=0.1)
    assert song["language"] == "german"
    assert Path(song["audio_file"]).name == "Neon_NYC_1.mp3"

    (upload,) = studio.uploads
    video = Path(upload["video_path"])
    assert video == Path("out/Neon_NYC_1.mp4")
    assert {stream["codec_type"] for stream in media.probe(video)["streams"]} == {"video", "audio"}
    assert media.probe_duration(video) == pytest.approx(2.0, abs=0.15)
    assert upload["title"] == "Neon NYC, Don't Stop - Apex Music Machine"
    assert upload["privacy"] == "public"
    assert upload["tags"] == ["AI music", "generated", "dark metal", "slow"]
    assert upload["description"].startswith("A <dark> clip.")  # the uploader removes what YouTube rejects
    published = json.dumps([upload, studio.song_options, song], default=str)
    assert "Radiohead" not in published
    assert "https://youtu.be/vid" in result.output


def test_pipeline_checks_the_upload_first(studio: Studio, caplog: pytest.LogCaptureFixture) -> None:
    assert pipeline("--privacy", "pubic").exit_code == 2
    Path("client_secret.json").unlink()
    assert pipeline().exit_code == 1
    assert "client_secret.json" in errors(caplog)[0]
    assert "--skip-upload" in errors(caplog)[0]
    assert studio.events == []
    Path(".youtube_token.json").write_text("{}", encoding="utf-8")
    assert pipeline("--skip-download").exit_code == 0


def test_pipeline_secret_from_the_environment(studio: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    Path("client_secret.json").rename("mine.json")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "mine.json")
    assert pipeline().exit_code == 0
    assert studio.uploads[0]["client_secret_file"] == "mine.json"


def test_pipeline_without_ffmpeg_costs_nothing(studio: Studio, caplog: pytest.LogCaptureFixture) -> None:
    with patch("shutil.which", return_value=None):
        assert pipeline().exit_code == 1
    assert "FFmpeg" in errors(caplog)[0]
    assert studio.events == []


@pytest.mark.parametrize("option", ["--skip-upload", "--skip-render"])
def test_pipeline_keeps_the_result_local(studio: Studio, option: str) -> None:
    Path("client_secret.json").unlink()
    result = pipeline(option)
    assert result.exit_code == 0
    assert studio.uploads == []
    assert "Nothing was uploaded" in result.output
    assert Path("out/Neon_NYC_1.mp4").exists() == (option == "--skip-upload")
    (plan,) = Path("out").glob("*_music_video_plan.json")
    assert plan.name == "Neon_NYC_1_music_video_plan.json"
    assert f"Video plan: {plan}\n" in result.output


def test_pipeline_continues_without_new_lyrics(studio: Studio, caplog: pytest.LogCaptureFixture) -> None:
    studio.fail["download"] = requests.HTTPError("401")
    assert pipeline("--skip-render").exit_code == 0
    assert "existing" in caplog.text
    assert errors(caplog) == []


@pytest.mark.parametrize(
    ("step", "error"),
    [("lyrics", LLMError("quota")), ("music", requests.ReadTimeout("slow")), ("upload", OSError("x"))],
)
def test_pipeline_names_the_failed_step(
    studio: Studio, step: str, error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    studio.fail[step] = error
    assert pipeline().exit_code == 1
    assert studio.events[-1] == step
    assert len(errors(caplog)) == 1
    assert re.search(rf"{step}.*{error}", errors(caplog)[0])


def test_pipeline_without_a_song(studio: Studio, caplog: pytest.LogCaptureFixture) -> None:
    studio.songs = []
    assert pipeline().exit_code == 1
    assert "music" in errors(caplog)[0]


def test_pipeline_does_not_publish_an_incomplete_video(studio: Studio, caplog: pytest.LogCaptureFixture) -> None:
    studio.fail["draw p1"] = LLMError("no memory")
    assert pipeline().exit_code == 1
    assert studio.uploads == []
    assert Path("out/Neon_NYC_1.mp4").is_file()
    command = re.search(r'apexmusic render "(.+)" -o "(.+)" --mode stills', errors(caplog)[-1])
    assert command

    studio.fail.clear()
    studio.events.clear()
    assert run("render", command[1], "-o", command[2], "--mode", "stills").exit_code == 0
    assert studio.events == ["draw p1"]  # the finished scene is not drawn again
    assert {stream["codec_type"] for stream in media.probe(command[2])["streams"]} == {"video", "audio"}


def test_pipeline_keeps_the_plan_of_an_earlier_song(studio: Studio, caplog: pytest.LogCaptureFixture) -> None:
    studio.fail["draw p1"] = LLMError("no memory")
    assert pipeline().exit_code == 1
    command = re.search(r'apexmusic render "(.+)" -o "(.+)" --mode stills', errors(caplog)[-1])
    assert command
    studio.fail.clear()
    studio.songs = ["Neon_NYC_9.mp3"]
    assert pipeline().exit_code == 0

    plan = json.loads(Path(command[1]).read_text(encoding="utf-8"))
    assert Path(plan["metadata"]["audio_file"]).name == "Neon_NYC_1.mp3"
    studio.events.clear()
    assert run("render", command[1], "-o", command[2], "--mode", "stills").exit_code == 0
    assert studio.events == ["draw p1"]


def test_default_folders_agree() -> None:
    """``download-lyrics X`` followed by ``pipeline X --skip-download`` finds the files."""
    defaults: dict[str, Callable[..., Any]] = {"download": cli.download_lyrics_cmd, "pipeline": cli.pipeline}
    names = {"download": "output_dir", "pipeline": "lyrics_dir"}
    values = {key: inspect.signature(f).parameters[names[key]].default for key, f in defaults.items()}
    assert values["download"] == values["pipeline"]


def test_engine_signature_is_checked() -> None:
    """The fixtures replace the real classes, so they must reject arguments those do not have."""
    with pytest.raises(TypeError):
        create_autospec(LyricInferenceEngine)(nonsense=1)

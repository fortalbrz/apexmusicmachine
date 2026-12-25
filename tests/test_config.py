"""Tests for the configuration file."""

import os
import subprocess  # noqa: S404
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from apexmusic import __main__ as cli, config

ROOT = Path(__file__).resolve().parents[1]
RUNNER = CliRunner()


pytestmark = pytest.mark.usefixtures("_restore_loaded")


@pytest.fixture
def _restore_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_loaded", config.LoadedConfig())


def _write(folder: Path, text: str) -> Path:
    path = folder / config.FILE_NAME
    path.write_text(text, encoding="utf-8")
    return path


def _load(folder: Path, text: str, **environ: str) -> dict[str, str]:
    _write(folder, text)
    config.load(environ, folder)
    assert not config.loaded().error, config.loaded().error
    return environ


def test_values_fill_only_unset_variables(tmp_path: Path) -> None:
    text = '[video]\nsteps = 25\nmodel = "from/file"\n[llm]\nprovider = "ollama"\n'
    environ = _load(tmp_path, text, APEXMUSIC_VIDEO_MODEL="from/environment", LLM_BACKEND=" ")
    assert environ["APEXMUSIC_VIDEO_MODEL"] == "from/environment"
    assert environ["APEXMUSIC_VIDEO_STEPS"] == "25"
    assert environ["LLM_BACKEND"] == "ollama"
    assert config.loaded().applied == {"APEXMUSIC_VIDEO_STEPS", "LLM_BACKEND"}


@pytest.mark.parametrize(
    ("line", "variable"),
    [
        ('[llm]\nprovider = "ollama"', "LLMROUTER_PROVIDER"),
        ('[llm]\nclaude_model = "a"', "ANTHROPIC_MODEL"),
        ('[llm]\nclaude_agent_model = "a"', "CLAUDE_MODEL"),
        ('[llm]\nollama_server = "http://a"', "OLLAMA_HOST"),
        ('[embeddings]\nprovider = "ollama"', "LLMROUTER_EMBEDDING_PROVIDER"),
    ],
)
def test_a_variable_with_the_same_meaning_wins_too(tmp_path: Path, line: str, variable: str) -> None:
    assert _load(tmp_path, line, **{variable: "mine"}) == {variable: "mine"}


def test_settings_of_the_file_do_not_hide_each_other(tmp_path: Path) -> None:
    environ = _load(tmp_path, '[llm]\nclaude_model = "a"\nclaude_agent_model = "b"\n')
    assert environ == {"CLAUDE_MODEL": "a", "CLAUDE_AGENT_MODEL": "b"}


def test_relative_paths_start_at_the_file(tmp_path: Path) -> None:
    environ = _load(tmp_path, '[paths]\noutput = "out"\nhome = "~/apex"\nlyrics = ""\n')
    assert Path(environ["APEXMUSIC_OUTPUT_DIR"]) == tmp_path / "out"
    assert Path(environ["APEXMUSIC_HOME"]) == Path("~/apex").expanduser()
    assert "APEXMUSIC_LYRICS_DIR" not in environ


def test_a_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    (tmp_path / config.FILE_NAME).write_text("[render]\nfps = 24\n", encoding="utf-8-sig")
    environ: dict[str, str] = {}
    config.load(environ, tmp_path)
    assert environ == {"APEXMUSIC_RENDER_FPS": "24"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[video]\nstep = 3", "video.step: unknown setting, did you mean video.steps?"),
        ("[vidoe]\nsteps = 3", "vidoe: unknown setting, did you mean video?"),
        ("steps = 3", "steps: unknown setting"),
        ("video = 3", "video: unknown setting"),
        ('[video]\nsteps = "3"', "video.steps: must be a whole number, without quotes"),
        ("[video]\nsteps = true", "video.steps: must be a whole number"),
        ("[video]\nsteps = 0", "video.steps: must be at least 1"),
        ("[video]\nguidance = nan", "video.guidance: must be at least 0"),
        ("[video]\nmodel = 3", "video.model: must be a text in quotes"),
        ('[video]\nsize = "big"', "video.size: invalid size 'big'"),
        ('[video]\noffload = "some"', "video.offload: must be one of auto, none, model, sequential"),
        ("[render]\nkeep_clips = 1", "render.keep_clips: must be true or false"),
        ('[suno]\ncookie = "x"', "secrets do not belong in this file, put them in .env"),
        ('[llm]\ngemini_api_key = "x"', "secrets do not belong in this file, put them in .env"),
        ("[video", "is not a valid TOML file"),
        ('[paths]\nhome = "d:\\dev"', "write Windows paths with /"),
    ],
)
def test_mistakes_are_explained_and_change_nothing(tmp_path: Path, text: str, message: str) -> None:
    path = _write(tmp_path, text)
    environ: dict[str, str] = {}
    result = config.load(environ, tmp_path)
    assert message in result.error
    assert str(path) in result.error
    assert environ == {}
    with pytest.raises(config.ConfigError):
        config.check()
    with pytest.raises(config.ConfigError):
        config.value("video.steps")


def test_all_mistakes_are_listed_without_secret_values(tmp_path: Path) -> None:
    _write(tmp_path, '[video]\nsteps = 0\nfps = 0\n[suno]\ncookie = "hunter2"\n')
    error = config.load({}, tmp_path).error
    assert "video.steps" in error
    assert "video.fps" in error
    assert "hunter2" not in error


def test_search_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, checkout, project = (tmp_path / name for name in ("home", "checkout", "project"))
    for folder in (home / ".apexmusic", checkout, project / "deep"):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(config, "_checkout", lambda: [checkout])
    cwd = project / "deep"
    assert config.find_file({}, cwd) is None
    for folder in (home / ".apexmusic", checkout, project, cwd):  # each one beats those before it
        path = _write(folder, "")
        assert config.find_file({}, cwd) == path
    other = tmp_path / "other.toml"
    assert config.find_file({config.CONFIG_ENV: str(other)}, cwd) == other
    assert config.find_file({config.CONFIG_ENV: "off"}, cwd) is None


def test_a_named_file_must_exist(tmp_path: Path) -> None:
    assert "cannot read" in config.load({config.CONFIG_ENV: str(tmp_path / "no.toml")}, tmp_path).error


def test_value(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.value("video.steps") is None
    assert config.value("render.fps") == 16
    assert config.value("render.keep_clips") is False
    monkeypatch.setenv("APEXMUSIC_VIDEO_STEPS", "30")
    monkeypatch.setenv("APEXMUSIC_RENDER_KEEP_CLIPS", "yes")
    monkeypatch.setenv("APEXMUSIC_VIDEO_OFFLOAD", "Model")
    assert config.value("video.steps") == 30
    assert config.value("render.keep_clips") is True
    assert config.value("video.offload") == "model"
    monkeypatch.setenv("APEXMUSIC_VIDEO_STEPS", "many")
    with pytest.raises(config.ConfigError, match="APEXMUSIC_VIDEO_STEPS must be a whole number, not 'many'"):
        config.value("video.steps")


def test_settings_are_consistent() -> None:
    assert len({s.key for s in config.SETTINGS}) == len({s.env for s in config.SETTINGS}) == len(config.SETTINGS)
    assert {s.key.partition(".")[0] for s in config.SETTINGS} == set(config.SECTIONS)
    assert not {s.env for s in config.SETTINGS} & set(config.SECRETS)
    assert all(bool(s.default) != bool(s.unset and s.example) for s in config.SETTINGS)


def test_example_file_is_current_and_valid(tmp_path: Path) -> None:
    text = config.example_text()
    assert (ROOT / "apexmusic.example.toml").read_text(encoding="utf-8") == text
    assert _load(tmp_path, text) == {}
    active = "\n".join(line[1:] if line.startswith("#") and line[1:2].isalpha() else line for line in text.splitlines())
    assert set(_load(tmp_path, active)) == {s.env for s in config.SETTINGS}


def _python(code: str, folder: Path, **environ: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHON_DOTENV_DISABLED", "LLMROUTER_LOAD_ENV"}}
    env |= {"PYTHONPATH": str(ROOT / "src"), "LLMROUTER_HOME": str(folder / "router"), **environ}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=folder, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_order_of_the_environment_both_env_files_and_the_toml_file(tmp_path: Path) -> None:
    """The .env of the router is read by another package, and must win over the TOML file too."""
    (tmp_path / "router").mkdir()
    (tmp_path / "router" / ".env").write_text("OLLAMA_MODEL=router\nGEMINI_MODEL=router\n", encoding="utf-8")
    (tmp_path / ".env").write_text("OLLAMA_MODEL=dotenv\nCODEX_MODEL=dotenv\nCLAUDE_MODEL=dotenv\n", encoding="utf-8")
    keys = ("ollama", "gemini", "codex", "claude", "llamacpp")
    path = _write(tmp_path, "[llm]\n" + "".join(f'{key}_model = "toml"\n' for key in keys))
    code = f"import apexmusic, os; print(*(os.environ[k.upper() + '_MODEL'] for k in {keys}))"
    out = _python(code, tmp_path, APEXMUSIC_CONFIG=str(path), CLAUDE_MODEL="shell")
    assert out == "dotenv router dotenv shell toml"


def test_paths_reach_the_import_time_constants(tmp_path: Path) -> None:
    path = _write(tmp_path, '[paths]\nhome = "data"\nindex = "elsewhere"\n')
    code = "from apexmusic import constants as c; print(c.DEFAULT_OUTPUT_DIR, c.DEFAULT_VECTORDB_DIR, sep='|')"
    out = _python(code, tmp_path, APEXMUSIC_CONFIG=str(path))
    assert [Path(part) for part in out.split("|")] == [tmp_path / "data" / "output", tmp_path / "elsewhere"]


def test_the_test_suite_ignores_the_developers_file() -> None:
    assert os.environ[config.CONFIG_ENV] == "off"


def test_commands_stop_at_an_invalid_file_but_config_and_help_work(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path, "[video]\nstep = 3")
    config.load({}, tmp_path)
    result = RUNNER.invoke(cli.app, ["providers"])
    assert result.exit_code == 1
    assert "did you mean video.steps?" in caplog.text
    caplog.clear()
    assert RUNNER.invoke(cli.app, ["render", "--help"]).exit_code == 0
    shown = RUNNER.invoke(cli.app, ["config"])
    assert shown.exit_code == 1
    assert "did you mean video.steps?" in caplog.text


def test_config_show_names_the_origin_and_hides_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUNO_COOKIE", "hunter2")
    monkeypatch.setenv("APEXMUSIC_VIDEO_STEPS", "30")
    monkeypatch.setenv("APEXMUSIC_RENDER_FPS", "")  # restored after the test
    path = _write(tmp_path, "[render]\nfps = 24\n")
    monkeypatch.setenv(config.CONFIG_ENV, str(path))
    config.load()
    result = RUNNER.invoke(cli.app, ["config", "show"])
    assert result.exit_code == 0
    lines = {line.split()[0]: line for line in result.output.splitlines() if line.strip()}
    assert "24" in lines["render.fps"]
    assert "file" in lines["render.fps"]
    assert "environment (APEXMUSIC_VIDEO_STEPS)" in lines["video.steps"]
    assert "default" in lines["cartoon.codec"]
    assert "hunter2" not in result.output
    assert lines["SUNO_COOKIE"].split()[-1] == "set"
    assert str(path) in result.output


def test_config_init_never_overwrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert RUNNER.invoke(cli.app, ["config", "init"]).exit_code == 0
    path = tmp_path / config.FILE_NAME
    assert path.read_text(encoding="utf-8") == config.example_text()
    path.write_text("mine", encoding="utf-8")
    result = RUNNER.invoke(cli.app, ["config", "init"])
    assert result.exit_code == 1
    assert path.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize(
    ("arguments", "handler", "environ", "expected"),
    [
        (["image", "x"], "_handle_image", {"APEXMUSIC_IMAGE_SIZE": "64x64"}, {"size": "64x64"}),
        (
            ["generate-video", "x"],
            "_handle_generate_video",
            {"APEXMUSIC_VIDEO_SIZE": "64x64", "APEXMUSIC_VIDEO_FPS": "8"},
            {"size": "64x64", "fps": 8.0},
        ),
        (
            ["render", "p.json"],
            "_handle_render",
            {
                "APEXMUSIC_RENDER_MODE": "stills",
                "APEXMUSIC_RENDER_SIZE": "64x64",
                "APEXMUSIC_RENDER_FPS": "8",
                "APEXMUSIC_RENDER_KEEP_CLIPS": "true",
            },
            {"mode": "stills", "size": "64x64", "fps": 8, "keep_clips": True},
        ),
        (["render", "p.json", "--fps", "9"], "_handle_render", {"APEXMUSIC_RENDER_FPS": "8"}, {"fps": 9}),
        (
            ["cartoon", "-i", "a.mp4", "-o", "b.mp4"],
            "_handle_cartoonize",
            {
                "APEXMUSIC_CARTOON_OPTICAL_FLOW": "true",
                "APEXMUSIC_CARTOON_BATCH_SIZE": "2",
                "APEXMUSIC_CARTOON_CODEC": "libx264",
            },
            {"optical_flow": True, "batch_size": 2, "codec": "libx264"},
        ),
        (["suno-gateway"], "_handle_suno_gateway", {"APEXMUSIC_SUNO_PORT": "3001"}, {"port": 3001}),
        (["generate-music", "x"], "_handle_generate_music", {"APEXMUSIC_MUSIC_DIR": "m"}, {"output_dir": "m"}),
        (
            ["upload-youtube", "a.mp4"],
            "_handle_upload_youtube",
            {"APEXMUSIC_YOUTUBE_PRIVACY": "private", "YOUTUBE_CLIENT_SECRET": "c.json"},
            {"privacy": "private", "oauth_file": "c.json"},
        ),
        (["upload-youtube", "a.mp4"], "_handle_upload_youtube", {}, {"privacy": "public"}),
        (
            ["pipeline", "band"],
            "_handle_pipeline",
            {
                "APEXMUSIC_PIPELINE_TOPIC": "t",
                "APEXMUSIC_PIPELINE_STYLE": "s",
                "APEXMUSIC_PIPELINE_LANGUAGE": "l",
                "APEXMUSIC_PIPELINE_OUTPUT_DIR": "o",
                "APEXMUSIC_YOUTUBE_PRIVACY": "unlisted",
                "APEXMUSIC_RENDER_MODE": "stills",
            },
            {
                "topic": "t",
                "style": "s",
                "language": "l",
                "output_dir": "o",
                "privacy": "unlisted",
                "render_mode": "stills",
            },
        ),
    ],
)
def test_settings_are_the_defaults_of_the_commands(
    arguments: list[str],
    handler: str,
    environ: dict[str, str],
    expected: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake(**options: object) -> int:
        seen.update(options)
        return 0

    monkeypatch.setattr(cli, handler, fake)
    for name, text in environ.items():
        monkeypatch.setenv(name, text)
    result = RUNNER.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert {name: seen[name] for name in expected} == expected

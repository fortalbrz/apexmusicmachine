"""Tests for the Suno gateway (fake docker) and its REST client (fake HTTP session)."""

import io
import json
import logging
from pathlib import Path

import pytest
import requests

from apexmusic.processing import suno
from apexmusic.processing.suno import SunoClient, SunoGateway

pytestmark = pytest.mark.usefixtures("clock")

COOKIE = "SECRETCOOKIE"
NAME_CONFLICT = (
    'docker: Error response from daemon: Conflict. The container name "/suno-api" is already in use by container "ab1"'
)


@pytest.fixture
def clock(monkeypatch):
    """Replace the clock: sleeping only advances a counter."""
    now = [0.0]
    monkeypatch.setattr(suno.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(suno.time, "monotonic", lambda: now[0])
    return now


# --------------------------------------------------------------------------- gateway
class FakeDocker:
    """Records docker commands and answers them from a list of ``(exit code, stderr)``."""

    def __init__(self, *results: tuple[int, str]) -> None:
        self.results = list(results)
        self.commands: list[list[str]] = []
        self.environments: list[dict | None] = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        self.environments.append(kwargs.get("env"))
        code, stderr = self.results.pop(0) if self.results else (0, "")
        return suno.subprocess.CompletedProcess(command, code, stdout="0123456789abcdef", stderr=stderr)


@pytest.fixture
def docker(monkeypatch):
    def install(*results: tuple[int, str]) -> FakeDocker:
        fake = FakeDocker(*results)
        monkeypatch.setattr(suno.subprocess, "run", fake)
        return fake

    return install


@pytest.fixture
def readiness(monkeypatch):
    """Make the gateway answer from the second readiness check on; returns the checked URLs."""
    urls: list[str] = []

    def get(url, **_kwargs):
        urls.append(url)
        if len(urls) == 1:
            raise requests.ConnectionError("refused")
        response = requests.Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(suno.requests, "get", get)
    return urls


class TestGatewayStart:
    def test_the_readiness_check_uses_the_chosen_port(self, docker, readiness, monkeypatch, caplog):
        monkeypatch.setenv("SUNO_API_URL", "http://localhost:3000")
        fake = docker()
        assert SunoGateway(port=8080, cookie=COOKIE).start()
        assert set(readiness) == {"http://localhost:8080/api/get_limit"}
        assert "8080:3000" in fake.commands[0]
        assert "--api-url http://localhost:8080" in caplog.text  # generate-music would look at port 3000

    def test_the_default_port_needs_no_hint(self, docker, readiness, caplog):
        docker()
        assert SunoGateway(cookie=COOKIE).start()
        assert "--api-url" not in caplog.text

    def test_the_cookie_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("SUNO_COOKIE", COOKIE)
        assert SunoGateway().cookie == COOKIE

    def test_the_cookie_is_neither_logged_nor_on_the_command_line(self, docker, readiness, caplog):
        fake = docker((125, "port is already allocated"))
        with caplog.at_level(logging.DEBUG):
            assert not SunoGateway(cookie=COOKIE).start()
        assert "port is already allocated" in caplog.text
        assert COOKIE not in caplog.text
        assert not any(COOKIE in part for part in fake.commands[0])
        assert fake.environments[0] is not None
        assert fake.environments[0]["SUNO_COOKIE"] == COOKIE

    def test_an_old_container_is_replaced_so_new_settings_apply(self, docker, readiness):
        fake = docker((125, NAME_CONFLICT))
        assert SunoGateway(port=3001, cookie=COOKIE).start()
        assert fake.commands[1] == ["docker", "rm", "-f", "suno-api"]
        assert fake.commands[2] == fake.commands[0]
        assert len(fake.commands) == 3

    def test_a_running_gateway_is_kept_and_its_old_cookie_reported(self, docker, monkeypatch, caplog):
        fake = docker()
        monkeypatch.setattr(SunoGateway, "_is_ready", lambda _self: True)
        assert SunoGateway(cookie=COOKIE).start()
        assert not fake.commands
        assert "suno-gateway stop" in caplog.text
        assert COOKIE not in caplog.text

    def test_the_container_is_recreated_only_once(self, docker, readiness):
        fake = docker((125, NAME_CONFLICT), (1, "permission denied"), (125, NAME_CONFLICT))
        assert not SunoGateway(cookie=COOKIE).start()
        assert len(fake.commands) == 3

    def test_a_missing_image_explains_how_to_build_it(self, docker, readiness, monkeypatch, caplog):
        monkeypatch.setenv("SUNO_DOCKER_IMAGE", "my/suno:1")
        fake = docker((125, "Unable to find image 'my/suno:1' locally\npull access denied for my/suno"))
        assert not SunoGateway(cookie=COOKIE).start()
        assert fake.commands[0][-1] == "my/suno:1"
        assert "docker build -t my/suno:1" in caplog.text
        assert "gcui-art/suno-api" in caplog.text

    def test_other_docker_errors_have_no_build_hint(self, docker, readiness, caplog):
        docker((125, "port is already allocated"))
        SunoGateway(cookie=COOKIE).start()
        assert "docker build" not in caplog.text

    def test_a_missing_cookie_is_reported(self, docker):
        fake = docker()
        assert not SunoGateway().start()
        assert not fake.commands

    def test_a_gateway_that_never_answers_is_a_failure(self, docker, monkeypatch):
        docker()
        monkeypatch.setattr(SunoGateway, "_is_ready", lambda _self: False)
        assert not SunoGateway(cookie=COOKIE).start()


class TestGatewayStop:
    @pytest.mark.parametrize(
        ("result", "expected"),
        [((0, ""), True), ((1, "Error: No such container: suno-api"), True), ((1, "Cannot connect to daemon"), False)],
    )
    def test_the_result_tells_whether_it_is_gone(self, docker, result, expected):
        fake = docker(result)
        assert SunoGateway().stop() is expected
        assert fake.commands == [["docker", "rm", "-f", "suno-api"]]

    def test_docker_not_installed(self, monkeypatch, readiness, caplog):
        def missing(*_args, **_kwargs):
            raise FileNotFoundError("docker")

        monkeypatch.setattr(suno.subprocess, "run", missing)
        assert not SunoGateway(cookie=COOKIE).start()
        assert not SunoGateway().stop()
        assert "not installed or not on PATH" in caplog.text


# --------------------------------------------------------------------------- client
def _response(body: object = "", status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.raw = io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())
    return response


def _song(sid: str = "s1", status: str = "complete", **extra) -> dict:
    return {"id": sid, "status": status, "audio_url": "http://cdn/x.mp3", "title": "Song", **extra}


class FakeSession:
    """Suno gateway: one answer for the submission, then one song list per poll (the last one repeats)."""

    def __init__(self, submitted: object, *polls: object) -> None:
        self.submitted = submitted
        self.polls = list(polls)
        self.payload: dict = {}
        self.timeout: object = None
        self.poll_count = 0

    def post(self, _url, json, timeout):
        self.payload, self.timeout = json, timeout
        if isinstance(self.submitted, Exception):
            raise self.submitted
        return self.submitted if isinstance(self.submitted, requests.Response) else _response(self.submitted)

    def get(self, url, **_kwargs):
        if url.startswith("http://cdn/"):
            return _response(b"mp3")
        self.poll_count += 1
        answer = self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
        return answer if isinstance(answer, requests.Response) else _response(answer)


def _generate(tmp_path: Path, session: FakeSession, prompt: str = "dark metal", **kwargs) -> list[Path]:
    client = SunoClient(api_url="http://gw/")
    client._session = session  # type: ignore[assignment]
    return client.generate(prompt, output_dir=str(tmp_path / "music"), **kwargs)


class TestGenerate:
    def test_finished_songs_are_downloaded(self, tmp_path):
        session = FakeSession([{"id": "s1"}], [_song(status="streaming")], [_song()])
        files = _generate(tmp_path, session)
        assert [path.name for path in files] == ["Song_s1.mp3"]
        assert files[0].read_bytes() == b"mp3"

    def test_failed_songs_end_the_wait_and_give_the_reason(self, tmp_path, clock, caplog):
        songs = [_song("a"), _song("b", status="error", error_message="moderation")]
        session = FakeSession([{"id": "a"}, {"id": "b"}], songs)
        assert len(_generate(tmp_path, session)) == 1
        assert session.poll_count == 1
        assert clock[0] == 0
        assert "moderation" in caplog.text

    def test_unfinished_songs_are_reported_at_the_timeout(self, tmp_path, caplog):
        session = FakeSession([{"id": "slow"}], [_song("slow", status="queued")])
        assert _generate(tmp_path, session, timeout=60) == []
        assert "slow" in caplog.text

    @pytest.mark.parametrize("answer", [[], {"error": "no credits"}, ["text"]])
    def test_an_answer_without_ids_is_an_error(self, tmp_path, caplog, answer):
        session = FakeSession(answer, [_song("old1")])
        assert _generate(tmp_path, session) == []
        assert session.poll_count == 0
        assert json.dumps(answer) in caplog.text

    def test_songs_that_were_not_requested_are_ignored(self, tmp_path):
        session = FakeSession([{"id": "s1"}], [_song("old1"), _song("s1")])
        assert [path.name for path in _generate(tmp_path, session)] == ["Song_s1.mp3"]

    @pytest.mark.parametrize(
        ("answer", "detail"),
        [
            (requests.ConnectionError("refused"), "suno-gateway start"),
            (_response({"detail": "no credits"}, 402), "no credits"),
            (_response(b"<html>"), "<html>"),
        ],
    )
    def test_gateway_errors_are_logged_not_raised(self, tmp_path, caplog, answer, detail):
        assert _generate(tmp_path, FakeSession(answer, [])) == []
        assert detail in caplog.text

    def test_the_submission_waits_for_a_slow_gateway(self, tmp_path):
        session = FakeSession([{"id": "s1"}], [_song()])
        _generate(tmp_path, session)
        assert isinstance(session.timeout, tuple)
        assert session.timeout[1] >= 180

    @pytest.mark.parametrize("bad", [_response({"error": "x"}), _response(b"<html>"), _response("", 500)])
    def test_a_bad_poll_answer_is_retried(self, tmp_path, bad):
        assert len(_generate(tmp_path, FakeSession([{"id": "s1"}], bad, [_song()]))) == 1

    @pytest.mark.parametrize(
        ("title", "name"), [(None, "song_s1.mp3"), ("x" * 260, f"{'x' * 100}_s1.mp3"), ("a\tb?", "ab_s1.mp3")]
    )
    def test_difficult_titles(self, tmp_path, title, name):
        files = _generate(tmp_path, FakeSession([{"id": "s1"}], [_song(title=title)]))
        assert [path.name for path in files] == [name]

    def test_a_disk_error_is_logged(self, tmp_path, monkeypatch, caplog):
        def full(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(Path, "open", full)
        assert _generate(tmp_path, FakeSession([{"id": "s1"}], [_song()]), timeout=20) == []
        assert "No space left" in caplog.text

    def test_an_interrupted_download_leaves_no_mp3(self, tmp_path):
        class Interrupted(requests.Response):
            def iter_content(self, chunk_size=1, decode_unicode=False):
                yield b"half"
                raise requests.ConnectionError("reset")

        class Session(FakeSession):
            def get(self, url, **kwargs):
                if not url.startswith("http://cdn/"):
                    return super().get(url, **kwargs)
                response = Interrupted()
                response.status_code = 200
                return response

        assert _generate(tmp_path, Session([{"id": "s1"}], [_song()]), timeout=20) == []
        assert not list((tmp_path / "music").glob("*.mp3"))


class TestPayload:
    @pytest.mark.parametrize(
        ("prompt", "style", "tags"),
        [
            ("aggressive", "dark metal, atmospheric", "dark metal, atmospheric, aggressive"),
            ("dark metal — the sea", "dark metal", "dark metal — the sea"),
            ("metal", "dark metal", "dark metal"),
            ("dark metal", "", "dark metal"),
            ("", "dark metal", "dark metal"),
            ("a therapist's lament", "rap", "rap, a therapist's lament"),
            ("rap", "therapist", "therapist, rap"),
            ("fast (live)", "(live)", "fast (live)"),
        ],
    )
    def test_prompt_and_style_both_reach_suno(self, tmp_path, prompt, style, tags):
        session = FakeSession([{"id": "s1"}], [_song()])
        _generate(tmp_path, session, prompt=prompt, style=style, lyrics="la")
        assert session.payload["tags"] == tags
        assert session.payload["prompt"] == "la"

    def test_a_title_without_lyrics_is_reported_as_unused(self, tmp_path, caplog):
        _generate(tmp_path, FakeSession([{"id": "s1"}], [_song()]), title="Mine")
        assert "Mine" in caplog.text
        caplog.clear()
        _generate(tmp_path, FakeSession([{"id": "s1"}], [_song()]))
        assert "title" not in caplog.text

"""Tests for the YouTube uploader: no browser, no network (the bundled API description and fake HTTP answers)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.auth.exceptions import RefreshError, TransportError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import HttpMockSequence

from apexmusic.processing.youtube import YouTubeUploader

EXPIRED_TOKEN = {
    "token": "old",
    "refresh_token": "r",
    "client_id": "c",
    "client_secret": "s",
    "expiry": "2020-01-01T00:00:00Z",
}


# --------------------------------------------------------------------------- authentication
@pytest.fixture
def login(tmp_path, monkeypatch):
    """Provide an uploader with a client secret and a consent flow that succeeds without a browser."""
    (tmp_path / "secret.json").write_text("{}", encoding="utf-8")
    flow = MagicMock()
    flow.run_local_server.return_value = Credentials(token="new", expiry=None)
    monkeypatch.setattr(InstalledAppFlow, "from_client_secrets_file", MagicMock(return_value=flow))
    monkeypatch.setattr("googleapiclient.discovery.build", MagicMock())
    uploader = YouTubeUploader(str(tmp_path / "secret.json"), str(tmp_path / "token.json"))
    return SimpleNamespace(uploader=uploader, consent=flow.run_local_server, token=tmp_path / "token.json")


def _refresh(monkeypatch, error: Exception | None) -> None:
    def refresh(self, _request):
        if error:
            raise error
        self.token, self.expiry = "refreshed", None

    monkeypatch.setattr(Credentials, "refresh", refresh)


class TestAuthenticate:
    def test_a_revoked_token_starts_the_consent_again(self, login, monkeypatch, caplog):
        login.token.write_text(json.dumps(EXPIRED_TOKEN), encoding="utf-8")
        _refresh(monkeypatch, RefreshError("invalid_grant: Token has been expired or revoked."))
        assert login.uploader._authenticate()
        login.consent.assert_called_once()
        assert json.loads(login.token.read_text(encoding="utf-8"))["token"] == "new"
        assert "revoked" in caplog.text

    @pytest.mark.parametrize("content", ["", "{", "{}", "[]"])
    def test_a_damaged_token_file_starts_the_consent_again(self, login, content):
        login.token.write_text(content, encoding="utf-8")
        assert login.uploader._authenticate()
        login.consent.assert_called_once()

    def test_an_expired_token_is_refreshed_without_the_browser(self, login, monkeypatch):
        login.token.write_text(json.dumps(EXPIRED_TOKEN), encoding="utf-8")
        _refresh(monkeypatch, None)
        assert login.uploader._authenticate()
        login.consent.assert_not_called()
        assert json.loads(login.token.read_text(encoding="utf-8"))["token"] == "refreshed"

    def test_no_network_is_a_failure_not_a_new_login(self, login, monkeypatch, caplog):
        login.token.write_text(json.dumps(EXPIRED_TOKEN), encoding="utf-8")
        _refresh(monkeypatch, TransportError("no route"))
        assert not login.uploader._authenticate()
        login.consent.assert_not_called()
        assert "no route" in caplog.text

    def test_a_missing_client_secret_is_reported(self, login, caplog):
        login.uploader.client_secret_file = "missing.json"
        assert not login.uploader._authenticate()
        assert "missing.json" in caplog.text


# --------------------------------------------------------------------------- upload
SESSION = ({"status": "200", "location": "https://upload.test/session"}, "")
DONE = ({"status": "200"}, json.dumps({"id": "vid1"}))


@pytest.fixture
def video(tmp_path) -> str:
    path: Path = tmp_path / "clip.mp4"
    path.write_bytes(b"not really a video")
    return str(path)


def _uploader(monkeypatch, *answers) -> YouTubeUploader:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    uploader = YouTubeUploader()
    uploader._youtube = build("youtube", "v3", http=HttpMockSequence(list(answers)), static_discovery=True)
    return uploader


class TestUpload:
    def test_success_returns_the_video_id(self, monkeypatch, video):
        assert _uploader(monkeypatch, SESSION, DONE).upload(video, "Title") == "vid1"

    def test_a_temporary_server_error_is_retried(self, monkeypatch, video):
        busy = ({"status": "503"}, "")
        assert _uploader(monkeypatch, SESSION, busy, busy, DONE).upload(video, "Title") == "vid1"

    def test_a_rejected_upload_returns_none_with_the_reason(self, monkeypatch, video, caplog):
        body = json.dumps({"error": {"code": 400, "message": "invalid title"}})
        refused = ({"status": "400", "content-type": "application/json"}, body)
        assert _uploader(monkeypatch, SESSION, refused).upload(video, "Title") is None
        assert "invalid title" in caplog.text
        assert "upload.test" not in caplog.text  # the session address allows uploads without a login

    @pytest.mark.parametrize("error", [ConnectionResetError("reset"), RefreshError("expired")])
    def test_a_broken_connection_or_login_returns_none(self, monkeypatch, video, error):
        uploader = _uploader(monkeypatch)
        request = MagicMock()
        request.next_chunk.side_effect = error
        uploader._youtube = MagicMock()
        uploader._youtube.videos.return_value.insert.return_value = request
        assert uploader.upload(video, "Title") is None

    def test_angle_brackets_are_removed_because_youtube_rejects_them(self, video):
        uploader = YouTubeUploader()
        uploader._youtube = MagicMock()
        insert = uploader._youtube.videos.return_value.insert
        insert.return_value.next_chunk.return_value = (None, {"id": "vid1"})
        assert uploader.upload(video, "I <3 " + "x" * 100, "Theme: <b>rain</b>") == "vid1"
        snippet = insert.call_args.kwargs["body"]["snippet"]
        assert snippet["title"] == "I 3 " + "x" * 96
        assert snippet["description"] == "Theme: brain/b"

    def test_a_missing_video_is_reported_before_the_login(self, monkeypatch, caplog):
        uploader = YouTubeUploader()
        monkeypatch.setattr(uploader, "_authenticate", MagicMock(side_effect=AssertionError("must not log in")))
        assert uploader.upload("missing.mp4", "Title") is None
        assert "missing.mp4" in caplog.text

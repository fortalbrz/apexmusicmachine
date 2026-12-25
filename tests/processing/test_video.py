"""Tests of the music video plan generator (no LLM: the chat service is a fake)."""

import json
import logging
from datetime import timedelta
from pathlib import Path

import pytest

from apexmusic import constants
from apexmusic.llm.chat import LLMError
from apexmusic.processing.video import MusicVideoGenerator

SCENES = [{"description": f"scene {i}", "visual_elements": ["sea"]} for i in range(3)]


class FakeChat:
    """Answers every request with valid JSON, except scene prompts listed in ``fail``."""

    def __init__(self, fail: tuple[int, ...] = ()) -> None:
        self.fail = fail
        self.calls = 0
        self.prompts = 0

    def reset_conversation(self) -> None: ...

    def set_system_message(self, message: str) -> None: ...

    def chat(self, prompt: str, **_options: object) -> str:
        self.calls += 1
        if "Return ONLY valid JSON array" in prompt:
            return json.dumps(SCENES)
        if "Return ONLY valid JSON" in prompt:
            return json.dumps({"video_title": "T", "concept_title": "C"})
        self.prompts += 1
        if self.prompts in self.fail:
            raise LLMError("empty response")
        return "kling"


def _generator(chat: FakeChat) -> MusicVideoGenerator:
    return MusicVideoGenerator(chat)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "title, name",
    [
        ("Why?", "Why_music_video_plan.json"),
        ("Part 2: Return", "Part_2_Return_music_video_plan.json"),
        ("AC/DC - Hell", "ACDC_-_Hell_music_video_plan.json"),
        ("Te ver dançar", "Te_ver_dançar_music_video_plan.json"),
        (None, "untitled_music_video_plan.json"),
    ],
)
def test_plan_is_saved_in_the_output_folder(tmp_path: Path, title: str | None, name: str) -> None:
    chat = FakeChat()
    path = _generator(chat).run(
        "by the sea",
        song_title=title,
        duration=timedelta(seconds=30),
        language="english",
        audio_file="song.mp3",
        output_dir=tmp_path / "new" / "folder",
    )
    assert path == tmp_path / "new" / "folder" / name
    plan = json.loads(path.read_text(encoding="utf-8"))
    assert plan["social"]["song_title"] == (title or "untitled")
    assert plan["metadata"]["language"] == "english"
    assert plan["metadata"]["audio_file"] == "song.mp3"
    assert plan["metadata"]["duration"] == 30
    assert chat.calls == 6


def test_default_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constants, "DEFAULT_OUTPUT_DIR", str(tmp_path / "default"))
    path = _generator(FakeChat()).run("x", song_title="a", duration=timedelta(seconds=30))
    assert path == tmp_path / "default" / "a_music_video_plan.json"


def test_unusable_output_folder_fails_before_the_first_llm_call(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")
    chat = FakeChat()
    with pytest.raises(OSError):
        _generator(chat).run("x", song_title="a", output_dir=tmp_path / "file" / "sub")
    assert chat.calls == 0


def test_failed_scene_prompts_are_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        path = _generator(FakeChat(fail=(1,))).run("x", duration=timedelta(seconds=30), output_dir=tmp_path)
    assert "1 of 3" in caplog.text
    assert all(scene["kling_prompt"] for scene in json.loads(path.read_text(encoding="utf-8"))["scenes"])


def test_plan_is_saved_before_reporting_that_every_prompt_failed(tmp_path: Path) -> None:
    with pytest.raises(LLMError, match=r"untitled_music_video_plan\.json"):
        _generator(FakeChat(fail=(1, 2, 3))).run("x", duration=timedelta(seconds=30), output_dir=tmp_path)
    assert len(json.loads((tmp_path / "untitled_music_video_plan.json").read_text(encoding="utf-8"))["scenes"]) == 3

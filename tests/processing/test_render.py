"""Tests of the music video renderer: fake generators, real ffmpeg on tiny media."""

import json
import logging
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from apexmusic import media
from apexmusic.processing import render as render_module
from apexmusic.processing.render import MusicVideoRenderer, RenderReport

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
SIZE = (64, 48)
FPS = 8


def _plan(count: int = 3, seconds: float = 1.0, **metadata: object) -> dict:
    return {
        "metadata": {"duration": count * seconds, **metadata},
        "scenes": [
            {
                "sequence_number": i + 1,
                "timing": {"start": i * seconds, "end": (i + 1) * seconds, "duration": seconds},
                "description": f"description {i}",
                "kling_prompt": f"prompt {i}",
            }
            for i in range(count)
        ],
    }


class FakeVideo:
    """Stands in for ``apexmusic.llm.image.VideoGenerator``."""

    def __init__(self, fail: tuple[str, ...] = (), interrupt: str = "", model_id: str = "fake") -> None:
        self.fail = fail
        self.interrupt = interrupt
        self.model_id = model_id
        self.loaded = 0
        self.closed = 0
        self.calls: list[tuple[str, dict]] = []

    @property
    def pipeline(self) -> str:
        self.loaded += 1
        return "pipeline"

    def generate(self, prompt: str, **options: object) -> list[Image.Image]:
        self.calls.append((prompt, options))
        if prompt == self.interrupt:
            raise KeyboardInterrupt
        if prompt in self.fail:
            raise ValueError(f"cannot draw {prompt}")
        return [Image.new("RGB", (32, 32), (200, 40 * i, 0)) for i in range(4)]

    def frames_to_video(self, frames: list[Image.Image], path: Path) -> Path:
        return media.encode_frames(frames, path, fps=4)

    def close(self) -> None:
        self.closed += 1

    @property
    def prompts(self) -> list[str]:
        return [prompt for prompt, _ in self.calls]


class FakePicture:
    """What an image backend returns: JPEG bytes, whatever the file is called."""

    def save(self, path: Path) -> None:
        with Path(path).open("wb") as file:
            Image.new("RGB", (100, 60), "red").save(file, format="JPEG")


def _render(output: Path, video: FakeVideo, plan: dict | Path | None = None, **options: object) -> RenderReport:
    settings = {"size": SIZE, "fps": FPS} | options
    return MusicVideoRenderer(video).render(plan or _plan(), output, **settings)  # type: ignore[arg-type]


def _tone(path: Path, seconds: float) -> Path:
    media.run_ffmpeg(["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)])
    return path


def _streams(path: Path) -> dict[str, dict]:
    return {stream["codec_type"]: stream for stream in media.probe(path)["streams"]}


def _frame_count(path: Path) -> int:
    return int(_streams(path)["video"]["nb_frames"])


def _brightness(path: Path, second: float, folder: Path) -> float:
    media.run_ffmpeg(["-ss", str(second), "-i", str(path), "-frames:v", "1", str(folder / "frame.png")])
    with Image.open(folder / "frame.png") as frame:
        return max(high for _low, high in frame.convert("RGB").getextrema())  # type: ignore[misc]


def _clips(output: Path) -> list[str]:
    folder = output.with_name(f"{output.stem}_clips")
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_video_from_a_plan_file(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(_plan()), encoding="utf-8")
    output = tmp_path / "new folder" / "100% it's.mp4"
    video = FakeVideo()
    report = _render(output, video, plan)
    assert report == RenderReport(output=output, n_total=3, n_success=3, n_failed=0, failures=())
    assert _frame_count(output) == 24
    assert set(_streams(output)) == {"video"}
    assert (_streams(output)["video"]["width"], _streams(output)["video"]["height"]) == SIZE
    assert video.calls == [(f"prompt {i}", {"width": 64, "height": 48, "seed": None}) for i in range(3)]
    assert (video.loaded, video.closed) == (1, 1)
    assert [p.name for p in output.parent.iterdir()] == [output.name]


def test_audio_sets_the_length_and_scenes_are_scaled_to_it(tmp_path: Path) -> None:
    audio = _tone(tmp_path / "a.wav", 5.3)
    output = tmp_path / "v.mp4"
    _render(output, FakeVideo(), audio=audio, keep_clips=True)
    assert _frame_count(output) == round(5.3 * FPS)
    assert "audio" in _streams(output)
    counts = [_frame_count(tmp_path / "v_clips" / name) for name in _clips(output)]
    assert counts == [14, 14, 14]


def test_rounding_does_not_add_up(tmp_path: Path) -> None:
    shots = render_module.plan_frames([(i + 1) * 0.33 for i in range(100)], total=100.0, fps=16)
    assert sum(shots) == 1600
    assert set(shots) == {16}
    assert render_module.plan_frames([1.03, 2.06, 3.09], total=3.09, fps=16) == [16, 17, 16]


def test_stills(tmp_path: Path) -> None:
    calls: list[tuple[str, dict]] = []

    def draw(prompt: str, **options: object) -> FakePicture:
        calls.append((prompt, options))
        return FakePicture()

    video = FakeVideo()
    renderer = MusicVideoRenderer(video, draw, image_provider="gemini", image_model="m")
    report = renderer.render(_plan(2), tmp_path / "50%d.mp4", mode="stills", size=SIZE, fps=FPS)
    assert (report.n_success, _frame_count(report.output)) == (2, 16)
    assert calls[1] == ("prompt 1", {"provider": "gemini", "model": "m", "size": "64x48", "seed": None})
    assert video.loaded == 0


def test_stills_are_requested_in_a_size_diffusers_accepts(tmp_path: Path) -> None:
    sizes: list[str] = []

    def draw(_prompt: str, *, size: str, **_options: object) -> FakePicture:
        sizes.append(size)
        return FakePicture()

    output = tmp_path / "v.mp4"
    MusicVideoRenderer(image_generator=draw).render(_plan(1), output, mode="stills", size=(66, 48), fps=FPS)
    assert sizes == ["72x48"]
    assert _streams(output)["video"]["width"] == 66


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((832, 480), "1072x624"),
        ((1920, 1080), "1920x1088"),
        ((1280, 720), "1280x720"),
        ((480, 832), "624x1072"),
        (SIZE, "944x704"),
    ],
)
def test_stills_are_requested_in_a_size_openai_accepts(size: tuple[int, int], expected: str) -> None:
    assert render_module._still_size("openai", size) == expected
    width, height = map(int, expected.split("x"))
    assert (width % 16, height % 16, width * height >= 655_360) == (0, 0, True)


@pytest.mark.parametrize("source", ["argument", "alias", "environment", "configuration"])
def test_openai_is_recognised_wherever_it_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    sizes: list[str] = []

    def draw(_prompt: str, *, size: str, **_options: object) -> FakePicture:
        sizes.append(size)
        return FakePicture()

    if source == "environment":
        monkeypatch.setenv("LLMROUTER_IMAGE_PROVIDER", " OpenAI ")
    elif source == "configuration":
        Path(os.environ["LLMROUTER_CONFIG"]).write_text('[image]\nprovider = "openai"\n', encoding="utf-8")
    provider = {"argument": "openai", "alias": "gpt-image"}.get(source)
    renderer = MusicVideoRenderer(image_generator=draw, image_provider=provider)
    report = renderer.render(_plan(1), tmp_path / "v.mp4", mode="stills", size=SIZE, fps=FPS)
    assert sizes == ["944x704"]
    assert (_streams(report.output)["video"]["width"], _streams(report.output)["video"]["height"]) == SIZE


def test_the_argument_wins_over_openai_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLMROUTER_IMAGE_PROVIDER", "openai")
    assert render_module._still_size("diffusers", (832, 480)) == "832x480"


@pytest.mark.parametrize("variable", ["LLMROUTER_IMAGE_PROVIDER", "DIFFUSERS_IMAGE_MODEL"])
def test_stills_of_another_backend_are_not_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    prompts: list[str] = []

    def draw(prompt: str, **_options: object) -> FakePicture:
        prompts.append(prompt)
        return FakePicture()

    renderer = MusicVideoRenderer(image_generator=draw)
    for expected in (1, 1, 2):
        if expected == 2:
            monkeypatch.setenv(variable, "other")
        renderer.render(_plan(1), tmp_path / "v.mp4", mode="stills", size=SIZE, fps=FPS, keep_clips=True)
        assert len(prompts) == expected


def test_default_generators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apexmusic.llm import image

    calls: list[dict] = []

    def draw(_prompt: str, **options: object) -> FakePicture:
        calls.append(options)
        return FakePicture()

    video = FakeVideo()
    monkeypatch.setattr(image, "VideoGenerator", lambda: video)
    monkeypatch.setattr(image, "generate_image", draw)
    for mode in ("video", "stills"):
        MusicVideoRenderer().render(_plan(1), tmp_path / f"{mode}.mp4", mode=mode, size=SIZE, fps=FPS)
    assert (video.prompts, len(calls)) == (["prompt 0"], 1)


def test_description_replaces_a_missing_prompt(tmp_path: Path) -> None:
    plan = _plan()
    plan["scenes"][0]["kling_prompt"] = None
    plan["scenes"][1]["kling_prompt"] = " "
    del plan["scenes"][2]["kling_prompt"]
    video = FakeVideo()
    _render(tmp_path / "v.mp4", video, plan)
    assert video.prompts == ["description 0", "description 1", "description 2"]


def test_seeds_depend_only_on_the_seed_and_the_scene(tmp_path: Path) -> None:
    first, preview, other = FakeVideo(), FakeVideo(), FakeVideo()
    _render(tmp_path / "a.mp4", first, seed=7)
    _render(tmp_path / "b.mp4", preview, seed=7, max_scenes=2)
    _render(tmp_path / "c.mp4", other, seed=8)
    seeds = [options["seed"] for _, options in first.calls]
    assert len(set(seeds)) == 3
    assert all(isinstance(seed, int) and 0 <= seed < 2**31 for seed in seeds)
    assert [options["seed"] for _, options in preview.calls] == seeds[:2]
    assert not set(seeds) & {options["seed"] for _, options in other.calls}


def test_preview_keeps_the_timing_of_the_whole_song(tmp_path: Path) -> None:
    audio = _tone(tmp_path / "a.wav", 6)
    output = tmp_path / "v.mp4"
    report = _render(output, FakeVideo(), audio=audio, max_scenes=1)
    assert (report.n_total, _frame_count(output)) == (1, 16)
    assert media.probe_duration(output) == pytest.approx(2, abs=0.1)


def test_failed_scene_becomes_black_and_only_it_is_generated_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "v.mp4"
    report = _render(output, FakeVideo(fail=("prompt 1",)))
    assert (report.n_total, report.n_success, report.n_failed) == (3, 2, 1)
    assert report.failures == (("scene 2", "ValueError: cannot draw prompt 1"),)
    assert "scene 2" in caplog.text
    assert _frame_count(output) == 24
    assert _brightness(output, 1.5, tmp_path) < 30
    assert _brightness(output, 0.5, tmp_path) > 100
    assert len(_clips(output)) == 2

    retry = FakeVideo()
    assert _render(output, retry).n_failed == 0
    assert retry.prompts == ["prompt 1"]
    assert _brightness(output, 1.5, tmp_path) > 100
    assert _clips(output) == []


def test_nothing_is_written_when_every_scene_failed(tmp_path: Path) -> None:
    output = tmp_path / "v.mp4"
    output.write_text("previous")
    video = FakeVideo(fail=("prompt 0", "prompt 1", "prompt 2"))
    with pytest.raises(RuntimeError, match="cannot draw prompt 0"):
        _render(output, video)
    assert output.read_text() == "previous"
    assert video.closed == 1
    assert [p.name for p in tmp_path.iterdir()] == ["v.mp4"]


def test_interrupted_run_resumes(tmp_path: Path) -> None:
    output = tmp_path / "v.mp4"
    video = FakeVideo(interrupt="prompt 2")
    with pytest.raises(KeyboardInterrupt):
        _render(output, video)
    assert (video.closed, output.exists(), len(_clips(output))) == (1, False, 2)
    resumed = FakeVideo()
    assert _render(output, resumed).n_success == 3
    assert resumed.prompts == ["prompt 2"]


def test_half_written_clip_is_not_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "v.mp4"

    def _interrupted(_source: Path, target: Path, **_options: object) -> None:
        Path(target).write_text("half", encoding="utf-8")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(media, "fit_clip", _interrupted)
        with pytest.raises(KeyboardInterrupt):
            _render(output, FakeVideo())
    video = FakeVideo()
    assert _render(output, video).n_success == 3
    assert len(video.prompts) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["v.mp4"]


@pytest.mark.parametrize(
    "change", [{"seed": 1}, {"fps": 10}, {"size": (48, 64)}, {"prompt": "new"}, {"model": "other"}, {"seconds": 2.0}]
)
def test_kept_clips_are_reused_only_for_the_same_settings(tmp_path: Path, change: dict) -> None:
    output = tmp_path / "v.mp4"
    _render(output, FakeVideo(), keep_clips=True)
    unchanged = FakeVideo()
    _render(output, unchanged, keep_clips=True)
    assert (unchanged.loaded, unchanged.calls) == (0, [])

    change = dict(change)
    plan = _plan(seconds=change.pop("seconds", 1.0))
    plan["scenes"][0]["kling_prompt"] = change.pop("prompt", "prompt 0")
    video = FakeVideo(model_id=change.pop("model", "fake"))
    _render(output, video, plan, **change)
    assert len(video.calls) == (1 if plan["scenes"][0]["kling_prompt"] == "new" else 3)


def test_kept_clips_are_not_reused_after_a_video_setting_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _render(tmp_path / "v.mp4", FakeVideo(), keep_clips=True)
    monkeypatch.setenv("APEXMUSIC_VIDEO_STEPS", "5")
    video = FakeVideo()
    _render(tmp_path / "v.mp4", video, keep_clips=True)
    assert len(video.calls) == 3


def test_clip_that_cannot_be_deleted_does_not_fail_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unlink = Path.unlink

    def _locked(path: Path, *, missing_ok: bool = False) -> None:
        if path.parent.name == "v_clips" and ".partial" not in path.name:
            raise PermissionError("in use")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _locked)
    assert _render(tmp_path / "v.mp4", FakeVideo()).n_success == 3


def test_model_that_cannot_be_loaded_is_not_a_scene_failure(tmp_path: Path) -> None:
    class Missing(FakeVideo):
        @property
        def pipeline(self) -> str:
            raise OSError("no such model")

    video = Missing()
    with pytest.raises(OSError, match="no such model"):
        _render(tmp_path / "v.mp4", video)
    assert video.calls == []
    assert list(tmp_path.iterdir()) == []


def test_summary_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        _render(tmp_path / "v.mp4", FakeVideo())
    assert "3 ok, 0 failed" in caplog.text


def _broken(**changes: object) -> dict:
    plan = _plan()
    plan["scenes"][1] |= changes
    return plan


@pytest.mark.parametrize(
    "plan, options, message",
    [
        ([1], {}, "scenes"),
        ({"metadata": {"duration": 3}, "scenes": []}, {}, "scenes"),
        ({"metadata": {"duration": 3}, "scenes": ["x"]}, {}, "scene 1"),
        (_broken(timing=None), {}, "scene 2.*timing"),
        (_broken(timing={"end": "2"}), {}, "scene 2.*timing"),
        (_broken(timing={"end": True}), {}, "scene 2.*timing"),
        (_broken(timing={"end": float("nan")}), {}, "scene 2.*timing"),
        (_broken(timing={"end": 1.0}), {}, "scene 2.*timing"),
        (_broken(timing={"end": 1.01}), {}, "scene 2.*frame"),
        (_broken(kling_prompt="", description=None), {}, "scene 2.*prompt"),
        ({"scenes": _plan()["scenes"]}, {}, "duration"),
        (_plan(duration=0), {}, "duration"),
        (_plan(), {"mode": "film"}, "mode"),
        (_plan(), {"size": (65, 48)}, "size"),
        (_plan(), {"size": (0, 48)}, "size"),
        (_plan(), {"fps": 0}, "fps"),
        (_plan(), {"max_scenes": 0}, "max_scenes"),
        (_plan(), {"seed": -1}, "seed"),
    ],
)
def test_bad_input_fails_before_a_model_is_loaded(tmp_path: Path, plan: dict, options: dict, message: str) -> None:
    video = FakeVideo()
    with pytest.raises(ValueError, match=message):
        _render(tmp_path / "v.mp4", video, plan, **options)
    assert video.loaded == 0
    assert list(tmp_path.iterdir()) == []


def test_bad_files_fail_before_a_model_is_loaded(tmp_path: Path) -> None:
    video = FakeVideo()
    (tmp_path / "plan.json").write_text("{broken")
    with pytest.raises(ValueError, match=r"plan\.json"):
        _render(tmp_path / "v.mp4", video, tmp_path / "plan.json")
    with pytest.raises(FileNotFoundError):
        _render(tmp_path / "v.mp4", video, tmp_path / "missing.json")
    with pytest.raises(ValueError, match="mp4"):
        _render(tmp_path / "v.avi", video)
    (tmp_path / "folder.mp4").mkdir()
    with pytest.raises(ValueError, match="folder"):
        _render(tmp_path / "folder.mp4", video)
    with pytest.raises(media.MediaError, match="not found"):
        _render(tmp_path / "v.mp4", video, audio=tmp_path / "missing.mp3")
    silent = media.black_clip(tmp_path / "silent.mp4", frames=8, fps=8, size=SIZE)
    with pytest.raises(ValueError, match="no audio"):
        _render(tmp_path / "v.mp4", video, audio=silent)
    with pytest.raises(ValueError, match="same file"):
        _render(silent, video, audio=silent)
    assert video.loaded == 0
    assert silent.stat().st_size > 0


def test_missing_ffmpeg_is_noticed_before_a_model_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = FakeVideo()
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    with pytest.raises(media.MediaError, match="PATH"):
        _render(tmp_path / "v.mp4", video)
    assert video.loaded == 0

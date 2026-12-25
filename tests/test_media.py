"""Tests of the FFmpeg helpers (they run the real ffmpeg on tiny synthetic media)."""

import shutil
import subprocess  # noqa: S404
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from apexmusic import media
from apexmusic.common import parse_duration, parse_size, safe_filename

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
SIZE = (64, 48)


def _frames(count: int, size: tuple[int, int] = SIZE) -> list[Image.Image]:
    return [Image.new("RGB", size, (i * 20 % 256, 80, 160)) for i in range(count)]


def _tone(path: Path, seconds: float) -> Path:
    media.run_ffmpeg(["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)])
    return path


def _count(path: Path) -> int:
    command = ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0"]
    command += ["-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)]
    return int(subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip().strip(","))  # noqa: S603


def _streams(path: Path) -> dict[str, dict]:
    return {stream["codec_type"]: stream for stream in media.probe(path)["streams"]}


@pytest.mark.parametrize("seconds", [0.5, 5.0])
def test_encode_frames_keeps_every_frame_with_short_or_long_audio(tmp_path: Path, seconds: float) -> None:
    out = media.encode_frames(_frames(16), tmp_path / "new" / "a.mp4", fps=8, audio=_tone(tmp_path / "t.wav", seconds))
    assert _count(out) == 16
    assert media.probe_duration(out) == pytest.approx(2.0, abs=0.1)
    assert _streams(out)["audio"]["codec_name"] == "aac"


def test_encode_frames_pads_odd_sizes_and_rejects_nothing(tmp_path: Path) -> None:
    out = media.encode_frames(_frames(3, (65, 47)), tmp_path / "odd.mp4", fps=8)
    assert (_streams(out)["video"]["width"], _streams(out)["video"]["height"]) == (66, 48)
    with pytest.raises(ValueError, match="no frames"):
        media.encode_frames([], tmp_path / "none.mp4", fps=8)
    with pytest.raises(ValueError, match="fps"):
        media.encode_frames(_frames(1), tmp_path / "none.mp4", fps=0)


@pytest.mark.parametrize("frames", [5, 16, 100])
def test_fit_clip_has_the_exact_length(tmp_path: Path, frames: int) -> None:
    source = media.encode_frames(_frames(16), tmp_path / "s.mp4", fps=8)
    out = media.fit_clip(source, tmp_path / "f.mp4", frames=frames, fps=12, size=(80, 80))
    assert _count(out) == frames
    assert media.probe_duration(out) == pytest.approx(frames / 12, abs=0.05)
    assert _streams(out)["video"]["width"] == 80


def test_still_black_and_concat_with_awkward_names(tmp_path: Path) -> None:
    folder = tmp_path / "it's ação"
    folder.mkdir()
    picture = folder / "p.png"
    _frames(1, (90, 50))[0].save(picture)
    clips = [
        media.still_clip(picture, folder / "a'1.mp4", frames=12, fps=12, size=SIZE),
        media.black_clip(folder / "b.mp4", frames=7, fps=12, size=SIZE),
        media.fit_clip(folder / "a'1.mp4", folder / "c.mp4", frames=30, fps=12, size=SIZE),
    ]
    out = media.concat_clips(clips, folder / "out" / "joined.mp4", audio=_tone(tmp_path / "t.wav", 1))
    assert _count(out) == 49
    assert media.probe_duration(out) == pytest.approx(49 / 12, abs=0.1)
    assert "audio" in _streams(out)
    assert [p.name for p in out.parent.iterdir()] == ["joined.mp4"]


def _seen_colour(path: Path) -> list[int]:
    """Decode the middle of the first frame as BT.709, which players assume for HD."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1"]
    command += ["-vf", "scale=in_color_matrix=bt709,format=rgb24,crop=1:1", "-f", "rawvideo", "-"]
    return list(subprocess.run(command, capture_output=True, check=True).stdout)  # noqa: S603


def test_clips_are_bt709_and_say_so(tmp_path: Path) -> None:
    """Untagged HD video is taken for BT.709 by players and by the cartoonizer."""
    colour, size = (30, 180, 60), (1280, 720)
    picture = Image.new("RGB", size, colour)
    picture.save(tmp_path / "p.png")
    picture.save(tmp_path / "p.jpg", quality=95)
    encoded = media.encode_frames([picture] * 2, tmp_path / "encoded.mp4", fps=8)
    clips = [
        encoded,
        media.fit_clip(encoded, tmp_path / "cut.mp4", frames=2, fps=8, size=size),
        media.fit_clip(encoded, tmp_path / "looped.mp4", frames=5, fps=8, size=size),
        media.still_clip(tmp_path / "p.png", tmp_path / "png.mp4", frames=2, fps=8, size=size),
        media.still_clip(tmp_path / "p.jpg", tmp_path / "jpg.mp4", frames=2, fps=8, size=size),
    ]
    black = media.black_clip(tmp_path / "black.mp4", frames=2, fps=8, size=size)
    joined = media.concat_clips([*clips, black], tmp_path / "joined.mp4")
    for clip in [*clips, black, joined]:
        video = _streams(clip)["video"]
        tags = [video.get(key) for key in ("color_space", "color_primaries", "color_transfer", "color_range")]
        assert tags == ["bt709", "bt709", "bt709", "tv"], clip.name
        assert video["pix_fmt"] == "yuv420p"
        assert _seen_colour(clip) == pytest.approx((0, 0, 0) if clip == black else colour, abs=7), clip.name


def test_joined_video_is_kept_when_its_name_cannot_be_taken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = media.black_clip(tmp_path / "a.mp4", frames=3, fps=12, size=SIZE)
    target = tmp_path / "out" / "joined.mp4"
    target.parent.mkdir()
    target.write_bytes(b"earlier result")
    partial = target.with_name("joined.partial.mp4")
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    with pytest.raises(media.MediaError, match="ffmpeg failed"):
        media.concat_clips([broken], target)
    assert not partial.exists()
    monkeypatch.setattr(Path, "replace", MagicMock(side_effect=PermissionError("in use")))
    with pytest.raises(media.MediaError, match=r"cannot replace .*in use.*joined\.partial\.mp4"):
        media.concat_clips([clip], target)
    assert _count(partial) == 3
    assert target.read_bytes() == b"earlier result"


def test_failures_are_media_errors_with_a_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(media.MediaError, match="not found"):
        media.probe(tmp_path / "missing.mp4")
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    with pytest.raises(media.MediaError, match="cannot read"):
        media.probe_duration(broken)
    with pytest.raises(media.MediaError, match="ffmpeg failed"):
        media.run_ffmpeg(["-i", str(broken), str(tmp_path / "x.mp4")])
    with pytest.raises(ValueError, match="no clips"):
        media.concat_clips([], tmp_path / "x.mp4")
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    with pytest.raises(media.MediaError, match="PATH"):
        media.probe(broken)


@pytest.mark.parametrize(("value", "seconds"), [("4:00", 240), (90, 90), ("1:02:03", 3723), ("12.5", 12.5)])
def test_parse_duration(value: object, seconds: float) -> None:
    assert parse_duration(value) == seconds


@pytest.mark.parametrize("value", ["", "x", "0:00", "-3", None, "1:2:3:4", True, "nan", "inf"])
def test_parse_duration_rejects(value: object) -> None:
    with pytest.raises(ValueError, match="invalid duration"):
        parse_duration(value)


def test_parse_size_and_filename() -> None:
    assert parse_size("832x480") == (832, 480)
    for bad in ("832", "0x10", "axb", "-1x5"):
        with pytest.raises(ValueError, match="invalid size"):
            parse_size(bad)
    assert safe_filename('a: "b"?') == "a_b"
    assert safe_filename("con") == "_con"
    assert safe_filename(None) == "sample"

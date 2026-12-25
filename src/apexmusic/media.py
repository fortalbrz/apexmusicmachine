"""FFmpeg / FFprobe helpers used by image, video and music-video generation.

Every function is stateless (safe to call concurrently) and raises :class:`MediaError` with FFmpeg's own
message when a command fails. All clips are written with the same H.264 settings, so clips of one size and
frame rate can be joined by :func:`concat_clips` without re-encoding.
"""

import json
import logging
import shutil
import subprocess  # noqa: S404
import tempfile
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

_H264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
_AAC = ["-c:a", "aac", "-b:a", "192k"]
_EVEN = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
# ffmpeg converts RGB with the BT.601 matrix and does not say so, while players take untagged HD for BT.709.
_BT709 = (
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)


class MediaError(RuntimeError):
    """FFmpeg/FFprobe is missing, or could not read or write a file."""


def _tool(name: str) -> str:
    """Locate an FFmpeg executable.

    Args:
        name: ``ffmpeg`` or ``ffprobe``.

    Returns:
        The full path of the executable.

    Raises:
        MediaError: If it is not on PATH.
    """
    path = shutil.which(name)
    if path is None:
        raise MediaError(f"{name} was not found on PATH: install FFmpeg (https://ffmpeg.org/download.html)")
    return path


def run_ffmpeg(args: Sequence[str], *, stdin: bytes | None = None) -> None:
    """Run ``ffmpeg -y`` quietly.

    Args:
        args: Arguments after the global options (inputs, filters, codecs, output).
        stdin: Bytes piped to the process (for ``-i -``).

    Raises:
        MediaError: If FFmpeg is missing or exits with an error.
    """
    command = [_tool("ffmpeg"), "-hide_banner", "-nostats", "-loglevel", "error", "-y", *args]
    source: dict = {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}
    result = subprocess.run(command, capture_output=True, check=False, **source)  # noqa: S603
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-800:]
        raise MediaError(f"ffmpeg failed (exit code {result.returncode}): {detail}")


def probe(path: str | Path) -> dict:
    """Return FFprobe's ``format`` and ``streams`` description of a media file.

    Args:
        path: Audio or video file.

    Returns:
        The parsed JSON document.

    Raises:
        MediaError: If the file is missing or is not a media file.
    """
    if not Path(path).is_file():
        raise MediaError(f"media file not found: {path}")
    command = [_tool("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, check=False, stdin=subprocess.DEVNULL)  # noqa: S603
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-800:]
        raise MediaError(f"cannot read {path}: {detail}")
    return json.loads(result.stdout)


def probe_duration(path: str | Path) -> float:
    """Return the duration of an audio or video file in seconds.

    Args:
        path: Media file.

    Returns:
        A positive number of seconds.

    Raises:
        MediaError: If the file cannot be read or has no duration.
    """
    try:
        duration = float(probe(path)["format"]["duration"])
    except (KeyError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise MediaError(f"{path} has no duration: not an audio or video file?")
    return duration


def take_final_name(partial: Path, target: Path) -> None:
    """Move a finished file to its final name, replacing an earlier file.

    Args:
        partial: The finished file; it is kept when it cannot be moved.
        target: Its final name.

    Raises:
        MediaError: If the target cannot be replaced. Windows refuses it while another program has the file open.
    """
    try:
        partial.replace(target)
    except OSError as exc:
        reason = exc.strerror or exc
        raise MediaError(f"cannot replace {target} ({reason}); the finished video is in {partial}") from exc


def encode_frames(
    frames: Sequence[Image.Image], output: str | Path, *, fps: float, audio: str | Path | None = None
) -> Path:
    """Encode images as an H.264 MP4, optionally with a soundtrack.

    The picture decides the length: longer audio is cut, shorter audio simply ends earlier.

    Args:
        frames: Images in order; all are converted to the size of the first one.
        output: Target ``.mp4`` (missing folders are created).
        fps: Frames per second.
        audio: Optional audio file.

    Returns:
        The path written.

    Raises:
        ValueError: If there are no frames or ``fps`` is not positive.
    """
    if not frames:
        raise ValueError("there are no frames to encode")
    if fps <= 0:
        raise ValueError("fps must be positive")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    size = frames[0].size
    raw = b"".join((f if f.size == size else f.resize(size)).convert("RGB").tobytes() for f in frames)
    args = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-"]
    if audio is not None:
        args += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", *_AAC, "-t", f"{len(frames) / fps:.6f}"]
    run_ffmpeg([*args, "-vf", f"{_EVEN},{_BT709}", *_H264, str(target)], stdin=raw)
    return target


def _cover(width: int, height: int) -> str:
    """Build the filter that fills a frame completely, cropping what does not fit.

    Args:
        width: Target width.
        height: Target height.

    Returns:
        An FFmpeg filter chain.
    """
    return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"


def fit_clip(source: str | Path, output: str | Path, *, frames: int, fps: int, size: tuple[int, int]) -> Path:
    """Make a silent clip of exactly ``frames`` frames out of a video of any length.

    A longer source is cut. A shorter one plays forwards then backwards, repeatedly, which avoids visible jumps.

    Args:
        source: Input video.
        output: Target ``.mp4``.
        frames: Number of output frames.
        fps: Output frame rate.
        size: Output ``(width, height)``; both must be even.

    Returns:
        The path written.
    """
    chain = f"[0:v:0]fps={fps},{_cover(*size)}"
    if probe_duration(source) * fps < frames:
        chain += ",split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0,loop=loop=-1:size=32767:start=0"
    chain += f",setpts=N/({fps}*TB),{_BT709}[v]"
    args = ["-i", str(source), "-filter_complex", chain, "-map", "[v]", "-an", "-r", str(fps), "-frames:v", str(frames)]
    run_ffmpeg([*args, *_H264, str(output)])
    return Path(output)


def still_clip(image: str | Path, output: str | Path, *, frames: int, fps: int, size: tuple[int, int]) -> Path:
    """Animate a still picture with a slow zoom.

    Args:
        image: Input picture.
        output: Target ``.mp4``.
        frames: Number of output frames.
        fps: Output frame rate.
        size: Output ``(width, height)``; both must be even.

    Returns:
        The path written.
    """
    width, height = size
    # zoompan works on whole pixels: zooming an enlarged picture hides the resulting jitter.
    chain = (
        f"{_cover(width * 4, height * 4)},"
        f"zoompan=z='1+0.12*on/{frames}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d={frames}:s={width}x{height}:fps={fps},"
        f"{_BT709}"
    )
    run_ffmpeg(["-i", str(image), "-vf", chain, "-frames:v", str(frames), "-r", str(fps), *_H264, str(output)])
    return Path(output)


def black_clip(output: str | Path, *, frames: int, fps: int, size: tuple[int, int]) -> Path:
    """Write a black clip (stand-in for a scene that could not be generated).

    Args:
        output: Target ``.mp4``.
        frames: Number of output frames.
        fps: Output frame rate.
        size: Output ``(width, height)``; both must be even.

    Returns:
        The path written.
    """
    source = f"color=c=black:s={size[0]}x{size[1]}:r={fps}"
    run_ffmpeg(["-f", "lavfi", "-i", source, "-vf", _BT709, "-frames:v", str(frames), *_H264, str(output)])
    return Path(output)


def concat_clips(clips: Sequence[str | Path], output: str | Path, *, audio: str | Path | None = None) -> Path:
    """Join clips of identical size and frame rate, optionally with a soundtrack.

    A :class:`MediaError` says that the join failed, or that the target cannot be replaced: the joined file then stays
    beside it under the name in the message.

    Args:
        clips: Clips made by this module, in order.
        output: Target ``.mp4`` (missing folders are created); it is replaced only when the join succeeded.
        audio: Optional audio file; the picture decides the length.

    Returns:
        The path written.

    Raises:
        ValueError: If there are no clips.
    """
    if not clips:
        raise ValueError("there are no clips to join")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.partial{target.suffix or '.mp4'}")
    with tempfile.TemporaryDirectory() as folder:
        listing = Path(folder) / "clips.txt"
        # inside the quotes of the concat list a single quote is written as '\\''
        paths = [Path(clip).resolve().as_posix().replace("'", "'\\''") for clip in clips]
        listing.write_text("".join(f"file '{path}'\n" for path in paths), encoding="utf-8")
        args = ["-f", "concat", "-safe", "0", "-i", str(listing)]
        if audio is not None:
            length = sum(probe_duration(clip) for clip in clips)
            args += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", *_AAC, "-t", f"{length:.6f}"]
        try:
            run_ffmpeg([*args, "-c:v", "copy", "-movflags", "+faststart", str(partial)])
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    take_final_name(partial, target)
    return target

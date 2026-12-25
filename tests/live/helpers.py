"""Conditions, probes and checks shared by the live tests."""

import shutil
import subprocess  # noqa: S404
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from apexmusic import media

_GIB = 1024**3


def require_ffmpeg() -> None:
    """Skip the test when an FFmpeg tool is missing."""
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        pytest.skip(f"{' and '.join(missing)} not found on PATH")


def require_encoder(name: str) -> None:
    """Skip the test when the FFmpeg build has no such encoder.

    Args:
        name: FFmpeg encoder.
    """
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)  # noqa: S607
    if name not in listing.stdout.split():
        pytest.skip(f"this FFmpeg build has no {name} encoder")


def require_gpu(gib: float) -> None:
    """Skip the test without a CUDA GPU that has enough free memory. Call it before anything that loads a model.

    Args:
        gib: Free memory needed, an estimate from the size of the weights plus working memory.
    """
    import torch

    if not torch.cuda.is_available():
        pytest.skip(f"no CUDA GPU is available to torch {torch.__version__}")
    free = torch.cuda.mem_get_info()[0] / _GIB
    if free < gib:
        pytest.skip(f"needs about {gib:g} GiB of free GPU memory, only {free:.1f} GiB is free")


@contextmanager
def loading(model: str) -> Iterator[None]:
    """Skip the test when the weights cannot be downloaded or read; any other error is a failure.

    Args:
        model: Name of the model, for the message.

    Yields:
        Nothing.
    """
    try:
        yield
    except OSError as exc:  # also the errors of the Hugging Face hub, torch.hub and the network
        pytest.skip(f"the weights of {model} cannot be loaded: {type(exc).__name__}: {str(exc)[:300]}")


def load_image_model(model: str | None = None) -> str:
    """Load the local image model of pyllmrouter; it stays loaded for the calls that follow.

    Args:
        model: Hugging Face id; None is the default of the diffusers backend.

    Returns:
        The id of the model.
    """
    from pyllmrouter.providers.images import DiffusersImageGenerator

    backend = DiffusersImageGenerator(model)
    with loading(backend.model):
        backend._pipeline()
    return backend.model


def show(path: Path) -> None:
    """Print where a result is (visible with ``-s``).

    Args:
        path: The file.
    """
    sys.stdout.write(f"\nlive result: {path.resolve()}\n")


def landscape(size: tuple[int, int] = (512, 512)) -> Image.Image:
    """Paint a simple landscape to use as a reference: sky, sun and a hill.

    Args:
        size: Width and height.

    Returns:
        An RGB picture.
    """
    width, height = size
    y, x = np.mgrid[0:height, 0:width] / np.array([height, width]).reshape(2, 1, 1)
    picture = np.stack([90 + 120 * y, 140 + 60 * y, 230 - 60 * y], axis=-1)
    picture[(x - 0.75) ** 2 + (y - 0.2) ** 2 < 0.006] = (255, 240, 170)
    picture[y > 0.65 + 0.12 * np.sin(5 * x)] = (60, 120, 50)
    return Image.fromarray(picture.astype(np.uint8))


def contrast(picture: np.ndarray) -> float:
    """Measure how much a picture varies.

    Args:
        picture: Pixels from 0 to 255.

    Returns:
        Their standard deviation; 0 for a constant picture.
    """
    return float(picture.astype(np.float32).std())


def difference(first: np.ndarray, second: np.ndarray) -> float:
    """Compare two pictures or clips of the same shape.

    Args:
        first: Pixels from 0 to 255.
        second: The same number of pixels.

    Returns:
        The mean absolute difference.
    """
    assert first.shape == second.shape
    return float(np.abs(first.astype(np.int16) - second.astype(np.int16)).mean())


def decode(video: Path) -> np.ndarray:
    """Decode every frame of a video.

    Args:
        video: The file.

    Returns:
        ``uint8`` array of shape (frames, height, width, 3).
    """
    stream = next(s for s in media.probe(video)["streams"] if s["codec_type"] == "video")
    command = ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-fps_mode", "passthrough"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout  # noqa: S603
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, stream["height"], stream["width"], 3)


def check_video(video: Path, *, frames: int, size: tuple[int, int], fps: float, audio: bool) -> np.ndarray:
    """Check the real properties of a video: length, size, rate, soundtrack, and that it shows something that moves.

    Args:
        video: The file.
        frames: Expected number of frames.
        size: Expected width and height.
        fps: Expected frame rate.
        audio: Whether it must have a soundtrack, about as long as the picture.

    Returns:
        The decoded frames.
    """
    streams = {stream["codec_type"]: stream for stream in media.probe(video)["streams"]}
    assert (streams["video"]["width"], streams["video"]["height"]) == size
    assert float(Fraction(streams["video"]["avg_frame_rate"])) == pytest.approx(fps, rel=1e-3)
    assert float(streams["video"]["duration"]) == pytest.approx(frames / fps, abs=1.5 / fps)
    assert ("audio" in streams) == audio
    if audio:
        assert float(streams["audio"]["duration"]) == pytest.approx(frames / fps, abs=0.2)

    pictures = decode(video)
    assert len(pictures) == frames
    assert min(contrast(picture) for picture in pictures) > 5, "there is an empty frame"
    assert difference(pictures[0], pictures[-1]) > 0.5, "nothing moves"
    return pictures

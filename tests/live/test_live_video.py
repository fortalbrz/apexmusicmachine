"""Clips from real local models. The first run downloads the weights from Hugging Face (about 4 GB per model).

``APEXMUSIC_LIVE_VIDEO_MODEL`` and ``APEXMUSIC_LIVE_IMAGE_TO_VIDEO_MODEL`` choose other models.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from apexmusic import media
from apexmusic.llm.image import DEFAULT_IMAGE_MODEL, VideoGenerator
from apexmusic.processing.render import MusicVideoRenderer
from tests.live.helpers import (  # pyrefly: ignore[missing-import]  (the import root is src)
    check_video,
    difference,
    landscape,
    load_image_model,
    loading,
    require_ffmpeg,
    require_gpu,
    show,
)

pytestmark = [pytest.mark.live, pytest.mark.usefixtures("_free_gpu")]

# Its licence is CC-BY-NC 4.0, non-commercial: it is here because it is small, for tests only.
TEXT_MODEL = "ali-vilab/text-to-video-ms-1.7b"
IMAGE_MODEL = "stabilityai/stable-video-diffusion-img2vid"


def _generator(variable: str, default: str) -> VideoGenerator:
    """Create the generator of a test.

    Args:
        variable: Environment variable that names another model.
        default: Model used without it; it has fp16 weight files.

    Returns:
        A generator that has loaded nothing yet.
    """
    chosen = os.environ.get(variable, "").strip()
    return VideoGenerator(chosen or default, variant=None if chosen else "fp16")


def test_text_to_video(output_folder: Path) -> None:
    require_ffmpeg()
    require_gpu(4)
    with _generator("APEXMUSIC_LIVE_VIDEO_MODEL", TEXT_MODEL) as generator:
        with loading(generator.model_id):
            _ = generator.pipeline
        frames = generator.generate(
            "waves rolling onto a sandy beach at sunset",
            num_frames=16,
            num_inference_steps=15,
            width=256,
            height=256,
            seed=1,
        )
        path = generator.frames_to_video(frames, output_folder / "text_to_video.mp4")
        fps = generator.fps
    show(path)
    assert len(frames) >= 16
    check_video(path, frames=len(frames), size=frames[0].size, fps=fps, audio=False)


def test_image_to_video(output_folder: Path) -> None:
    require_ffmpeg()
    require_gpu(5)
    reference = landscape((512, 320))
    with _generator("APEXMUSIC_LIVE_IMAGE_TO_VIDEO_MODEL", IMAGE_MODEL) as generator:
        with loading(generator.model_id):
            _ = generator.pipeline
        frames = generator.generate(
            "clouds drifting over a green hill",  # Stable Video Diffusion looks at the picture only
            reference,
            num_inference_steps=12,
            width=512,
            height=320,
            seed=1,
        )
        path = generator.frames_to_video(frames, output_folder / "image_to_video.mp4")
        fps = generator.fps
    show(path)
    assert len(frames) > 1
    pictures = check_video(path, frames=len(frames), size=(512, 320), fps=fps, audio=False)
    original = np.asarray(reference)
    assert difference(pictures[-1], original) > 1, "the clip is a copy of the picture"
    assert difference(pictures[0], original) < difference(pictures[0], original[::-1]), "it ignores the picture"


def test_render_stills_with_sound(output_folder: Path) -> None:
    require_ffmpeg()
    require_gpu(3.5)
    model = load_image_model(DEFAULT_IMAGE_MODEL)
    tone = output_folder / "tone.wav"
    media.run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=330:duration=4", str(tone)])
    prompts = ("a lighthouse on a cliff in the morning, watercolour", "a red bicycle against a stone wall, watercolour")
    plan = {
        "metadata": {"duration": 4.0},
        "scenes": [
            {"timing": {"start": 2.0 * i, "end": 2.0 * (i + 1), "duration": 2.0}, "kling_prompt": prompt}
            for i, prompt in enumerate(prompts)
        ],
    }
    report = MusicVideoRenderer(image_provider="diffusers", image_model=model).render(
        plan, output_folder / "render_stills.mp4", audio=tone, mode="stills", size=(512, 512), fps=12, seed=1
    )
    show(report.output)
    assert (report.n_total, report.n_failed) == (2, 0), report.failures
    pictures = check_video(report.output, frames=48, size=(512, 512), fps=12, audio=True)
    assert difference(pictures[23], pictures[24]) > 5, "both scenes show the same picture"
    assert difference(pictures[0], pictures[23]) > 0.5, "the picture does not move"

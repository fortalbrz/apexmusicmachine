"""Turn a music video plan (see :mod:`apexmusic.processing.video`) into a finished MP4."""

import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, Protocol, TypeGuard

import pyllmrouter
from numpy.random import SeedSequence
from PIL import Image

from apexmusic import config, media

logger = logging.getLogger(__name__)


class VideoBackend(Protocol):
    """The part of :class:`apexmusic.llm.image.VideoGenerator` used here."""

    @property
    def model_id(self) -> str:
        """Name of the model (part of the clip file names)."""
        ...

    @property
    def pipeline(self) -> Any:
        """The model, loaded on first access."""
        ...

    def generate(self, prompt: str, *, height: int, width: int, seed: int | None) -> list[Image.Image]:
        """Generate the frames of a short clip."""
        ...

    def frames_to_video(self, frames: list[Image.Image], path: Path, /) -> Path:
        """Write frames as a video at the frame rate of the model."""
        ...

    def close(self) -> None:
        """Free the model."""
        ...


@dataclass(frozen=True)
class RenderReport:
    """Result of a render.

    Attributes:
        output: The video written.
        n_total: Number of scenes in it.
        n_success: Scenes with a generated clip.
        n_failed: Scenes shown as black.
        failures: ``("scene <number>", reason)`` for each failed scene.
    """

    output: Path
    n_total: int
    n_success: int
    n_failed: int
    failures: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Shot:
    """One scene, ready to be generated."""

    name: str
    prompt: str
    frames: int
    seed: int | None
    clip: Path


def _default_video_generator() -> VideoBackend:
    """Create the default video generator (nothing is loaded yet).

    Returns:
        The generator.
    """
    from apexmusic.llm.image import VideoGenerator

    return VideoGenerator()


def _generate_image(prompt: str, **options: Any) -> Any:
    """Draw a picture with the default image backend.

    Args:
        prompt: What to draw.
        **options: ``provider``, ``model``, ``size`` and ``seed``.

    Returns:
        An object with ``save(path)``.
    """
    from apexmusic.llm.image import generate_image

    return generate_image(prompt, **options)


def _image_settings() -> list[Any]:
    """Collect the settings outside this program that choose the image backend and its model.

    Returns:
        Environment variables and the ``[image]`` table of the router's configuration.
    """
    names = sorted(name for name in os.environ if name.upper().endswith(("_IMAGE_PROVIDER", "_IMAGE_MODEL")))
    return [[(name, os.environ[name]) for name in names], asdict(pyllmrouter.load_config().image)]


def _video_settings() -> list[Any]:
    """Collect the settings that change what the video model generates.

    Returns:
        The settings that have a value, in one dictionary; nothing when all are left to the model.
    """
    names = ("variant", "frames", "steps", "guidance")
    chosen = {name: config.value(f"video.{name}") for name in names}
    chosen = {name: setting for name, setting in chosen.items() if setting is not None}
    return [chosen] if chosen else []


def _still_size(provider: str | None, size: tuple[int, int]) -> str:
    """Choose the size of a picture that will fill the video.

    Args:
        provider: Image backend; blank uses the configured one, like :func:`apexmusic.llm.image.generate_image`.
        size: Width and height of the video.

    Returns:
        ``WIDTHxHEIGHT``, at least the size of the video, that the backend accepts.
    """
    chosen = (
        (provider or "").strip()
        or os.environ.get("LLMROUTER_IMAGE_PROVIDER", "").strip()
        or pyllmrouter.load_config().image.provider
    )
    step, scale = 8, 1.0  # diffusers needs multiples of 8
    if chosen.lower() in {"openai", "gpt-image"}:  # multiples of 16, with at least 655,360 pixels
        step, scale = 16, max(1.0, math.sqrt(655_360 / math.prod(size)))
    width, height = (math.ceil(side * scale / step) * step for side in size)
    return f"{width}x{height}"


def plan_frames(ends: Sequence[float], *, total: float, fps: int) -> list[int]:
    """Convert scene end times into frame counts that add up to the length of the video.

    The times are scaled so that the last scene ends at ``total``. Each count is the difference of two rounded
    boundaries, so rounding errors never accumulate.

    Args:
        ends: End time of each scene in seconds, increasing.
        total: Length of the video in seconds.
        fps: Frames per second.

    Returns:
        The number of frames of each scene.
    """
    bounds = [0, *(round(end / ends[-1] * total * fps) for end in ends)]
    return [after - before for before, after in pairwise(bounds)]


def _is_positive(value: object) -> TypeGuard[float]:
    """Tell whether a JSON value is a finite number above zero.

    Args:
        value: Parsed JSON value.

    Returns:
        True for such a number.
    """
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _read_plan(plan: str | Path | Mapping[str, Any]) -> tuple[list[tuple[str, float]], float | None]:
    """Load and check a plan.

    Args:
        plan: The plan or the path of its JSON file.

    Returns:
        The prompt and end time of each scene, and the song duration if the plan has a valid one.

    Raises:
        ValueError: If the plan is not usable.
    """
    data: Any = plan
    if isinstance(plan, str | Path):
        try:
            data = json.loads(Path(plan).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"{plan} is not a valid JSON file: {exc}") from exc
    raw = data.get("scenes") if isinstance(data, Mapping) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError("the plan has no scenes: not a music video plan?")
    scenes: list[tuple[str, float]] = []
    previous = 0.0
    for number, scene in enumerate(raw, 1):
        timing = scene.get("timing") if isinstance(scene, Mapping) else None
        end = timing.get("end") if isinstance(timing, Mapping) else None
        if not _is_positive(end) or end <= previous:
            raise ValueError(f"scene {number} of the plan: timing.end must be a number of seconds after {previous:g}")
        texts = (scene.get("kling_prompt"), scene.get("description"))
        prompt = next((text.strip() for text in texts if isinstance(text, str) and text.strip()), None)
        if prompt is None:
            raise ValueError(f"scene {number} of the plan has neither a kling_prompt nor a description")
        scenes.append((prompt, end))
        previous = end
    metadata = data.get("metadata")
    duration = metadata.get("duration") if isinstance(metadata, Mapping) else None
    return scenes, duration if _is_positive(duration) else None


def _check_options(output: Path, mode: str, size: tuple[int, int], fps: int, max_scenes: int | None) -> None:
    """Reject settings that cannot work.

    Args:
        output: Target file.
        mode: Kind of clips.
        size: Width and height.
        fps: Frame rate.
        max_scenes: Scene limit.

    Raises:
        ValueError: If a setting is invalid.
    """
    if mode not in {"video", "stills"}:
        raise ValueError(f"invalid mode {mode!r}: use 'video' or 'stills'")
    if min(size) <= 0 or any(side % 2 for side in size):
        raise ValueError(f"invalid size {size[0]}x{size[1]}: both sides must be positive and even")
    if fps < 1:
        raise ValueError("fps must be at least 1")
    if max_scenes is not None and max_scenes < 1:
        raise ValueError("max_scenes must be at least 1")
    if output.suffix.lower() != ".mp4":
        raise ValueError(f"the output must be an .mp4 file, not {output}")
    if output.is_dir():
        raise ValueError(f"the output {output} is a folder")


def _audio_duration(audio: Path, output: Path) -> float:
    """Check the soundtrack and measure it.

    Args:
        audio: Audio file.
        output: Target file.

    Returns:
        Seconds.

    Raises:
        ValueError: If there is no sound in it, or the output would overwrite it.
    """
    duration = media.probe_duration(audio)
    if audio.resolve() == output.resolve():
        raise ValueError(f"the audio and the output are the same file: {audio}")
    if not any(stream.get("codec_type") == "audio" for stream in media.probe(audio)["streams"]):
        raise ValueError(f"{audio} has no audio stream")
    return duration


def _delete(clips: Sequence[Path]) -> None:
    """Delete clips that are no longer needed.

    Args:
        clips: Files; one that is in use is left behind, since the video is already finished.
    """
    for clip in clips:
        try:
            clip.unlink()
        except OSError as exc:
            logger.warning("Cannot delete %s: %s", clip, exc)


class MusicVideoRenderer:
    """Render the scenes of a plan one by one and join them, with the song as the soundtrack.

    The video model is loaded only when a clip is missing, and freed when the clips are made.
    """

    def __init__(
        self,
        video_generator: VideoBackend | None = None,
        image_generator: Callable[..., Any] | None = None,
        *,
        image_provider: str | None = None,
        image_model: str | None = None,
    ) -> None:
        """Choose the generators.

        Args:
            video_generator: Generator for ``mode="video"`` (default: ``apexmusic.llm.image.VideoGenerator()``).
            image_generator: Replacement for :func:`apexmusic.llm.image.generate_image`.
            image_provider: Image backend for ``mode="stills"``.
            image_model: Model of that backend.
        """
        self._video = video_generator
        self._draw = image_generator or _generate_image
        self.image_provider = image_provider
        self.image_model = image_model

    def render(
        self,
        plan: str | Path | Mapping[str, Any],
        output: str | Path,
        *,
        audio: str | Path | None = None,
        mode: Literal["video", "stills"] = "video",
        size: tuple[int, int] = (832, 480),
        fps: int = 16,
        seed: int | None = None,
        max_scenes: int | None = None,
        keep_clips: bool = False,
    ) -> RenderReport:
        """Render a plan.

        Finished clips are kept in ``<output name>_clips`` next to the output, so calling this again after an
        interruption or a failed scene generates only what is missing. A complete run deletes the clips it used;
        clips made with other settings stay there.

        Args:
            plan: Plan, or the path of its JSON file.
            output: Target ``.mp4`` (missing folders are created).
            audio: Soundtrack. Its length is the length of the video; without it the plan's duration is used.
            mode: ``"video"`` generates moving clips, ``"stills"`` slowly zooms into one picture per scene.
            size: ``(width, height)`` of the video.
            fps: Frames per second of the video.
            seed: Makes the result reproducible; every scene gets its own seed from it.
            max_scenes: Render only the first scenes, each as long as in the full video.
            keep_clips: Keep the clips of a complete run too.

        Returns:
            What was rendered; failed scenes are black.

        Raises:
            ValueError: If the plan or a setting is invalid.
            RuntimeError: If every scene failed. FFmpeg problems raise its subclass ``MediaError``.
        """
        target = Path(output)
        _check_options(target, mode, size, fps, max_scenes)
        scenes, duration = _read_plan(plan)
        if audio is not None:
            duration = _audio_duration(Path(audio), target)
        if duration is None:
            raise ValueError("the plan has no valid metadata.duration: give the audio file instead")

        video = (self._video or _default_video_generator()) if mode == "video" else None
        work = target.with_name(f"{target.stem}_clips")
        ends = [end for _, end in scenes]
        generator = (
            [video.model_id, *_video_settings()]
            if video
            else [self.image_provider, self.image_model, _image_settings()]
        )
        style = {"mode": mode, "generator": generator, "size": size, "fps": fps}
        shots = self._shots([p for p, _ in scenes], plan_frames(ends, total=duration, fps=fps), work, seed, style)
        shots = shots[:max_scenes]

        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            # Try FFmpeg with these settings now: finding out after generating a clip would be expensive.
            media.probe_duration(media.black_clip(temp / "check.mp4", frames=1, fps=fps, size=size))
            work.mkdir(parents=True, exist_ok=True)
            try:
                failures = self._generate(shots, temp, video, size=size, fps=fps)
                if len(failures) == len(shots):
                    raise RuntimeError(f"all {len(shots)} scenes failed; the first error was {failures['scene 1']}")
                clips = [
                    media.black_clip(temp / f"black_{shot.clip.name}", frames=shot.frames, fps=fps, size=size)
                    if shot.name in failures
                    else shot.clip
                    for shot in shots
                ]
                media.concat_clips(clips, target, audio=audio)
                if not failures and not keep_clips:
                    _delete([shot.clip for shot in shots])
            finally:
                try:
                    work.rmdir()
                except OSError:  # it holds clips
                    logger.info("There are clips in %s", work)

        report = RenderReport(target, len(shots), len(shots) - len(failures), len(failures), tuple(failures.items()))
        logger.info("Render complete: %d ok, %d failed. Video: %s", report.n_success, report.n_failed, target)
        return report

    def _shots(
        self, prompts: Sequence[str], frames: Sequence[int], work: Path, seed: int | None, style: Mapping[str, Any]
    ) -> list[_Shot]:
        """Decide the seed and the clip file of each scene.

        Args:
            prompts: Prompt of each scene.
            frames: Number of frames of each scene.
            work: Folder of the clips.
            seed: Seed of the video.
            style: Everything else that affects every clip, with the frame rate as ``fps``.

        Returns:
            All scenes in order.

        Raises:
            ValueError: If the seed is negative or a scene has no frames.
        """
        if seed is not None and seed < 0:
            raise ValueError("the seed must not be negative")
        shots: list[_Shot] = []
        for index, (prompt, count) in enumerate(zip(prompts, frames, strict=True)):
            name = f"scene {index + 1}"
            if count < 1:
                raise ValueError(f"{name} of the plan is shorter than one frame at {style['fps']} fps")
            own = None if seed is None else int(SeedSequence(seed, spawn_key=(index,)).generate_state(1)[0] >> 1)
            # The name holds everything that affects the clip: a changed setting never reuses an old one.
            identity = json.dumps([style, prompt, own, count])
            digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
            shots.append(_Shot(name, prompt, count, own, work / f"{index + 1:04d}_{digest}.mp4"))
        return shots

    def _generate(
        self, shots: Sequence[_Shot], temp: Path, video: VideoBackend | None, *, size: tuple[int, int], fps: int
    ) -> dict[str, str]:
        """Make the clips that do not exist yet.

        Args:
            shots: Scenes in order.
            temp: Folder for intermediate files.
            video: Video generator; ``None`` makes still pictures.
            size: Width and height.
            fps: Frame rate.

        Returns:
            The reason of each failure by scene name.
        """
        missing = [shot for shot in shots if not shot.clip.exists()]
        if len(missing) < len(shots):
            logger.info("Reusing %d finished clips", len(shots) - len(missing))
        failures: dict[str, str] = {}
        try:
            if missing and video is not None:
                _ = video.pipeline  # a model that cannot be loaded is an error of the run, not of each scene
            for position, shot in enumerate(missing, 1):
                logger.info("Generating %s (%d of %d)", shot.name, position, len(missing))
                try:
                    self._make_clip(shot, video, temp, size=size, fps=fps)
                except Exception as exc:
                    logger.exception("%s failed; it will be black", shot.name)
                    failures[shot.name] = f"{type(exc).__name__}: {exc}"
        finally:
            if video is not None:
                video.close()
        return failures

    def _make_clip(
        self, shot: _Shot, video: VideoBackend | None, temp: Path, *, size: tuple[int, int], fps: int
    ) -> None:
        """Generate one clip; the file appears under its final name only when it is complete.

        Args:
            shot: The scene.
            video: Video generator; ``None`` makes a still picture.
            temp: Folder for intermediate files.
            size: Width and height.
            fps: Frame rate.
        """
        width, height = size
        partial = shot.clip.with_suffix(".partial.mp4")
        try:
            if video is not None:
                pictures = video.generate(shot.prompt, height=height, width=width, seed=shot.seed)
                source = video.frames_to_video(pictures, temp / "source.mp4")
                media.fit_clip(source, partial, frames=shot.frames, fps=fps, size=size)
            else:
                picture = self._draw(
                    shot.prompt,
                    provider=self.image_provider,
                    model=self.image_model,
                    size=_still_size(self.image_provider, size),
                    seed=shot.seed,
                )
                picture.save(temp / "source.png")
                media.still_clip(temp / "source.png", partial, frames=shot.frames, fps=fps, size=size)
            partial.replace(shot.clip)
        finally:
            partial.unlink(missing_ok=True)

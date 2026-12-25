#!/usr/bin/env python3
"""Image and video generation.

_ __ ___   _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package

- :func:`generate_image`: one image from a prompt with any ``pyllmrouter`` image backend (cloud or local).
- :class:`ImageGenerator`: local Stable Diffusion, with optional reference images.
- :class:`VideoGenerator`: local text-to-video and image-to-video with a Hugging Face diffusers model.

``torch`` and ``diffusers`` are imported, and models are loaded, only when they are first needed. The generators
keep their models in memory: use them as context managers, or call ``close()``, before loading another model.

Environment:
    LLMROUTER_IMAGE_PROVIDER: Backend of :func:`generate_image`; ``auto`` lets the router choose.
    APEXMUSIC_VIDEO_MODEL: Hugging Face id (or local folder) used by :class:`VideoGenerator`.

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

from __future__ import annotations

import gc
import inspect
import logging
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pyllmrouter
from PIL import Image, ImageOps

from apexmusic import config
from apexmusic.constants import DEFAULT_IMAGE_PROVIDER
from apexmusic.media import encode_frames

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Self

    import torch

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_VIDEO_MODEL = "Efficient-Large-Model/SANA-Video_2B_480p_diffusers"

OFFLOAD_MODES = ("auto", "none", "model", "sequential")

_GIB = 1024**3


#: Setting with the model of each image backend, for every name the router accepts.
_IMAGE_MODEL_SETTINGS = {
    "diffusers": "image.diffusers_model",
    "gemini": "image.gemini_model",
    "openai": "image.openai_model",
    "gpt-image": "image.openai_model",
}


def generate_image(
    prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    size: str | None = None,
    seed: int | None = None,
) -> pyllmrouter.GeneratedImage:
    """Generate one image with a ``pyllmrouter`` backend.

    The backend is the argument, else ``LLMROUTER_IMAGE_PROVIDER``, else ``[image] provider`` of the router's
    configuration file, else the local ``diffusers``. ``auto`` means the router's own selection. A blank prompt, an
    unknown or unusable backend and a failed generation raise :class:`pyllmrouter.LLMError`.

    Args:
        prompt: What to draw.
        provider: ``diffusers``, ``gemini``, ``openai``, ``antigravity``, ``claude``, ``codex`` or ``auto``.
        model: Model id for the backend; ``None`` uses the environment variable, then the router's setting.
        size: ``"WIDTHxHEIGHT"`` where the backend supports it.
        seed: Random seed (diffusers only).

    Returns:
        The encoded image; write it with its ``save(path)``.
    """
    chosen = (
        (provider or "").strip()
        or os.environ.get("LLMROUTER_IMAGE_PROVIDER", "").strip()
        or pyllmrouter.load_config().image.provider
        or DEFAULT_IMAGE_PROVIDER
    )
    setting = _IMAGE_MODEL_SETTINGS.get(chosen.lower())
    if setting and not (model or "").strip():  # the router would prefer its configuration file to the variable
        model = config.value(setting)
    return pyllmrouter.generate_image(prompt, chosen, model, size=size, seed=seed)


def _load_reference(source: str | Path | Image.Image) -> Image.Image:
    """Read a reference picture the way a viewer shows it.

    Args:
        source: Path or image.

    Returns:
        An RGB image with its EXIF orientation applied.
    """
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    with Image.open(source) as picture:
        return ImageOps.exif_transpose(picture).convert("RGB")


def _generator(seed: int | None) -> torch.Generator | None:
    """Create a private random generator, so the global one is left alone.

    Args:
        seed: Seed, or ``None`` for random output.

    Returns:
        A CPU generator (diffusers then draws the same noise whatever the device), or ``None``.
    """
    import torch

    return None if seed is None else torch.Generator("cpu").manual_seed(seed)


class _LocalGenerator:
    """Device choice and life cycle shared by the local generators."""

    def __init__(self, device: str | None) -> None:
        """Choose the device.

        Args:
            device: Torch device; ``None`` uses CUDA when available.
        """
        import torch

        self.device = str(device) if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipelines: dict[str, Any] = {}

    def close(self) -> None:
        """Drop the loaded models and free the GPU memory. The generator loads them again if it is used again."""
        import torch

        self._pipelines.clear()
        gc.collect()  # offloading hooks keep reference cycles
        torch.cuda.empty_cache()

    def __enter__(self) -> Self:
        """Enter the context.

        Returns:
            The generator itself.
        """
        return self

    def __exit__(self, *_: object) -> None:
        """Release the models."""
        self.close()


class ImageGenerator(_LocalGenerator):
    """Generate images with a local Stable Diffusion model.

    Supports text-to-image generation, with optional reference images
    for guided/conditional generation.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_IMAGE_MODEL,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        enable_attention_slicing: bool = False,
    ):
        """Initialize the ImageGenerator. The model is loaded on first use.

        Args:
            model_id: Hugging Face model ID for Stable Diffusion
            device: Device to run inference on ("cuda" or "cpu"); None uses CUDA when available
            dtype: Data type for inference; None is float16 on CUDA and float32 elsewhere
            enable_attention_slicing: Save memory at the cost of speed (it replaces PyTorch's own efficient attention)
        """
        import torch

        super().__init__(device)
        self.model_id = model_id
        self.dtype = dtype or (torch.float16 if self.device.startswith("cuda") else torch.float32)
        self.enable_attention_slicing = enable_attention_slicing

    @property
    def txt2img_pipeline(self) -> Any:
        """The text-to-image pipeline (loaded on first access)."""
        if "text" not in self._pipelines:
            from diffusers import StableDiffusionPipeline

            logger.info("loading image model %s on %s", self.model_id, self.device)
            pipeline: Any = StableDiffusionPipeline.from_pretrained(self.model_id, torch_dtype=self.dtype)
            pipeline.to(self.device)
            if self.enable_attention_slicing:
                pipeline.enable_attention_slicing()
            self._pipelines["text"] = pipeline
        return self._pipelines["text"]

    @property
    def img2img_pipeline(self) -> Any:
        """The image-to-image pipeline; it shares the weights of the text-to-image one."""
        if "image" not in self._pipelines:
            from diffusers import StableDiffusionImg2ImgPipeline

            pipeline_class: Any = StableDiffusionImg2ImgPipeline
            # without torch_dtype, from_pipe converts the shared weights to float32
            self._pipelines["image"] = pipeline_class.from_pipe(self.txt2img_pipeline, torch_dtype=self.dtype)
        return self._pipelines["image"]

    def generate_from_prompt(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Generate images from a text prompt.

        Args:
            prompt: Text description of the image to generate
            negative_prompt: Description of what NOT to include in the image
            height: Height of generated image in pixels
            width: Width of generated image in pixels
            num_inference_steps: Number of denoising steps (higher = better quality, slower)
            guidance_scale: Strength of prompt guidance (higher = follow prompt more closely)
            num_images_per_prompt: Number of images to generate per prompt
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects
        """
        return self.txt2img_pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images_per_prompt,
            generator=_generator(seed),
        ).images

    def generate_from_reference(
        self,
        prompt: str,
        reference_image: str | Path | Image.Image,
        negative_prompt: str | None = None,
        strength: float = 0.75,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: int | None = None,
        max_side: int = 512,
    ) -> list[Image.Image]:
        """Generate images using a reference image and text prompt.

        The reference image guides the generation process, with strength
        controlling how much the output resembles the reference.

        Args:
            prompt: Text description of the image to generate
            reference_image: Path to reference image or PIL Image object
            negative_prompt: Description of what NOT to include
            strength: How much to transform the reference (0.0-1.0, higher = more transformation); the reference comes
                back unchanged when it leaves less than one step to run
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            num_images_per_prompt: Number of images to generate
            seed: Random seed for reproducibility
            max_side: A larger reference is reduced to this longest side, keeping its proportions

        Returns:
            List of PIL Image objects
        """
        picture = _load_reference(reference_image)
        scale = min(1.0, max_side / max(picture.size))
        width, height = (max(8, int(side * scale) // 8 * 8) for side in picture.size)
        picture = picture.resize((width, height))
        if int(num_inference_steps * strength) < 1:  # diffusers would have no step to run, and most schedulers fail
            return [picture.copy() for _ in range(num_images_per_prompt)]
        return self.img2img_pipeline(
            prompt=prompt,
            image=picture,
            negative_prompt=negative_prompt,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images_per_prompt,
            generator=_generator(seed),
        ).images

    def generate(
        self,
        prompt: str,
        reference_images: Sequence[str | Path | Image.Image] | None = None,
        negative_prompt: str | None = None,
        height: int = 512,
        width: int = 512,
        strength: float = 0.75,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Generate images with optional reference images.

        Automatically selects between text-to-image and image-to-image generation
        based on whether reference images are provided.

        Args:
            prompt: Text description of the image
            reference_images: Optional list of reference images for guided generation
            negative_prompt: Description of what NOT to include
            height: Height of generated image
            width: Width of generated image; with references, the larger of both limits the longest side
            strength: Transformation strength for reference-based generation
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            num_images_per_prompt: Number of images to generate
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects
        """
        if not reference_images:
            return self.generate_from_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=num_images_per_prompt,
                seed=seed,
            )
        images: list[Image.Image] = []
        for reference in reference_images:
            images += self.generate_from_reference(
                prompt=prompt,
                reference_image=reference,
                negative_prompt=negative_prompt,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=num_images_per_prompt,
                seed=seed,
                max_side=max(height, width),
            )
        return images


@dataclass(frozen=True)
class _VideoPreset:
    """How to run one family of video models. ``None`` leaves a value to the pipeline.

    Attributes:
        fps: Frame rate the model was trained for.
        width: Default width.
        height: Default height.
        frames: Default number of frames.
        steps: Default number of denoising steps.
        guidance: Default guidance scale.
        size_multiple: Width and height must be multiples of this.
        frame_step: The number of frames must be ``k * frame_step + 1``.
        frames_argument: Name of the pipeline's frame count argument.
        dtype: Precision of the weights on a GPU.
        vae_float32: Whether the VAE needs float32 whatever ``dtype`` is.
        image_class: Pipeline that animates a reference image with the same weights.
        prompt_suffix: Text the model expects after every prompt.
        prompt_tokens: The pipeline cuts longer prompts, which would lose the suffix.
        decode_chunk_size: Frames decoded at once, for pipelines with that argument.
    """

    fps: int
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    steps: int | None = None
    guidance: float | None = None
    size_multiple: int = 32
    frame_step: int = 1
    frames_argument: str = "num_frames"
    dtype: str = "bfloat16"
    vae_float32: bool = False
    image_class: str | None = None
    prompt_suffix: str = ""
    prompt_tokens: int = 0
    decode_chunk_size: int | None = None


#: Presets by the pipeline class named in the model's ``model_index.json``.
_VIDEO_PRESETS: Mapping[str, _VideoPreset] = MappingProxyType(
    {
        "SanaVideoPipeline": _VideoPreset(
            fps=16,
            width=832,
            height=480,
            frames=81,
            steps=50,
            guidance=6.0,
            frame_step=4,
            frames_argument="frames",
            vae_float32=True,
            image_class="SanaImageToVideoPipeline",
            prompt_suffix=" motion score: 30.",
            prompt_tokens=298,  # max_sequence_length - 2
        ),
        # Wan 2.1 text-to-video weights cannot take an image; the image-to-video repositories are separate models
        "WanPipeline": _VideoPreset(
            fps=16,
            width=832,
            height=480,
            frames=81,
            steps=50,
            guidance=5.0,
            size_multiple=16,
            frame_step=4,
            vae_float32=True,
        ),
        "WanImageToVideoPipeline": _VideoPreset(
            fps=16,
            width=832,
            height=480,
            frames=81,
            steps=50,
            guidance=5.0,
            size_multiple=16,
            frame_step=4,
            vae_float32=True,
        ),
        "LTXPipeline": _VideoPreset(
            fps=25,
            width=704,
            height=512,
            frames=161,
            steps=50,
            guidance=3.0,
            frame_step=8,
            image_class="LTXImageToVideoPipeline",
        ),
        "CogVideoXPipeline": _VideoPreset(
            fps=8,
            width=720,
            height=480,
            frames=49,
            steps=50,
            guidance=6.0,
            size_multiple=16,
            frame_step=4,
            dtype="float16",
        ),
        # the number of frames (14, or 25 for "xt") comes from the weights
        "StableVideoDiffusionPipeline": _VideoPreset(
            fps=7, width=1024, height=576, steps=25, size_multiple=8, dtype="float16", decode_chunk_size=2
        ),
        "TextToVideoSDPipeline": _VideoPreset(
            fps=8, width=256, height=256, frames=16, steps=25, guidance=9.0, size_multiple=8, dtype="float16"
        ),
    }
)


def _parameters(pipeline_class: type) -> Mapping[str, inspect.Parameter]:
    """List the arguments a pipeline accepts.

    Args:
        pipeline_class: A diffusers pipeline class.

    Returns:
        The parameters of its ``__call__``.
    """
    return inspect.signature(pipeline_class.__call__).parameters


def _preset_for(pipeline_class: type) -> _VideoPreset:
    """Find the preset of a pipeline class, or derive one from the defaults in its signature.

    Args:
        pipeline_class: A diffusers pipeline class.

    Returns:
        The preset.
    """
    known = _VIDEO_PRESETS.get(pipeline_class.__name__)
    if known is not None:
        return known
    parameters = _parameters(pipeline_class)

    def default(name: str) -> Any:
        value = parameters[name].default if name in parameters else None
        return value if isinstance(value, (int, float)) else None

    fps = default("fps") or default("frame_rate")
    if fps is None:
        fps = 8
        logger.warning("the frame rate of %s is unknown: assuming %d frames per second", pipeline_class.__name__, fps)
    frames_argument = "frames" if "frames" in parameters else "num_frames"
    return _VideoPreset(
        fps=fps,
        width=default("width"),
        height=default("height"),
        frames=default(frames_argument),
        steps=default("num_inference_steps"),
        guidance=default("guidance_scale"),
        frames_argument=frames_argument,
    )


def _choose_offload(sizes: Sequence[int], free: int) -> str:
    """Pick the fastest memory mode that fits.

    The space for the computation counts as much as the weights: SANA-Video needs 4.9 GiB on top of its 4.1 GiB
    transformer for 81 frames of 832x480. Windows does not refuse what exceeds the card, it swaps to main memory,
    which makes a clip take more than an hour.

    Args:
        sizes: Bytes of each model component.
        free: Free GPU memory in bytes.

    Returns:
        ``none`` when all components fit together with 5 GiB to spare for the computation, ``model`` when the
        largest one fits with 4 GiB to spare (it is usually the text encoder, which needs little itself), else
        ``sequential``.
    """
    if sum(sizes) + 5 * _GIB <= free:
        return "none"
    if max(sizes, default=0) + 4 * _GIB <= free:
        return "model"
    return "sequential"


class VideoGenerator(_LocalGenerator):
    """Generate short clips with a local diffusers video model.

    Animates a text prompt or, with models that support it, a reference image. Defaults (size, length, steps, frame
    rate) come from the model; sizes and frame counts it cannot produce are adjusted, with a log line.
    """

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        enable_attention_slicing: bool = False,
        *,
        variant: str | None = None,
        offload: str | None = None,
    ):
        """Initialize the VideoGenerator. The model is loaded on first use.

        Args:
            model_id: Hugging Face model ID or local folder; None uses APEXMUSIC_VIDEO_MODEL, then SANA-Video 2B
            device: Device to run inference on ("cuda" or "cpu"); None uses CUDA when available
            dtype: Data type for inference; None is the model's recommended one on CUDA and float32 elsewhere
            enable_attention_slicing: Save memory at the cost of speed (it replaces PyTorch's own efficient attention)
            variant: Weight files to download, e.g. "fp16", for repositories that offer several; None uses
                APEXMUSIC_VIDEO_VARIANT
            offload: "none" keeps the whole model on the GPU, "model" only the component in use, "sequential" only
                the layer in use (slow); "auto" chooses from the free GPU memory; None uses APEXMUSIC_VIDEO_OFFLOAD,
                then "auto"

        Raises:
            ValueError: If offload is unknown, or asks for offloading without a CUDA device
        """
        super().__init__(device)
        offload = offload or config.value("video.offload")
        if offload not in OFFLOAD_MODES:
            raise ValueError(f"unknown offload mode {offload!r}: use {', '.join(OFFLOAD_MODES)}")
        if offload in {"model", "sequential"} and not self.device.startswith("cuda"):
            raise ValueError(f"offload={offload!r} needs a CUDA device, not {self.device!r}")
        self.model_id = model_id or os.environ.get("APEXMUSIC_VIDEO_MODEL", "").strip() or DEFAULT_VIDEO_MODEL
        self.dtype = dtype
        self.enable_attention_slicing = enable_attention_slicing
        self.variant = variant or config.value("video.variant")
        self.offload = offload
        self._mode = "none"
        self._active: Any = None

    @cached_property
    def _pipeline_class(self) -> type:
        """Pipeline class of the model, read from its small index file (no weights are downloaded)."""
        import diffusers

        loader: Any = diffusers.DiffusionPipeline
        config = loader.load_config(self.model_id)
        name = config.get("_class_name")
        found = getattr(diffusers, name, None) if isinstance(name, str) else None
        if found is None:
            raise ValueError(f"{self.model_id} needs the pipeline {name}, unknown to diffusers {diffusers.__version__}")
        return found

    @cached_property
    def _preset(self) -> _VideoPreset:
        """Settings of the model's family."""
        return _preset_for(self._pipeline_class)

    @property
    def fps(self) -> int:
        """Frame rate the model generates for."""
        return self._preset.fps

    @property
    def pipeline(self) -> Any:
        """The model's own pipeline (loaded on first access)."""
        if "main" not in self._pipelines:
            self._pipelines["main"] = self._load()
        return self._pipelines["main"]

    def _load(self) -> Any:
        """Load the model in main memory and decide how it will use the GPU.

        Returns:
            The pipeline, not yet placed on the device.
        """
        import torch
        from diffusers import DiffusionPipeline

        on_gpu = self.device.startswith("cuda")
        dtype: Any = self.dtype or (getattr(torch, self._preset.dtype) if on_gpu else torch.float32)
        if self._preset.vae_float32 and dtype != torch.float32:
            dtype = {"default": dtype, "vae": torch.float32}
        logger.info("loading video model %s", self.model_id)
        pipeline: Any = DiffusionPipeline.from_pretrained(self.model_id, torch_dtype=dtype, variant=self.variant)
        for saving in ("enable_tiling", "enable_slicing"):
            try:
                getattr(pipeline.vae, saving)()
            except (AttributeError, NotImplementedError):
                logger.debug("the VAE of %s has no %s", self.model_id, saving)
        if self.enable_attention_slicing:
            pipeline.enable_attention_slicing()
        self._mode = self._choose_mode(pipeline)
        return pipeline

    def _choose_mode(self, pipeline: Any) -> str:
        """Resolve ``offload="auto"``.

        Args:
            pipeline: The loaded pipeline.

        Returns:
            ``none``, ``model`` or ``sequential``.
        """
        import torch

        if self.offload != "auto":
            return self.offload
        if not self.device.startswith("cuda"):
            return "none"
        modules = [m for m in pipeline.components.values() if isinstance(m, torch.nn.Module)]
        sizes = [sum(t.numel() * t.element_size() for t in (*m.parameters(), *m.buffers())) for m in modules]
        free = torch.cuda.mem_get_info(self.device)[0]
        mode = _choose_offload(sizes, free)
        logger.info(
            "video model: %.1f GiB, largest part %.1f GiB, free GPU memory %.1f GiB: offload=%s",
            sum(sizes) / _GIB,
            max(sizes, default=0) / _GIB,
            free / _GIB,
            mode,
        )
        return mode

    def _sibling(self, pipeline_class: Any) -> Any:
        """Return the image-to-video pipeline built on the weights already loaded.

        Args:
            pipeline_class: Its class.

        Returns:
            The pipeline.
        """
        if "image" not in self._pipelines:
            # not from_pipe(): it converts all shared weights to one precision, and the VAE may need its own
            self._pipelines["image"] = pipeline_class(**self.pipeline.components)
        return self._pipelines["image"]

    def _place(self, pipeline: Any) -> None:
        """Put a pipeline on the device, unless it was the last one to run there.

        Offloading hooks sit on the weights both pipelines share, so they are renewed when the pipeline changes.

        Args:
            pipeline: The pipeline about to run.
        """
        if pipeline is self._active:
            return
        if self._mode == "model":
            pipeline.enable_model_cpu_offload(device=self.device)
        elif self._mode == "sequential":
            pipeline.enable_sequential_cpu_offload(device=self.device)
        else:
            pipeline.to(self.device)

    def _class_for(self, *, with_reference: bool) -> type:
        """Choose the pipeline class for a request.

        Args:
            with_reference: Whether there is a reference image.

        Returns:
            The model's own class or its image-to-video companion.

        Raises:
            ValueError: If the model cannot serve the request.
        """
        import diffusers

        own = self._pipeline_class
        image = _parameters(own).get("image")
        if with_reference:
            if image is not None:
                return own
            if self._preset.image_class:
                return getattr(diffusers, self._preset.image_class)
            raise ValueError(
                f"{self.model_id} ({own.__name__}) cannot use a reference image: "
                f"leave it out or choose an image-to-video model such as {DEFAULT_VIDEO_MODEL}"
            )
        if image is not None and image.default is inspect.Parameter.empty:
            raise ValueError(f"{self.model_id} ({own.__name__}) animates a picture: it needs a reference image")
        return own

    def _valid_size(self, width: int | None, height: int | None) -> tuple[int | None, int | None]:
        """Round a size to what the model can produce.

        Args:
            width: Requested width, or None for the default.
            height: Requested height, or None for the default.

        Returns:
            ``(width, height)``; None where the pipeline decides.
        """
        step = self._preset.size_multiple
        wanted = (width or self._preset.width, height or self._preset.height)
        valid = tuple(side and max(step, round(side / step) * step) for side in wanted)
        if valid != wanted:
            logger.info("video size %sx%s -> %sx%s (multiples of %d)", *wanted, *valid, step)
        return valid[0], valid[1]

    def _valid_frames(self, frames: int | None) -> int | None:
        """Round a frame count up to what the model can produce.

        Args:
            frames: Requested number of frames, or None for the default.

        Returns:
            The number of frames; None where the pipeline decides.

        Raises:
            ValueError: If the number is not positive.
        """
        if frames is None:
            return self._preset.frames
        if frames < 1:
            raise ValueError(f"num_frames must be at least 1, not {frames}")
        step = self._preset.frame_step
        valid = -(-(frames - 1) // step) * step + 1
        if valid != frames:
            logger.info("video frames %d -> %d (multiples of %d, plus 1)", frames, valid, step)
        return valid

    def _full_prompt(self, pipeline: Any, prompt: str) -> str:
        """Add the text the model expects after every prompt, shortening the prompt if both do not fit.

        Args:
            pipeline: The loaded pipeline.
            prompt: The user's prompt.

        Returns:
            The prompt to send.
        """
        suffix = self._preset.prompt_suffix
        if not suffix:
            return prompt
        tokenizer = pipeline.tokenizer
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        # two spare tokens: the start mark, and a split that changes where prompt and suffix meet
        room = self._preset.prompt_tokens - len(tokenizer.encode(suffix, add_special_tokens=False)) - 2
        if len(tokens) > room:
            logger.warning("the prompt has %d tokens, the model reads %d: the end is cut off", len(tokens), room)
            prompt = tokenizer.decode(tokens[:room], skip_special_tokens=True)
        return prompt + suffix

    def generate_from_prompt(
        self, prompt: str, negative_prompt: str | None = None, **options: Any
    ) -> list[Image.Image]:
        """Generate video frames from a text prompt.

        Args:
            prompt: Text description of the video to generate
            negative_prompt: Description of what NOT to include in the video
            **options: Other arguments of :meth:`generate`

        Returns:
            List of PIL Image objects representing video frames
        """
        return self.generate(prompt, negative_prompt=negative_prompt, **options)

    def generate_with_reference(
        self,
        prompt: str,
        reference_image: str | Path | Image.Image,
        negative_prompt: str | None = None,
        **options: Any,
    ) -> list[Image.Image]:
        """Generate video frames that start from a reference image.

        Args:
            prompt: Text description of the video to generate
            reference_image: Path to reference image or PIL Image object
            negative_prompt: Description of what NOT to include
            **options: Other arguments of :meth:`generate`

        Returns:
            List of PIL Image objects representing video frames
        """
        return self.generate(prompt, reference_image, negative_prompt, **options)

    def generate(
        self,
        prompt: str,
        reference_image: str | Path | Image.Image | None = None,
        negative_prompt: str | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        height: int | None = None,
        width: int | None = None,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Generate video frames with optional reference image.

        Frames, steps and guidance left at None use APEXMUSIC_VIDEO_FRAMES, _STEPS and _GUIDANCE; what is still None
        uses the model's defaults. Arguments its pipeline does not know are ignored, with a log line. A reference image
        for a model that cannot use one, a missing one for a model that needs it, and a frame count below 1 raise
        ValueError before the model is loaded.

        Args:
            prompt: Text description of the video to generate (ignored by image-only models)
            reference_image: Optional picture to animate; it is cropped to the proportions of the video
            negative_prompt: Description of what NOT to include
            num_frames: Number of video frames to generate
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            height: Height of generated frames in pixels
            width: Width of generated frames in pixels
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects representing video frames; play them at :attr:`fps`
        """
        preset = self._preset
        num_frames = config.value("video.frames") if num_frames is None else num_frames
        guidance_scale = config.value("video.guidance") if guidance_scale is None else guidance_scale
        pipeline_class = self._class_for(with_reference=reference_image is not None)
        width, height = self._valid_size(width, height)
        picture = None if reference_image is None else _load_reference(reference_image)
        if picture is not None and width and height:
            picture = ImageOps.fit(picture, (width, height))
        wanted = {
            "prompt": prompt,
            "image": picture,
            "negative_prompt": negative_prompt,
            "height": height,
            "width": width,
            preset.frames_argument: self._valid_frames(num_frames),
            "num_inference_steps": num_inference_steps or config.value("video.steps") or preset.steps,
            "guidance_scale": preset.guidance if guidance_scale is None else guidance_scale,
            "decode_chunk_size": preset.decode_chunk_size,
            "generator": _generator(seed),
            "output_type": "pil",
        }
        wanted = {name: value for name, value in wanted.items() if value is not None}
        ignored = wanted.keys() - _parameters(pipeline_class).keys()
        if ignored:
            logger.info("%s does not use: %s", pipeline_class.__name__, ", ".join(sorted(ignored)))

        pipeline = self.pipeline if pipeline_class is self._pipeline_class else self._sibling(pipeline_class)
        arguments = {name: value for name, value in wanted.items() if name not in ignored}
        if "prompt" in arguments:
            arguments["prompt"] = self._full_prompt(pipeline, prompt)
        self._place(pipeline)
        self._active = None  # after a failed run the weights may be anywhere: the next one places them again
        frames = pipeline(**arguments).frames[0]
        self._active = pipeline
        return frames

    def frames_to_video(
        self,
        frames: Sequence[Image.Image],
        output_path: str | Path,
        fps: float | None = None,
        audio_path: str | Path | None = None,
    ) -> Path:
        """Save generated frames as an MP4 file (needs FFmpeg).

        Args:
            frames: PIL images in order
            output_path: Path to save the video file; missing folders are created
            fps: Frames per second; None uses the model's own rate
            audio_path: Optional soundtrack; the picture decides the length

        Returns:
            The path written
        """
        return encode_frames(frames, output_path, fps=self.fps if fps is None else fps, audio=audio_path)

    def close(self) -> None:
        """Drop the loaded models and free the GPU memory. The generator loads them again if it is used again."""
        self._active = None
        super().close()


if __name__ == "__main__":
    help(__name__)

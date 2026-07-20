#!/usr/bin/env python3
"""Image generation using Hugging Face diffusers models.

_ __ ___   _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package

This module provides an interface for generating images from text prompts,
with optional support for using reference images to guide the generation.

Supports:
- Text-to-image generation using Stable Diffusion
- Reference image guidance for conditional image generation
- Custom model selection and parameters

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

from pathlib import Path

import numpy as np
import torch
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
from PIL import Image


class ImageGenerator:
    """Generate images using Hugging Face diffusers library.

    Supports text-to-image generation, with optional reference images
    for guided/conditional generation.
    """

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32,
        enable_attention_slicing: bool = True,
    ):
        """Initialize the ImageGenerator.

        Args:
            model_id: Hugging Face model ID for Stable Diffusion
            device: Device to run inference on ("cuda" or "cpu")
            dtype: Data type for inference (torch.float32 or torch.float16)
            enable_attention_slicing: Whether to enable attention slicing for memory efficiency
        """
        self.model_id = model_id
        self.device = device
        self.dtype = dtype

        # Load the text-to-image pipeline
        txt2img = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,  # Disable safety checker for faster inference
        )
        assert txt2img is not None
        self.txt2img_pipeline = txt2img.to(device)

        if enable_attention_slicing:
            self.txt2img_pipeline.enable_attention_slicing()

        # Load the image-to-image pipeline for reference image support
        img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
        )
        assert img2img is not None
        self.img2img_pipeline = img2img.to(device)

        if enable_attention_slicing:
            self.img2img_pipeline.enable_attention_slicing()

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
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed(seed)

        with torch.no_grad():
            result = self.txt2img_pipeline(  # type: ignore[operator]
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=num_images_per_prompt,
            )

        return result.images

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
    ) -> list[Image.Image]:
        """Generate images using a reference image and text prompt.

        The reference image guides the generation process, with strength
        controlling how much the output resembles the reference.

        Args:
            prompt: Text description of the image to generate
            reference_image: Path to reference image or PIL Image object
            negative_prompt: Description of what NOT to include
            strength: How much to transform the reference (0.0-1.0, higher = more transformation)
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            num_images_per_prompt: Number of images to generate
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects
        """
        # Load reference image if path provided
        if isinstance(reference_image, (str, Path)):
            ref_img = Image.open(reference_image).convert("RGB")
        else:
            ref_img = (
                reference_image.convert("RGB")
                if isinstance(reference_image, Image.Image)
                else reference_image
            )

        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed(seed)

        with torch.no_grad():
            result = self.img2img_pipeline(  # type: ignore[operator]
                prompt=prompt,
                image=ref_img,
                negative_prompt=negative_prompt,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=num_images_per_prompt,
            )

        return result.images

    def generate(
        self,
        prompt: str,
        reference_images: list[str | Path | Image.Image] | None = None,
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
            height: Height of generated image (only used without references)
            width: Width of generated image (only used without references)
            strength: Transformation strength for reference-based generation
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            num_images_per_prompt: Number of images to generate
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects
        """
        if reference_images:
            # Use reference images for generation
            all_images = []
            for ref_image in reference_images:
                images = self.generate_from_reference(
                    prompt=prompt,
                    reference_image=ref_image,
                    negative_prompt=negative_prompt,
                    strength=strength,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=num_images_per_prompt,
                    seed=seed,
                )
                all_images.extend(images)
            return all_images
        # Generate from prompt only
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


class VideoGenerator:
    """Generate videos using Hugging Face diffusers library.

    Supports text-to-video generation, with optional reference images
    for guided/conditional video generation.
    """

    def __init__(
        self,
        model_id: str = "damo-vilab/text-to-video-ms-1.7b",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32,
        enable_attention_slicing: bool = True,
    ):
        """Initialize the VideoGenerator.

        Args:
            model_id: Hugging Face model ID for text-to-video model
            device: Device to run inference on ("cuda" or "cpu")
            dtype: Data type for inference (torch.float32 or torch.float16)
            enable_attention_slicing: Whether to enable attention slicing for memory efficiency
        """
        self.model_id = model_id
        self.device = device
        self.dtype = dtype

        # Load the text-to-video pipeline
        pipeline = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        assert pipeline is not None
        self.pipeline = pipeline.to(device)

        if enable_attention_slicing:
            try:
                self.pipeline.enable_attention_slicing()
            except AttributeError:
                pass  # Some pipelines don't support attention slicing

    def generate_from_prompt(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        height: int = 320,
        width: int = 576,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Generate video frames from a text prompt.

        Args:
            prompt: Text description of the video to generate
            negative_prompt: Description of what NOT to include in the video
            num_frames: Number of video frames to generate
            num_inference_steps: Number of denoising steps (higher = better quality, slower)
            guidance_scale: Strength of prompt guidance (higher = follow prompt more closely)
            height: Height of generated frames in pixels
            width: Width of generated frames in pixels
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects representing video frames
        """
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed(seed)

        with torch.no_grad():
            # Generate video frames
            result = self.pipeline(  # type: ignore[operator]
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
            )

        # Extract frames from result
        frames = result.frames[0] if hasattr(result, "frames") else result

        # Convert to PIL Images if needed
        if isinstance(frames, list) and isinstance(frames[0], Image.Image):
            return frames
        if isinstance(frames, torch.Tensor):
            # Convert tensor to PIL images
            frames_np = (frames * 255).to(torch.uint8).cpu().numpy()
            return [Image.fromarray(f) for f in frames_np]
        return frames

    def generate_with_reference(
        self,
        prompt: str,
        reference_image: str | Path | Image.Image,
        negative_prompt: str | None = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        strength: float = 0.75,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Generate video frames using a reference image and text prompt.

        The reference image guides the video generation, with strength
        controlling how much the output resembles the reference.

        Args:
            prompt: Text description of the video to generate
            reference_image: Path to reference image or PIL Image object
            negative_prompt: Description of what NOT to include
            num_frames: Number of video frames to generate
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            strength: How much to use the reference (0.0-1.0)
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects representing video frames
        """
        # Load reference image if path provided
        if isinstance(reference_image, (str, Path)):
            ref_img = Image.open(reference_image).convert("RGB")
        else:
            ref_img = (
                reference_image.convert("RGB")
                if isinstance(reference_image, Image.Image)
                else reference_image
            )

        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed(seed)

        with torch.no_grad():
            # Use image as first frame to guide video generation
            result = self.pipeline(  # type: ignore[operator]
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=ref_img,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
            )

        # Extract frames from result
        frames = result.frames[0] if hasattr(result, "frames") else result

        # Convert to PIL Images if needed
        if isinstance(frames, list) and isinstance(frames[0], Image.Image):
            return frames
        if isinstance(frames, torch.Tensor):
            frames = (frames * 255).to(torch.uint8).cpu().numpy()
            return [Image.fromarray(f) for f in frames]
        return frames

    def generate(
        self,
        prompt: str,
        reference_image: str | Path | Image.Image | None = None,
        negative_prompt: str | None = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        strength: float = 0.75,
        height: int = 320,
        width: int = 576,
        seed: int | None = None,
    ) -> list[Image.Image]:
        """Generate video frames with optional reference image.

        Automatically selects between text-to-video and reference-guided generation
        based on whether a reference image is provided.

        Args:
            prompt: Text description of the video to generate
            reference_image: Optional reference image for guided generation
            negative_prompt: Description of what NOT to include
            num_frames: Number of video frames to generate
            num_inference_steps: Number of denoising steps
            guidance_scale: Strength of prompt guidance
            strength: Transformation strength for reference-based generation
            height: Height of generated frames (only used without reference)
            width: Width of generated frames (only used without reference)
            seed: Random seed for reproducibility

        Returns:
            List of PIL Image objects representing video frames
        """
        if reference_image is not None:
            return self.generate_with_reference(
                prompt=prompt,
                reference_image=reference_image,
                negative_prompt=negative_prompt,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
                seed=seed,
            )
        return self.generate_from_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            seed=seed,
        )

    def frames_to_video(
        self,
        frames: list[Image.Image],
        output_path: str | Path,
        fps: int = 8,
        audio_path: str | Path | None = None,
    ) -> None:
        """Save generated frames as a video file.

        Requires ffmpeg to be installed on the system.

        Args:
            frames: List of PIL Image objects
            output_path: Path to save the video file
            fps: Frames per second for the output video
            audio_path: Optional path to audio file to add to the video
        """
        import subprocess  # noqa: S404
        from tempfile import TemporaryDirectory

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)

            # Save frames as temporary images
            frame_pattern = str(tmp_dir / "frame_%05d.png")
            for i, frame in enumerate(frames):
                frame.save(tmp_dir / f"frame_{i:05d}.png")

            # Build ffmpeg command
            cmd = [
                "ffmpeg",
                "-y",  # Overwrite output
                "-framerate",
                str(fps),
                "-i",
                frame_pattern,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ]

            if audio_path:
                cmd.extend(["-i", str(audio_path), "-c:a", "aac", "-shortest"])

            cmd.append(str(output_path))

            # Run ffmpeg
            subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603


if __name__ == "__main__":
    help(__name__)

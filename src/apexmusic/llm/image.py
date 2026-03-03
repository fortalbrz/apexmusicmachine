#!/usr/bin/env python3
"""
 _ __ ___   _   _ ___ _  ___ 
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__ 
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package  

Image generation using Hugging Face diffusers models.

This module provides an interface for generating images from text prompts,
with optional support for using reference images to guide the generation.

Supports:
- Text-to-image generation using Stable Diffusion
- Reference image guidance for conditional image generation
- Custom model selection and parameters

@author: Jorge Albuquerque 
@email: sonoriabr@gmail.com
"""

from typing import Optional, List, Union
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    DiffusionPipeline,
)


class ImageGenerator:
    """
    Generate images using Hugging Face diffusers library.
    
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
        """
        Initialize the ImageGenerator.
        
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
        self.txt2img_pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,  # Disable safety checker for faster inference
        )
        self.txt2img_pipeline = self.txt2img_pipeline.to(device)
        
        if enable_attention_slicing:
            self.txt2img_pipeline.enable_attention_slicing()
        
        # Load the image-to-image pipeline for reference image support
        self.img2img_pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
        )
        self.img2img_pipeline = self.img2img_pipeline.to(device)
        
        if enable_attention_slicing:
            self.img2img_pipeline.enable_attention_slicing()
    
    def generate_from_prompt(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Generate images from a text prompt.
        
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
            result = self.txt2img_pipeline(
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
        reference_image: Union[str, Path, Image.Image],
        negative_prompt: Optional[str] = None,
        strength: float = 0.75,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Generate images using a reference image and text prompt.
        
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
            ref_img = reference_image.convert("RGB") if isinstance(reference_image, Image.Image) else reference_image
        
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed(seed)
        
        with torch.no_grad():
            result = self.img2img_pipeline(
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
        reference_images: Optional[List[Union[str, Path, Image.Image]]] = None,
        negative_prompt: Optional[str] = None,
        height: int = 512,
        width: int = 512,
        strength: float = 0.75,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Generate images with optional reference images.
        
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
        else:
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
    """
    Generate videos using Hugging Face diffusers library.
    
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
        """
        Initialize the VideoGenerator.
        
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
        self.pipeline = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        self.pipeline = self.pipeline.to(device)
        
        if enable_attention_slicing:
            try:
                self.pipeline.enable_attention_slicing()
            except AttributeError:
                pass  # Some pipelines don't support attention slicing
    
    def generate_from_prompt(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        height: int = 320,
        width: int = 576,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Generate video frames from a text prompt.
        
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
            result = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
            )
        
        # Extract frames from result
        frames = result.frames[0] if hasattr(result, 'frames') else result
        
        # Convert to PIL Images if needed
        if isinstance(frames, list) and isinstance(frames[0], Image.Image):
            return frames
        elif isinstance(frames, torch.Tensor):
            # Convert tensor to PIL images
            frames = (frames * 255).astype(np.uint8)
            return [Image.fromarray(f) for f in frames]
        else:
            return frames
    
    def generate_with_reference(
        self,
        prompt: str,
        reference_image: Union[str, Path, Image.Image],
        negative_prompt: Optional[str] = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        strength: float = 0.75,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Generate video frames using a reference image and text prompt.
        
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
            ref_img = reference_image.convert("RGB") if isinstance(reference_image, Image.Image) else reference_image
        
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed(seed)
        
        with torch.no_grad():
            # Use image as first frame to guide video generation
            result = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=ref_img,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
            )
        
        # Extract frames from result
        frames = result.frames[0] if hasattr(result, 'frames') else result
        
        # Convert to PIL Images if needed
        if isinstance(frames, list) and isinstance(frames[0], Image.Image):
            return frames
        elif isinstance(frames, torch.Tensor):
            frames = (frames * 255).astype(np.uint8)
            return [Image.fromarray(f) for f in frames]
        else:
            return frames
    
    def generate(
        self,
        prompt: str,
        reference_image: Optional[Union[str, Path, Image.Image]] = None,
        negative_prompt: Optional[str] = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        strength: float = 0.75,
        height: int = 320,
        width: int = 576,
        seed: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Generate video frames with optional reference image.
        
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
        else:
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
        frames: List[Image.Image],
        output_path: Union[str, Path],
        fps: int = 8,
        audio_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Save generated frames as a video file.
        
        Requires ffmpeg to be installed on the system.
        
        Args:
            frames: List of PIL Image objects
            output_path: Path to save the video file
            fps: Frames per second for the output video
            audio_path: Optional path to audio file to add to the video
        """
        import subprocess
        from tempfile import TemporaryDirectory
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            
            # Save frames as temporary images
            frame_pattern = str(temp_dir / "frame_%05d.png")
            for i, frame in enumerate(frames):
                frame.save(temp_dir / f"frame_{i:05d}.png")
            
            # Build ffmpeg command
            cmd = [
                "ffmpeg",
                "-y",  # Overwrite output
                "-framerate", str(fps),
                "-i", frame_pattern,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
            ]
            
            if audio_path:
                cmd.extend(["-i", str(audio_path), "-c:a", "aac", "-shortest"])
            
            cmd.append(str(output_path))
            
            # Run ffmpeg
            subprocess.run(cmd, check=True, capture_output=True)


if __name__ == "__main__":
    import sys
    help(__name__)
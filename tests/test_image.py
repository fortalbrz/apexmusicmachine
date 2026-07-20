#!/usr/bin/env python3
"""Unit tests for the image generation module.

Tests for ImageGenerator and VideoGenerator classes from apexmusic.llm.image.
"""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from apexmusic.llm.image import ImageGenerator, VideoGenerator


class TestImageGenerator(unittest.TestCase):
    """Test cases for ImageGenerator class."""

    @patch("apexmusic.llm.image.StableDiffusionPipeline.from_pretrained")
    @patch("apexmusic.llm.image.StableDiffusionImg2ImgPipeline.from_pretrained")
    def setUp(self, mock_img2img_pipeline, mock_txt2img_pipeline):
        """Set up test fixtures."""
        # __init__ does: pipeline = from_pretrained(...); pipeline = pipeline.to(device)
        # so the stored pipeline is from_pretrained().to(), not from_pretrained()
        txt2img_pre = MagicMock()
        img2img_pre = MagicMock()
        mock_txt2img_pipeline.return_value = txt2img_pre
        mock_img2img_pipeline.return_value = img2img_pre

        self.mock_txt2img = txt2img_pre.to.return_value
        self.mock_img2img = img2img_pre.to.return_value

        # Initialize generator with mocked pipelines
        self.generator = ImageGenerator()

    def test_initialization(self):
        """Test ImageGenerator initialization."""
        assert self.generator is not None
        assert self.generator.txt2img_pipeline is not None
        assert self.generator.img2img_pipeline is not None
        assert self.generator.device in {"cuda", "cpu"}
        assert hasattr(self.generator, "dtype")

    def test_custom_initialization(self):
        """Test ImageGenerator with custom parameters."""
        with (
            patch("apexmusic.llm.image.StableDiffusionPipeline.from_pretrained") as mock_txt2img,
            patch(
                "apexmusic.llm.image.StableDiffusionImg2ImgPipeline.from_pretrained"
            ) as mock_img2img,
        ):
            mock_txt2img.return_value = MagicMock()
            mock_img2img.return_value = MagicMock()

            generator = ImageGenerator(
                model_id="custom-model",
                device="cpu",
                dtype=torch.float32,
                enable_attention_slicing=False,
            )

            assert generator.model_id == "custom-model"
            assert generator.device == "cpu"
            assert generator.dtype == torch.float32

    def test_generate_from_prompt(self):
        """Test image generation from text prompt."""
        # Create mock images
        mock_images = [Image.new("RGB", (512, 512), color="red")]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)

        result = self.generator.generate_from_prompt(
            prompt="A red square", height=512, width=512, num_inference_steps=50, guidance_scale=7.5
        )

        assert len(result) == 1
        assert isinstance(result[0], Image.Image)
        self.mock_txt2img.assert_called_once()

    def test_generate_from_prompt_with_seed(self):
        """Test image generation with seed for reproducibility."""
        mock_images = [Image.new("RGB", (512, 512))]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)

        with patch("torch.manual_seed") as mock_seed:
            self.generator.generate_from_prompt(prompt="Test image", seed=42)

            mock_seed.assert_called_with(42)

    def test_generate_from_prompt_parameters(self):
        """Test that parameters are passed correctly to pipeline."""
        mock_images = [Image.new("RGB", (512, 512))]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)

        self.generator.generate_from_prompt(
            prompt="Test prompt",
            negative_prompt="ugly",
            height=768,
            width=768,
            num_inference_steps=30,
            guidance_scale=5.0,
            num_images_per_prompt=2,
        )

        # Verify the pipeline was called with correct parameters
        call_args = self.mock_txt2img.call_args
        assert call_args.kwargs["prompt"] == "Test prompt"
        assert call_args.kwargs["negative_prompt"] == "ugly"
        assert call_args.kwargs["height"] == 768
        assert call_args.kwargs["width"] == 768
        assert call_args.kwargs["num_inference_steps"] == 30
        assert math.isclose(call_args.kwargs["guidance_scale"], 5.0, rel_tol=1e-12, abs_tol=1e-12)
        assert call_args.kwargs["num_images_per_prompt"] == 2

    def test_generate_from_reference_with_image_path(self):
        """Test image generation with reference image from file path."""
        mock_images = [Image.new("RGB", (512, 512), color="blue")]
        self.mock_img2img.return_value = MagicMock(images=mock_images)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            # Create a temporary test image
            test_img = Image.new("RGB", (512, 512), color="green")
            test_img.save(tmp.name)
            tmp_path = tmp.name

        try:
            result = self.generator.generate_from_reference(
                prompt="Transform this", reference_image=tmp_path, strength=0.8
            )

            assert len(result) == 1
            assert isinstance(result[0], Image.Image)
            self.mock_img2img.assert_called_once()

            # Verify strength parameter
            call_args = self.mock_img2img.call_args
            assert math.isclose(call_args.kwargs["strength"], 0.8, rel_tol=1e-12, abs_tol=1e-12)
        finally:
            Path(tmp_path).unlink()

    def test_generate_from_reference_with_pil_image(self):
        """Test image generation with PIL Image object as reference."""
        mock_images = [Image.new("RGB", (512, 512), color="blue")]
        self.mock_img2img.return_value = MagicMock(images=mock_images)

        ref_image = Image.new("RGB", (512, 512), color="red")

        result = self.generator.generate_from_reference(
            prompt="Transform this image", reference_image=ref_image
        )

        assert len(result) == 1
        assert isinstance(result[0], Image.Image)

    def test_generate_without_reference(self):
        """Test unified generate method without reference images."""
        mock_images = [Image.new("RGB", (512, 512))]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)

        result = self.generator.generate(prompt="Generate something new")

        assert len(result) == 1
        self.mock_txt2img.assert_called_once()
        self.mock_img2img.assert_not_called()

    def test_generate_with_single_reference(self):
        """Test unified generate method with single reference image."""
        mock_images = [Image.new("RGB", (512, 512))]
        self.mock_img2img.return_value = MagicMock(images=mock_images)

        ref_image = Image.new("RGB", (512, 512))

        result = self.generator.generate(prompt="Transform this", reference_images=[ref_image])

        assert len(result) == 1
        self.mock_img2img.assert_called_once()

    def test_generate_with_multiple_references(self):
        """Test unified generate method with multiple reference images."""
        mock_images = [Image.new("RGB", (512, 512))]
        self.mock_img2img.return_value = MagicMock(images=mock_images)

        ref_images: list[str | Path | Image.Image] = [Image.new("RGB", (512, 512)), Image.new("RGB", (512, 512))]

        result = self.generator.generate(
            prompt="Transform these images", reference_images=ref_images
        )

        # Should generate one image per reference
        assert len(result) == 2
        assert self.mock_img2img.call_count == 2


class TestVideoGenerator(unittest.TestCase):
    """Test cases for VideoGenerator class."""

    @patch("apexmusic.llm.image.DiffusionPipeline.from_pretrained")
    def setUp(self, mock_pipeline):
        """Set up test fixtures."""
        # __init__ does: pipeline = from_pretrained(...); pipeline = pipeline.to(device)
        # so the stored pipeline is from_pretrained().to(), not from_pretrained()
        pre = MagicMock()
        mock_pipeline.return_value = pre
        self.mock_pipeline = pre.to.return_value

        self.generator = VideoGenerator()

    def test_initialization(self):
        """Test VideoGenerator initialization."""
        assert self.generator is not None
        assert self.generator.pipeline is not None
        assert self.generator.device in {"cuda", "cpu"}
        assert hasattr(self.generator, "dtype")

    def test_custom_initialization(self):
        """Test VideoGenerator with custom parameters."""
        with patch("apexmusic.llm.image.DiffusionPipeline.from_pretrained") as mock_pipeline:
            mock_pipeline.return_value = MagicMock()

            generator = VideoGenerator(
                model_id="custom-video-model",
                device="cpu",
                dtype=torch.float32,
                enable_attention_slicing=False,
            )

            assert generator.model_id == "custom-video-model"
            assert generator.device == "cpu"

    def test_generate_from_prompt(self):
        """Test video generation from text prompt."""
        # Create mock frames
        mock_frames = [Image.new("RGB", (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        result = self.generator.generate_from_prompt(
            prompt="A moving scene", num_frames=16, num_inference_steps=25
        )

        assert len(result) == 16
        assert isinstance(result[0], Image.Image)
        self.mock_pipeline.assert_called_once()

    def test_generate_from_prompt_parameters(self):
        """Test that parameters are passed correctly to pipeline."""
        mock_frames = [Image.new("RGB", (576, 320)) for _ in range(8)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        self.generator.generate_from_prompt(
            prompt="Test video",
            negative_prompt="static",
            num_frames=8,
            num_inference_steps=20,
            guidance_scale=6.0,
            height=480,
            width=640,
        )

        call_args = self.mock_pipeline.call_args
        assert call_args.kwargs["prompt"] == "Test video"
        assert call_args.kwargs["negative_prompt"] == "static"
        assert call_args.kwargs["num_frames"] == 8
        assert call_args.kwargs["num_inference_steps"] == 20
        assert math.isclose(call_args.kwargs["guidance_scale"], 6.0, rel_tol=1e-12, abs_tol=1e-12)

    def test_generate_from_prompt_with_seed(self):
        """Test video generation with seed for reproducibility."""
        mock_frames = [Image.new("RGB", (576, 320))]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        with patch("torch.manual_seed") as mock_seed:
            self.generator.generate_from_prompt(prompt="Test video", seed=42)

            mock_seed.assert_called_with(42)

    def test_generate_with_reference(self):
        """Test video generation with reference image."""
        mock_frames = [Image.new("RGB", (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        ref_image = Image.new("RGB", (576, 320))

        result = self.generator.generate_with_reference(
            prompt="Transform this scene", reference_image=ref_image, strength=0.7
        )

        assert len(result) == 16
        call_args = self.mock_pipeline.call_args
        assert call_args.kwargs["strength"] == 0.7  # noqa: RUF069

    def test_generate_without_reference(self):
        """Test unified generate method without reference."""
        mock_frames = [Image.new("RGB", (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        result = self.generator.generate(prompt="Create a new video")

        assert len(result) == 16
        self.mock_pipeline.assert_called_once()

    def test_generate_with_reference_unified(self):
        """Test unified generate method with reference."""
        mock_frames = [Image.new("RGB", (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        ref_image = Image.new("RGB", (576, 320))

        result = self.generator.generate(prompt="Transform this", reference_image=ref_image)

        assert len(result) == 16

    def test_frames_to_video_without_audio(self):
        """Test converting frames to video file without audio."""
        frames = [Image.new("RGB", (576, 320)) for _ in range(4)]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_video.mp4"

            with patch("subprocess.run") as mock_run:
                self.generator.frames_to_video(frames=frames, output_path=output_path, fps=8)

                # Verify subprocess was called
                mock_run.assert_called_once()
                call_args = mock_run.call_args[0][0]

                # Verify ffmpeg command structure
                assert "ffmpeg" in call_args
                assert "-framerate" in call_args
                assert "8" in call_args
                assert str(output_path) in call_args

    def test_frames_to_video_with_audio(self):
        """Test converting frames to video file with audio."""
        frames = [Image.new("RGB", (576, 320)) for _ in range(4)]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_video.mp4"
            audio_path = Path(temp_dir) / "test_audio.mp3"
            audio_path.touch()

            with patch("subprocess.run") as mock_run:
                self.generator.frames_to_video(
                    frames=frames, output_path=output_path, fps=8, audio_path=audio_path
                )

                # Verify subprocess was called
                mock_run.assert_called_once()
                call_args = mock_run.call_args[0][0]

                # Verify audio parameters are in command
                assert "-i" in call_args
                assert str(audio_path) in call_args


    def test_enable_attention_slicing_not_supported(self):
        """Test VideoGenerator when pipeline doesn't support attention slicing."""
        with patch("apexmusic.llm.image.DiffusionPipeline.from_pretrained") as mock_pre:
            pre = MagicMock()
            mock_pipeline = MagicMock()
            mock_pipeline.enable_attention_slicing.side_effect = AttributeError
            pre.to.return_value = mock_pipeline
            mock_pre.return_value = pre
            generator = VideoGenerator(enable_attention_slicing=True)
            assert generator is not None

    def test_generate_from_prompt_tensor_frames(self):
        """Test video generation when pipeline returns tensor frames."""
        import torch
        tensor_frames = torch.zeros(4, 8, 8, 3)
        self.mock_pipeline.return_value = MagicMock(frames=[tensor_frames])

        result = self.generator.generate_from_prompt(prompt="A scene", num_frames=4)

        assert len(result) == 4
        assert isinstance(result[0], Image.Image)

    def test_generate_with_reference_from_path(self):
        """Test reference image generation when reference_image is a file path."""
        mock_frames = [Image.new("RGB", (576, 320)) for _ in range(4)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])

        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = Path(temp_dir) / "ref.png"
            Image.new("RGB", (100, 100)).save(str(ref_path))

            result = self.generator.generate_with_reference(
                prompt="A scene", reference_image=str(ref_path)
            )
            assert len(result) == 4

    def test_generate_with_reference_tensor_frames(self):
        """Test reference image generation when pipeline returns tensor frames."""
        import torch
        tensor_frames = torch.zeros(4, 8, 8, 3)
        self.mock_pipeline.return_value = MagicMock(frames=[tensor_frames])

        ref_image = Image.new("RGB", (100, 100))
        result = self.generator.generate_with_reference(prompt="A scene", reference_image=ref_image)

        assert len(result) == 4
        assert isinstance(result[0], Image.Image)


if __name__ == "__main__":
    unittest.main()

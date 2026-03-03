#!/usr/bin/env python3
"""
 _ __ ___   _   _ ___ _  ___ 
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__ 
|_| |_| |_||___,_|___/_| ___|


Unit tests for the image generation module.

Tests for ImageGenerator and VideoGenerator classes from apexmusic.llm.image.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from PIL import Image
import torch
import tempfile
import io

from apexmusic.llm.image import ImageGenerator, VideoGenerator


class TestImageGenerator(unittest.TestCase):
    """Test cases for ImageGenerator class."""
    
    @patch('apexmusic.llm.image.StableDiffusionPipeline.from_pretrained')
    @patch('apexmusic.llm.image.StableDiffusionImg2ImgPipeline.from_pretrained')
    def setUp(self, mock_img2img_pipeline, mock_txt2img_pipeline):
        """Set up test fixtures."""
        # Mock the pipelines
        self.mock_txt2img = MagicMock()
        self.mock_img2img = MagicMock()
        
        mock_txt2img_pipeline.return_value = self.mock_txt2img
        mock_img2img_pipeline.return_value = self.mock_img2img
        
        # Initialize generator with mocked pipelines
        self.generator = ImageGenerator()
    
    def test_initialization(self):
        """Test ImageGenerator initialization."""
        self.assertIsNotNone(self.generator)
        self.assertIsNotNone(self.generator.txt2img_pipeline)
        self.assertIsNotNone(self.generator.img2img_pipeline)
        self.assertIn(self.generator.device, ['cuda', 'cpu'])
        self.assertTrue(hasattr(self.generator, 'dtype'))
    
    def test_custom_initialization(self):
        """Test ImageGenerator with custom parameters."""
        with patch('apexmusic.llm.image.StableDiffusionPipeline.from_pretrained') as mock_txt2img, \
             patch('apexmusic.llm.image.StableDiffusionImg2ImgPipeline.from_pretrained') as mock_img2img:
            
            mock_txt2img.return_value = MagicMock()
            mock_img2img.return_value = MagicMock()
            
            generator = ImageGenerator(
                model_id="custom-model",
                device="cpu",
                dtype=torch.float32,
                enable_attention_slicing=False
            )
            
            self.assertEqual(generator.model_id, "custom-model")
            self.assertEqual(generator.device, "cpu")
            self.assertEqual(generator.dtype, torch.float32)
    
    def test_generate_from_prompt(self):
        """Test image generation from text prompt."""
        # Create mock images
        mock_images = [Image.new('RGB', (512, 512), color='red')]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)
        
        result = self.generator.generate_from_prompt(
            prompt="A red square",
            height=512,
            width=512,
            num_inference_steps=50,
            guidance_scale=7.5
        )
        
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], Image.Image)
        self.mock_txt2img.assert_called_once()
    
    def test_generate_from_prompt_with_seed(self):
        """Test image generation with seed for reproducibility."""
        mock_images = [Image.new('RGB', (512, 512))]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)
        
        with patch('torch.manual_seed') as mock_seed:
            self.generator.generate_from_prompt(
                prompt="Test image",
                seed=42
            )
            
            mock_seed.assert_called_with(42)
    
    def test_generate_from_prompt_parameters(self):
        """Test that parameters are passed correctly to pipeline."""
        mock_images = [Image.new('RGB', (512, 512))]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)
        
        self.generator.generate_from_prompt(
            prompt="Test prompt",
            negative_prompt="ugly",
            height=768,
            width=768,
            num_inference_steps=30,
            guidance_scale=5.0,
            num_images_per_prompt=2
        )
        
        # Verify the pipeline was called with correct parameters
        call_args = self.mock_txt2img.call_args
        self.assertEqual(call_args.kwargs['prompt'], "Test prompt")
        self.assertEqual(call_args.kwargs['negative_prompt'], "ugly")
        self.assertEqual(call_args.kwargs['height'], 768)
        self.assertEqual(call_args.kwargs['width'], 768)
        self.assertEqual(call_args.kwargs['num_inference_steps'], 30)
        self.assertEqual(call_args.kwargs['guidance_scale'], 5.0)
        self.assertEqual(call_args.kwargs['num_images_per_prompt'], 2)
    
    def test_generate_from_reference_with_image_path(self):
        """Test image generation with reference image from file path."""
        mock_images = [Image.new('RGB', (512, 512), color='blue')]
        self.mock_img2img.return_value = MagicMock(images=mock_images)
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            # Create a temporary test image
            test_img = Image.new('RGB', (512, 512), color='green')
            test_img.save(tmp.name)
            tmp_path = tmp.name
        
        try:
            result = self.generator.generate_from_reference(
                prompt="Transform this",
                reference_image=tmp_path,
                strength=0.8
            )
            
            self.assertEqual(len(result), 1)
            self.assertIsInstance(result[0], Image.Image)
            self.mock_img2img.assert_called_once()
            
            # Verify strength parameter
            call_args = self.mock_img2img.call_args
            self.assertEqual(call_args.kwargs['strength'], 0.8)
        finally:
            Path(tmp_path).unlink()
    
    def test_generate_from_reference_with_pil_image(self):
        """Test image generation with PIL Image object as reference."""
        mock_images = [Image.new('RGB', (512, 512), color='blue')]
        self.mock_img2img.return_value = MagicMock(images=mock_images)
        
        ref_image = Image.new('RGB', (512, 512), color='red')
        
        result = self.generator.generate_from_reference(
            prompt="Transform this image",
            reference_image=ref_image
        )
        
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], Image.Image)
    
    def test_generate_without_reference(self):
        """Test unified generate method without reference images."""
        mock_images = [Image.new('RGB', (512, 512))]
        self.mock_txt2img.return_value = MagicMock(images=mock_images)
        
        result = self.generator.generate(
            prompt="Generate something new"
        )
        
        self.assertEqual(len(result), 1)
        self.mock_txt2img.assert_called_once()
        self.mock_img2img.assert_not_called()
    
    def test_generate_with_single_reference(self):
        """Test unified generate method with single reference image."""
        mock_images = [Image.new('RGB', (512, 512))]
        self.mock_img2img.return_value = MagicMock(images=mock_images)
        
        ref_image = Image.new('RGB', (512, 512))
        
        result = self.generator.generate(
            prompt="Transform this",
            reference_images=[ref_image]
        )
        
        self.assertEqual(len(result), 1)
        self.mock_img2img.assert_called_once()
    
    def test_generate_with_multiple_references(self):
        """Test unified generate method with multiple reference images."""
        mock_images = [Image.new('RGB', (512, 512))]
        self.mock_img2img.return_value = MagicMock(images=mock_images)
        
        ref_images = [
            Image.new('RGB', (512, 512)),
            Image.new('RGB', (512, 512))
        ]
        
        result = self.generator.generate(
            prompt="Transform these images",
            reference_images=ref_images
        )
        
        # Should generate one image per reference
        self.assertEqual(len(result), 2)
        self.assertEqual(self.mock_img2img.call_count, 2)


class TestVideoGenerator(unittest.TestCase):
    """Test cases for VideoGenerator class."""
    
    @patch('apexmusic.llm.image.DiffusionPipeline.from_pretrained')
    def setUp(self, mock_pipeline):
        """Set up test fixtures."""
        self.mock_pipeline = MagicMock()
        mock_pipeline.return_value = self.mock_pipeline
        
        self.generator = VideoGenerator()
    
    def test_initialization(self):
        """Test VideoGenerator initialization."""
        self.assertIsNotNone(self.generator)
        self.assertIsNotNone(self.generator.pipeline)
        self.assertIn(self.generator.device, ['cuda', 'cpu'])
        self.assertTrue(hasattr(self.generator, 'dtype'))
    
    def test_custom_initialization(self):
        """Test VideoGenerator with custom parameters."""
        with patch('apexmusic.llm.image.DiffusionPipeline.from_pretrained') as mock_pipeline:
            mock_pipeline.return_value = MagicMock()
            
            generator = VideoGenerator(
                model_id="custom-video-model",
                device="cpu",
                dtype=torch.float32,
                enable_attention_slicing=False
            )
            
            self.assertEqual(generator.model_id, "custom-video-model")
            self.assertEqual(generator.device, "cpu")
    
    def test_generate_from_prompt(self):
        """Test video generation from text prompt."""
        # Create mock frames
        mock_frames = [Image.new('RGB', (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])
        
        result = self.generator.generate_from_prompt(
            prompt="A moving scene",
            num_frames=16,
            num_inference_steps=25
        )
        
        self.assertEqual(len(result), 16)
        self.assertIsInstance(result[0], Image.Image)
        self.mock_pipeline.assert_called_once()
    
    def test_generate_from_prompt_parameters(self):
        """Test that parameters are passed correctly to pipeline."""
        mock_frames = [Image.new('RGB', (576, 320)) for _ in range(8)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])
        
        self.generator.generate_from_prompt(
            prompt="Test video",
            negative_prompt="static",
            num_frames=8,
            num_inference_steps=20,
            guidance_scale=6.0,
            height=480,
            width=640
        )
        
        call_args = self.mock_pipeline.call_args
        self.assertEqual(call_args.kwargs['prompt'], "Test video")
        self.assertEqual(call_args.kwargs['negative_prompt'], "static")
        self.assertEqual(call_args.kwargs['num_frames'], 8)
        self.assertEqual(call_args.kwargs['num_inference_steps'], 20)
        self.assertEqual(call_args.kwargs['guidance_scale'], 6.0)
    
    def test_generate_from_prompt_with_seed(self):
        """Test video generation with seed for reproducibility."""
        mock_frames = [Image.new('RGB', (576, 320))]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])
        
        with patch('torch.manual_seed') as mock_seed:
            self.generator.generate_from_prompt(
                prompt="Test video",
                seed=42
            )
            
            mock_seed.assert_called_with(42)
    
    def test_generate_with_reference(self):
        """Test video generation with reference image."""
        mock_frames = [Image.new('RGB', (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])
        
        ref_image = Image.new('RGB', (576, 320))
        
        result = self.generator.generate_with_reference(
            prompt="Transform this scene",
            reference_image=ref_image,
            strength=0.7
        )
        
        self.assertEqual(len(result), 16)
        call_args = self.mock_pipeline.call_args
        self.assertEqual(call_args.kwargs['strength'], 0.7)
    
    def test_generate_without_reference(self):
        """Test unified generate method without reference."""
        mock_frames = [Image.new('RGB', (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])
        
        result = self.generator.generate(
            prompt="Create a new video"
        )
        
        self.assertEqual(len(result), 16)
        self.mock_pipeline.assert_called_once()
    
    def test_generate_with_reference(self):
        """Test unified generate method with reference."""
        mock_frames = [Image.new('RGB', (576, 320)) for _ in range(16)]
        self.mock_pipeline.return_value = MagicMock(frames=[mock_frames])
        
        ref_image = Image.new('RGB', (576, 320))
        
        result = self.generator.generate(
            prompt="Transform this",
            reference_image=ref_image
        )
        
        self.assertEqual(len(result), 16)
    
    def test_frames_to_video_without_audio(self):
        """Test converting frames to video file without audio."""
        frames = [Image.new('RGB', (576, 320)) for _ in range(4)]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_video.mp4"
            
            with patch('subprocess.run') as mock_run:
                self.generator.frames_to_video(
                    frames=frames,
                    output_path=output_path,
                    fps=8
                )
                
                # Verify subprocess was called
                mock_run.assert_called_once()
                call_args = mock_run.call_args[0][0]
                
                # Verify ffmpeg command structure
                self.assertIn('ffmpeg', call_args)
                self.assertIn('-framerate', call_args)
                self.assertIn('8', call_args)
                self.assertIn(str(output_path), call_args)
    
    def test_frames_to_video_with_audio(self):
        """Test converting frames to video file with audio."""
        frames = [Image.new('RGB', (576, 320)) for _ in range(4)]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_video.mp4"
            audio_path = Path(temp_dir) / "test_audio.mp3"
            audio_path.touch()
            
            with patch('subprocess.run') as mock_run:
                self.generator.frames_to_video(
                    frames=frames,
                    output_path=output_path,
                    fps=8,
                    audio_path=audio_path
                )
                
                # Verify subprocess was called
                mock_run.assert_called_once()
                call_args = mock_run.call_args[0][0]
                
                # Verify audio parameters are in command
                self.assertIn('-i', call_args)
                self.assertIn(str(audio_path), call_args)


if __name__ == '__main__':
    unittest.main()  
"""Pictures from real local models. The first run downloads the weights from Hugging Face (several GB)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from apexmusic.llm.image import DEFAULT_IMAGE_MODEL, ImageGenerator, generate_image
from tests.live.helpers import (  # pyrefly: ignore[missing-import]  (the import root is src)
    contrast,
    difference,
    landscape,
    load_image_model,
    loading,
    require_gpu,
    show,
)

pytestmark = [pytest.mark.live, pytest.mark.usefixtures("_free_gpu")]


def test_text_to_image(output_folder: Path) -> None:
    # The backend's default, SDXL Turbo, takes up to 9 GiB; Windows swaps what an 8 GB card cannot hold. For less set
    # DIFFUSERS_IMAGE_MODEL, e.g. to stable-diffusion-v1-5/stable-diffusion-v1-5.
    default = 6.5 if sys.platform == "win32" else 9
    require_gpu(3.5 if os.environ.get("DIFFUSERS_IMAGE_MODEL", "").strip() else default)
    model = load_image_model()
    result = generate_image(
        "a wooden cabin beside a mountain lake at sunrise, photograph",
        provider="diffusers",
        model=model,
        size="512x512",
        seed=1,
    )
    path = result.save(output_folder / f"text_to_image{result.suffix}")
    show(path)
    assert (result.provider, result.model) == ("diffusers", model)
    with Image.open(path) as picture:
        assert picture.size == (512, 512)
        assert contrast(np.asarray(picture.convert("RGB"))) > 10


def test_reference_image(output_folder: Path) -> None:
    require_gpu(3.5)
    reference = landscape()
    reference.save(output_folder / "reference.png")
    with ImageGenerator() as generator:
        with loading(DEFAULT_IMAGE_MODEL):
            _ = generator.img2img_pipeline
        (picture,) = generator.generate(
            "oil painting of a green hill under a blue sky, visible brush strokes",
            reference_images=[output_folder / "reference.png"],
            strength=0.6,
            num_inference_steps=25,
            seed=1,
        )
    path = output_folder / "reference_result.png"
    picture.save(path)
    show(path)
    result, original = np.asarray(picture), np.asarray(reference)
    assert picture.size == (512, 512)
    assert contrast(result) > 10
    assert difference(result, original) > 3, "the reference came back unchanged"
    # it still follows the reference: closer to it than to its upside-down version
    assert difference(result, original) < difference(result, original[::-1])

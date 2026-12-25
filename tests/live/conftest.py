"""Fixtures of the live tests."""

import gc
import os
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def output_folder(tmp_path: Path) -> Path:
    """Folder of the results: ``APEXMUSIC_LIVE_OUTPUT``, else a temporary one."""
    configured = os.environ.get("APEXMUSIC_LIVE_OUTPUT", "").strip()
    folder = Path(configured) if configured else tmp_path
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@pytest.fixture
def _free_gpu() -> Iterator[None]:
    """Leave no model on the GPU for the next test."""
    yield
    import torch
    from pyllmrouter.providers import images

    # pyllmrouter keeps its local image model for the whole process and has no public way to drop it
    images._PIPELINES.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

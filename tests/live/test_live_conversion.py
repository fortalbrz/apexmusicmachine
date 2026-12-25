"""Conversion of a synthetic clip with the real AnimeGAN and RAFT models (small downloads on the first run)."""

from pathlib import Path

import pytest

from apexmusic import media
from tests.live.helpers import (  # pyrefly: ignore[missing-import]  (the import root is src)
    check_video,
    decode,
    difference,
    loading,
    require_encoder,
    require_ffmpeg,
    require_gpu,
    show,
)

pytestmark = [pytest.mark.live, pytest.mark.usefixtures("_free_gpu")]


@pytest.mark.parametrize("stabilized", [False, True], ids=["plain", "stabilized"])
def test_cartoon(output_folder: Path, *, stabilized: bool) -> None:
    require_ffmpeg()
    require_encoder("h264_nvenc")
    require_gpu(2)
    from apexmusic.processing.cartoonizer import CartoonizerPipeline, PipelineConfig

    source = output_folder / "conversion_input.mp4"
    picture = ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=2"]
    sound = ["-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
    media.run_ffmpeg([*picture, *sound, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)])

    target = output_folder / f"cartoon_{'stabilized' if stabilized else 'plain'}.mp4"
    config = PipelineConfig(str(source), str(target), batch_size=4, use_temporal_stabilization=stabilized)
    with loading("AnimeGAN or RAFT"):
        pipeline = CartoonizerPipeline(config)
    pipeline.execute()
    show(target)
    pictures = check_video(target, frames=50, size=(320, 240), fps=25, audio=True)
    assert difference(pictures, decode(source)) > 3, "the video was not changed"

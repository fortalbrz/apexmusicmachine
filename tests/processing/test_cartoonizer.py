"""Unit and end-to-end tests for apexmusic.processing.cartoonizer.

The end-to-end tests run the real decoder and encoder processes on tiny clips, with the CPU encoder and an engine that
returns the frames unchanged. Each run has a hard timeout.
"""

import shutil
import subprocess  # noqa: S404
import sys
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch import nn

from apexmusic.media import MediaError, probe, run_ffmpeg
from apexmusic.processing import cartoonizer
from apexmusic.processing.cartoonizer import (
    AnimeGANEngine,
    CartoonizerPipeline,
    FlowWarper,
    MediaProbe,
    PipelineConfig,
    SystemValidator,
    TemporalStabilizedAnimeGAN,
)

# =====================================================================
# Mocks Auxiliares para Redes Neurais (dispensam download de pesos)
# =====================================================================


class MockGeneratorModule(nn.Module):
    """Simula o AnimeGAN reduzindo a intensidade pela metade."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.5


class MockRaftModule(nn.Module):
    """Simula o RAFT retornando fluxo óptico nulo (estático)."""

    def forward(self, curr: torch.Tensor, _prev: torch.Tensor):
        b, _, h, w = curr.shape
        zero_flow = torch.zeros(b, 2, h, w, dtype=curr.dtype, device=curr.device)
        return [zero_flow]


# =====================================================================
# 1. Testes de Configuração e Validação de Sistema
# =====================================================================


class TestSystemValidator(unittest.TestCase):
    """Testa a checagem de requisitos operacionais do host."""

    @patch("shutil.which")
    def test_ffmpeg_not_found(self, mock_which):
        """Deve lançar EnvironmentError se FFmpeg/FFprobe não estiverem no PATH."""
        mock_which.return_value = None
        cfg = PipelineConfig(input_path="in.mp4", output_path="out.mp4")
        with pytest.raises(EnvironmentError, match="FFmpeg ou FFprobe"):
            SystemValidator.validate(cfg)

    @patch("shutil.which", return_value="/usr/bin/ffmpeg")
    @patch("torch.cuda.is_available", return_value=False)
    def test_cuda_unavailable(self, mock_cuda, mock_which):
        """Deve lançar EnvironmentError se não houver GPU NVIDIA disponível."""
        cfg = PipelineConfig(input_path="in.mp4", output_path="out.mp4")
        with pytest.raises(EnvironmentError, match="Dispositivo CUDA não detectado"):
            SystemValidator.validate(cfg)

    @patch("shutil.which", return_value="/usr/bin/ffmpeg")
    @patch("torch.cuda.is_available", return_value=True)
    @patch("subprocess.run")
    def test_encoder_unsupported(self, mock_run, mock_cuda, mock_which):
        """Deve lançar RuntimeError se o FFmpeg não tiver suporte ao codec NVENC solicitado."""
        mock_run.return_value = MagicMock(stdout=" V..... libx264\n V..... libx265")
        cfg = PipelineConfig(input_path="in.mp4", output_path="out.mp4", encoder_codec="h264_nvenc")
        with pytest.raises(RuntimeError, match="não é suportado"):
            SystemValidator.validate(cfg)

    @patch("shutil.which", return_value="/usr/bin/ffmpeg")
    @patch("torch.cuda.is_available", return_value=True)
    @patch("subprocess.run")
    def test_validation_success(self, mock_run, mock_cuda, mock_which):
        """Não deve levantar exceções quando o ambiente estiver 100% compatível."""
        mock_run.return_value = MagicMock(stdout=" V..... h264_nvenc\n V..... hevc_nvenc")
        cfg = PipelineConfig(input_path="in.mp4", output_path="out.mp4", encoder_codec="hevc_nvenc")
        SystemValidator.validate(cfg)


# =====================================================================
# 2. Testes de Extração de Metadados (MediaProbe)
# =====================================================================


def _video_stream(**fields: object) -> dict:
    stream = {"index": 0, "codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "30/1"}
    return stream | fields


def _extract(*streams: dict, duration: str = "10.5") -> cartoonizer.VideoMetadata:
    with patch.object(cartoonizer, "probe", return_value={"streams": list(streams), "format": {"duration": duration}}):
        return MediaProbe.extract_metadata("video.mp4")


class TestMediaProbe:
    """Testa a inspeção de fluxos de vídeo e áudio via FFprobe."""

    def test_extract_metadata_standard(self):
        """Valida o cálculo de FPS fracionário, dimensões e detecção de áudio."""
        video = _video_stream(r_frame_rate="60000/1001", nb_frames="1800")
        meta = _extract(video, {"index": 1, "codec_type": "audio", "codec_name": "aac", "sample_rate": "44100"})
        assert (meta.width, meta.height) == (1920, 1080)
        assert meta.fps == pytest.approx(59.94, abs=0.01)
        assert meta.rate == "60000/1001"
        assert meta.total_frames == 1800
        assert meta.has_audio is True
        assert meta.audio_codec == "aac"
        assert meta.audio_rate == 44100

    def test_extract_metadata_fallback_duration(self):
        """Valida o cálculo do total de frames quando 'nb_frames' está ausente no cabeçalho."""
        meta = _extract(_video_stream())
        assert meta.total_frames == 315  # 10.5s * 30fps
        assert meta.has_audio is False

    @pytest.mark.parametrize(
        ("r_rate", "avg_rate", "expected"),
        [
            ("90000/1", "21600000/720073", "21600000/720073"),  # the time base, not a rate
            ("30/1", "160/11", "30"),  # legitimate variable frame rate: the average would lose frames
            ("0/0", "25/1", "25"),
            ("0/0", "0/0", "30"),
            ("90000/1", "0/0", "30"),
        ],
    )
    def test_frame_rate(self, r_rate: str, avg_rate: str, expected: str):
        meta = _extract(_video_stream(r_frame_rate=r_rate, avg_frame_rate=avg_rate))
        numerator, _, denominator = expected.partition("/")
        assert meta.fps == pytest.approx(int(numerator) / int(denominator or 1), rel=1e-9)

    def test_rotation_swaps_the_size_and_inverts_the_pixel_aspect(self):
        side_data = [{"side_data_type": "Display Matrix", "rotation": -90}]
        meta = _extract(_video_stream(sample_aspect_ratio="32:27", side_data_list=side_data))
        assert (meta.width, meta.height, meta.sample_aspect) == (1080, 1920, "27/32")

    @pytest.mark.parametrize("value", ["N/A", "0:1", None])
    def test_undefined_pixel_aspect_is_square(self, value: str | None):
        assert _extract(_video_stream(sample_aspect_ratio=value)).sample_aspect == "1/1"

    def test_only_untagged_hd_is_assumed_to_be_bt709(self):
        assert _extract(_video_stream()).assume_bt709 is True
        assert _extract(_video_stream(color_space="smpte170m")).assume_bt709 is False
        assert _extract(_video_stream(width=640, height=480)).assume_bt709 is False

    def test_music_file_with_cover_art_has_no_video(self):
        cover = _video_stream(disposition={"attached_pic": 1})
        with pytest.raises(MediaError, match="no video stream"):
            _extract({"index": 1, "codec_type": "audio", "codec_name": "mp3"}, cover)


# =====================================================================
# 3. Testes do Operador de Warping e Consistência Temporal
# =====================================================================


class TestFlowWarperAndTemporalConsistency(unittest.TestCase):
    """Testa a deformação de tensores por optical flow e o blending recorrente."""

    def setUp(self):
        self.warper = FlowWarper()
        # never download the RAFT weights
        raft = patch("torchvision.models.optical_flow.raft_small", return_value=MockRaftModule())
        raft.start()
        self.addCleanup(raft.stop)

    def test_flow_warper_identity(self):
        """Fluxo óptico com magnitude zero deve retornar exatamente o tensor de entrada."""
        tensor = torch.randn(1, 3, 32, 32, dtype=torch.float32)
        zero_flow = torch.zeros(1, 2, 32, 32, dtype=torch.float32)

        warped = self.warper(tensor, zero_flow)

        assert warped.shape == tensor.shape
        torch.testing.assert_close(warped, tensor, atol=1e-5, rtol=1e-5)

    def test_flow_warper_horizontal_shift(self):
        """Testa se uma translação horizontal positiva no fluxo desloca o sinal no grid."""
        # Cria uma linha vertical de 1s na coluna 4
        tensor = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
        tensor[0, 0, :, 4] = 1.0

        # FlowWarper é um warp reverso: cada posição de saída j amostra da posição j+dx
        # na fonte. Com flow_x = +2, a saída col j amostra de source col j+2,
        # portanto o sinal em source col 4 aparece em output col 4-2 = 2.
        flow = torch.zeros(1, 2, 16, 16, dtype=torch.float32)
        flow[:, 0, :, :] = 2.0

        warped = self.warper(tensor, flow)

        assert warped[0, 0, 8, 2].item() > 0.8

    @patch("torch.hub.load")
    def test_temporal_stabilizer_first_frame(self, mock_hub):
        """No primeiro frame (sem histórico prévio), a saída deve ser a estilização direta."""
        mock_hub.return_value = MagicMock()
        stabilizer = TemporalStabilizedAnimeGAN(device="cpu")
        stabilizer.animegan = MockGeneratorModule()

        frame = torch.rand(1, 3, 32, 32)
        out = stabilizer.forward_frame(frame)

        torch.testing.assert_close(out, frame * 0.5)
        assert stabilizer.prev_orig_frame is not None
        assert stabilizer.prev_stylized_frame is not None

    @patch("torch.hub.load")
    def test_temporal_stabilizer_recurrent_blend(self, mock_hub):
        """Em frames idênticos sequenciais, o blending temporal deve preservar o resultado."""
        mock_hub.return_value = MagicMock()
        stabilizer = TemporalStabilizedAnimeGAN(temporal_blend=0.8, occlusion_threshold=0.2, device="cpu")
        stabilizer.animegan = MockGeneratorModule()
        stabilizer.raft = MockRaftModule()

        frame1 = torch.ones(1, 3, 32, 32) * 0.4
        frame2 = torch.ones(1, 3, 32, 32) * 0.4

        _ = stabilizer.forward_frame(frame1)
        out2 = stabilizer.forward_frame(frame2)

        # Como frame1 == frame2 e flow == 0, a saída estilizada se mantém estável
        torch.testing.assert_close(out2, frame2 * 0.5)

    @patch("torch.hub.load")
    def test_reset_state(self, mock_hub):
        """O método reset_state deve limpar adequadamente a memória de tensores anteriores."""
        mock_hub.return_value = MagicMock()
        stabilizer = TemporalStabilizedAnimeGAN(device="cpu")
        stabilizer.prev_orig_frame = torch.randn(1, 3, 16, 16)
        stabilizer.prev_stylized_frame = torch.randn(1, 3, 16, 16)

        stabilizer.reset_state()
        assert stabilizer.prev_orig_frame is None
        assert stabilizer.prev_stylized_frame is None


class RecordingRaft(nn.Module):
    """Records its input and reports a movement of one pixel in both directions."""

    def forward(self, current: torch.Tensor, previous: torch.Tensor) -> list[torch.Tensor]:
        self.inputs = (current, previous)
        return [torch.ones(current.shape[0], 2, *current.shape[2:])]


def _stabilizer(raft: nn.Module) -> TemporalStabilizedAnimeGAN:
    with patch("torchvision.models.optical_flow.raft_small", return_value=raft), patch("torch.hub.load") as hub:
        hub.return_value.eval.return_value = MockGeneratorModule()
        stabilizer = TemporalStabilizedAnimeGAN(device="cpu")
    assert hub.call_args.kwargs["trust_repo"] is True  # else torch.hub waits for an answer on the console
    return stabilizer


def test_raft_gets_a_bounded_copy_in_the_range_it_expects():
    """The flow is computed on a small picture in [-1, 1] and scaled back to pixels of the full-size frame."""
    raft = RecordingRaft()
    stabilizer = _stabilizer(raft)
    frame = torch.rand(1, 3, 200, 1920) * 2 - 1
    flow = stabilizer._estimate_flow(frame, frame)
    for image in raft.inputs:
        assert image.shape == (1, 3, 128, 960)
        assert -1.0 <= image.min() < -0.1
        assert 0.1 < image.max() <= 1.0
    assert flow.shape == (1, 2, 200, 1920)
    torch.testing.assert_close(flow[0, :, 0, 0], torch.tensor([1920 / 960, 200 / 128]))


@pytest.mark.parametrize(
    ("size", "expected"),
    [((1080, 1920), (544, 960)), ((2160, 3840), (544, 960)), ((90, 160), (128, 160)), ((361, 641), (360, 640))],
)
def test_flow_size(size: tuple[int, int], expected: tuple[int, int]):
    assert cartoonizer._flow_size(*size) == expected


def test_real_raft_accepts_tiny_odd_sized_video():
    """RAFT itself rejects sides below 128 pixels; random weights are enough to exercise its checks."""
    from torchvision.models.optical_flow import raft_small

    stabilizer = _stabilizer(raft_small(weights=None).eval())
    for _ in range(2):
        assert stabilizer.forward_frame(torch.rand(1, 3, 45, 81)).shape == (1, 3, 45, 81)


def test_module_does_not_need_torchvision():
    """Only temporal stabilisation uses torchvision."""
    code = "import sys; sys.modules['torchvision'] = None; import apexmusic.processing.cartoonizer"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)  # noqa: S603


# =====================================================================
# 4. Engines, without a GPU
# =====================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_pixel_values_survive_the_round_trip(dtype: torch.dtype):
    frames = np.arange(256, dtype=np.uint8).repeat(3).reshape(1, 16, 16, 3)
    tensor = cartoonizer._to_model_range(frames, torch.device("cpu"))
    assert tensor.shape == (1, 3, 16, 16)
    assert (tensor.min(), tensor.max()) == (-1.0, 1.0)
    assert cartoonizer._to_rgb24(tensor.to(dtype)) == frames.tobytes()


def _engine_with_memory_for(capacity: int, attempts: list[int]) -> AnimeGANEngine:
    with patch("torch.cuda.Stream"), patch("torch.hub.load") as hub:
        engine = AnimeGANEngine(PipelineConfig("in.mp4", "out.mp4", batch_size=8))
    assert hub.call_args.kwargs["trust_repo"] is True

    def stylize(frames: np.ndarray) -> bytes:
        attempts.append(len(frames))
        if len(frames) > capacity:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return frames.tobytes()

    engine._stylize = stylize
    return engine


def test_batch_is_halved_when_the_gpu_is_out_of_memory():
    attempts: list[int] = []
    engine = _engine_with_memory_for(3, attempts)
    batch = np.arange(8 * 2 * 2 * 3, dtype=np.uint8).reshape(8, 2, 2, 3)
    assert engine.process_batch(batch) == batch.tobytes()
    assert attempts == [8, 4, 2, 2, 2, 2]
    attempts.clear()
    assert engine.process_batch(batch[:3]) == batch[:3].tobytes()
    assert attempts == [2, 1]  # the size that worked is kept


def test_out_of_memory_on_a_single_frame_is_an_error():
    attempts: list[int] = []
    engine = _engine_with_memory_for(0, attempts)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        engine.process_batch(np.zeros((8, 2, 2, 3), dtype=np.uint8))
    assert attempts == [8, 4, 2, 1]


# =====================================================================
# 5. FFmpeg processes and options
# =====================================================================


def test_chatty_process_cannot_block_and_its_last_words_are_kept():
    """More text than a pipe holds must not stop the process."""
    code = "import sys; sys.stderr.write(('y' * 99 + '\\n') * 5000 + 'the reason'); sys.exit(3)"
    with cartoonizer._FFmpegPipe([sys.executable, "-c", code]) as pipe:
        assert pipe.process.wait(30) == 3
        message = str(pipe.failure("encoding"))
    assert message.startswith("encoding failed (ffmpeg exit code 3)")
    assert message.endswith("the reason")
    assert len(message) < 4000


def test_process_does_not_read_the_console():
    """Ffmpeg obeys keys: with an inherited stdin a 'q' ends the video early."""
    code = (
        "import sys; from apexmusic.processing.cartoonizer import _FFmpegPipe\n"
        "with _FFmpegPipe([sys.executable, '-c', 'import sys; sys.exit(len(sys.stdin.read()))']) as pipe:\n"
        "    sys.exit(pipe.process.wait(30))"
    )
    subprocess.run([sys.executable, "-c", code], input=b"q", check=True, timeout=120)  # noqa: S603


def test_stop_ends_a_process_that_never_would():
    with cartoonizer._FFmpegPipe([sys.executable, "-c", "import time; time.sleep(600)"]) as pipe:
        assert pipe.process.poll() is None
    assert pipe.process.poll() is not None
    assert not pipe._log_reader.is_alive()


@pytest.mark.skipif(sys.platform != "win32", reason="package managers on Windows install ffmpeg behind a launcher")
def test_stop_ends_the_program_behind_a_launcher():
    program = "import sys, time; print('ready', file=sys.stderr, flush=True); time.sleep(600)"
    launcher = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {program!r}])"
    with cartoonizer._FFmpegPipe([sys.executable, "-c", launcher]) as pipe:
        deadline = time.monotonic() + 30
        while not pipe._log and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pipe._log
    assert not pipe._log_reader.is_alive()  # the program held the other end of its stderr


def test_encoder_that_fails_at_the_very_end_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    code = "import sys; sys.stdin.buffer.read(); sys.exit('disk full')"
    monkeypatch.setattr(cartoonizer, "_FFMPEG", [sys.executable, "-c", code])
    meta = cartoonizer.VideoMetadata(width=2, height=2, fps=25.0, total_frames=1, has_audio=False)
    with cartoonizer.NVENCWriter(PipelineConfig("in.mp4", str(tmp_path / "out.mp4")), meta) as writer:
        writer.write_bytes(b"\0" * 12)
        with pytest.raises(MediaError, match=r"encoding .* \(ffmpeg exit code 1\): disk full"):
            writer.close()


@pytest.mark.parametrize("failure", ["encoder", "locked"])
def test_only_an_unfinished_video_is_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str):
    """A finished video whose final name cannot be taken is the result of hours of work."""
    code = "import sys; open(sys.argv[-1], 'wb').write(sys.stdin.buffer.read())"
    if failure == "encoder":
        code += "; sys.exit(1)"
    monkeypatch.setattr(cartoonizer, "_FFMPEG", [sys.executable, "-c", code])
    output = tmp_path / "out.mp4"
    output.write_bytes(b"earlier result")
    if failure == "locked":
        monkeypatch.setattr(Path, "replace", MagicMock(side_effect=PermissionError("in use")))
    meta = cartoonizer.VideoMetadata(width=2, height=2, fps=25.0, total_frames=1, has_audio=False)
    message = r"encoding .* failed" if failure == "encoder" else r"cannot replace .*in use.*out\.partial\.mp4"
    with cartoonizer.NVENCWriter(PipelineConfig("in.mp4", str(output)), meta) as writer:
        writer.write_bytes(b"\0" * 12)
        with pytest.raises(MediaError, match=message):
            writer.close()
    assert output.read_bytes() == b"earlier result"
    partial = tmp_path / "out.partial.mp4"
    assert partial.exists() is (failure == "locked")
    assert failure == "encoder" or partial.read_bytes() == b"\0" * 12


def test_encoder_options():
    """NVENC and the software encoders have different names for the same settings."""
    nvenc = cartoonizer._encoder_args(PipelineConfig("in.mp4", "out.mp4"))
    assert nvenc == ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc:v", "vbr", "-cq", "19", "-b:v", "0"]
    x264 = cartoonizer._encoder_args(PipelineConfig("in.mp4", "out.mp4", encoder_codec="libx264", cq=23))
    assert x264 == ["-c:v", "libx264", "-preset", "medium", "-crf", "23"]
    own_preset = PipelineConfig("in.mp4", "out.mp4", encoder_codec="libx264", preset="veryfast")
    assert "veryfast" in cartoonizer._encoder_args(own_preset)
    hevc = PipelineConfig("in.mp4", "out.mp4", encoder_codec="hevc_nvenc")
    assert cartoonizer._encoder_args(hevc)[-2:] == ["-tag:v", "hvc1"]
    hevc.output_path = "out.mkv"
    assert "-tag:v" not in cartoonizer._encoder_args(hevc)


# =====================================================================
# 6. End to end with real ffmpeg processes
# =====================================================================

TIMEOUT = 60.0


class IdentityEngine:
    """Stands in for the GPU models and returns the frames unchanged."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def process_batch(self, batch: np.ndarray) -> bytes:
        return batch.tobytes()


class Runner:
    """Runs the pipeline on the CPU with a hard timeout and checks that nothing is left behind."""

    def __init__(self) -> None:
        self.pipes: list[cartoonizer._FFmpegPipe] = []
        self.engine: Callable[[PipelineConfig], object] = IdentityEngine

    def __call__(self, source: Path, output: Path, **settings: object) -> None:
        options: dict = {"encoder_codec": "libx264", "preset": "p1", "batch_size": 2, "use_hwaccel_decode": False}
        config = PipelineConfig(str(source), str(output), use_temporal_stabilization=False, **(options | settings))
        errors: list[BaseException] = []

        def work() -> None:
            try:
                CartoonizerPipeline(config).execute()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=work, daemon=True)
        with patch.object(cartoonizer, "AnimeGANEngine", self.engine):
            thread.start()
            thread.join(TIMEOUT)
        if thread.is_alive():
            for pipe in self.pipes:
                pipe._kill()
            pytest.fail(f"the pipeline did not finish in {TIMEOUT:.0f} s")
        for pipe in self.pipes:
            assert pipe.process.poll() is not None
            assert not pipe._log_reader.is_alive()  # its stderr is closed: no child of a launcher survived either
        assert not list(output.parent.glob("*.partial*"))
        if errors:
            raise errors[0]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Runner:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    runner = Runner()
    start = cartoonizer._FFmpegPipe.__init__

    def recording_start(pipe: cartoonizer._FFmpegPipe, command: list[str], **kwargs: int) -> None:
        start(pipe, command, **kwargs)
        runner.pipes.append(pipe)

    monkeypatch.setattr(cartoonizer._FFmpegPipe, "__init__", recording_start)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    return runner


def _make(path: Path, *args: str, size: str = "160x90", seconds: float = 2, codec: str = "libx264") -> Path:
    """Write a test picture at 25 frames per second; ``args`` go between the first input and the output."""
    source = ["-f", "lavfi", "-i", f"testsrc=s={size}:r=25:d={seconds}"]
    run_ffmpeg([*source, *args, "-c:v", codec, str(path)])
    return path


def _tone(seconds: float) -> list[str]:
    return ["-f", "lavfi", "-i", f"sine=d={seconds}"]


def _stream(path: Path, kind: str = "video") -> dict:
    return next(s for s in probe(path)["streams"] if s["codec_type"] == kind)


def _pixels(path: Path, *, matrix: str = "auto") -> np.ndarray:
    """Decode all frames the way a player shows them."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"scale=in_color_matrix={matrix}"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, capture_output=True, check=True, timeout=60, stdin=subprocess.DEVNULL).stdout  # noqa: S603
    stream = _stream(path)
    shape = (stream["height"], stream["width"])
    if any(abs(d.get("rotation", 0)) == 90 for d in stream.get("side_data_list", [])):
        shape = shape[::-1]
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, *shape, 3).astype(np.int16)


def _difference(first: np.ndarray, second: np.ndarray) -> float:
    assert first.shape == second.shape
    return float(np.abs(first - second).mean())


def test_normal_video(run: Runner, tmp_path: Path):
    """25 batches: more than the queues of both directions hold."""
    source = _make(tmp_path / "in.mp4", *_tone(2), "-pix_fmt", "yuv420p", "-c:a", "aac")
    output = tmp_path / "new folder" / "out.mp4"
    run(source, output)
    assert _difference(_pixels(source), _pixels(output)) < 6
    assert _stream(output)["r_frame_rate"] == "25/1"
    assert _stream(output, "audio")["codec_name"] == "aac"
    assert len(run.pipes) == 2


def test_long_video(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mp4", *_tone(30), "-pix_fmt", "yuv420p", "-c:a", "aac", seconds=30)
    run(source, tmp_path / "out.mp4", batch_size=8)
    assert _stream(tmp_path / "out.mp4")["nb_frames"] == "750"


def test_rotated_video_is_upright(run: Runner, tmp_path: Path):
    flat = _make(tmp_path / "flat.mp4", "-pix_fmt", "yuv420p", seconds=1)
    source = tmp_path / "in.mp4"
    run_ffmpeg(["-display_rotation", "90", "-i", str(flat), "-c", "copy", str(source)])
    assert _stream(source)["side_data_list"][0]["rotation"] == 90
    run(source, tmp_path / "out.mp4")
    assert _pixels(tmp_path / "out.mp4").shape == (25, 160, 90, 3)
    assert _difference(_pixels(source), _pixels(tmp_path / "out.mp4")) < 6


def test_rotate_tag_without_display_matrix_is_ignored_like_ffmpeg_does(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mkv", "-pix_fmt", "yuv420p", "-metadata:s:v:0", "rotate=90", seconds=1)
    assert _stream(source)["tags"]["ROTATE"] == "90"
    run(source, tmp_path / "out.mp4")
    assert _difference(_pixels(source), _pixels(tmp_path / "out.mp4")) < 6


def test_variable_frame_rate_keeps_its_duration(run: Runner, tmp_path: Path):
    jitter = "settb=1/90000,setpts=N*3600+mod(N*N*37\\,11)*700"
    timing = ["-fps_mode", "passthrough", "-enc_time_base", "1/90000", "-video_track_timescale", "90000", "-bf", "0"]
    source = _make(tmp_path / "in.mp4", *_tone(8), "-vf", jitter, *timing, "-pix_fmt", "yuv420p", seconds=8)
    assert _stream(source)["r_frame_rate"] == "90000/1"
    run(source, tmp_path / "out.mp4")
    video = _stream(tmp_path / "out.mp4")
    assert int(video["nb_frames"]) == pytest.approx(200, abs=2)
    assert float(video["duration"]) == pytest.approx(8, abs=0.1)


@pytest.mark.parametrize("seconds", [1, 6])
def test_audio_length_does_not_change_the_picture(run: Runner, tmp_path: Path, seconds: int):
    source = _make(tmp_path / "in.mp4", *_tone(seconds), "-pix_fmt", "yuv420p", seconds=4)
    run(source, tmp_path / "out.mp4")
    assert _stream(tmp_path / "out.mp4")["nb_frames"] == "100"
    assert float(_stream(tmp_path / "out.mp4", "audio")["duration"]) == pytest.approx(seconds, abs=0.1)


def test_video_that_starts_after_the_audio_stays_in_sync(run: Runner, tmp_path: Path):
    clip = _make(tmp_path / "clip.mp4", "-pix_fmt", "yuv420p", seconds=1)
    source = tmp_path / "in.mp4"
    late = ["-itsoffset", "1", "-i", str(clip)]
    run_ffmpeg([*_tone(3), *late, "-map", "0:a", "-map", "1:v", "-c:v", "copy", str(source)])
    assert float(_stream(source)["start_time"]) == pytest.approx(1)
    run(source, tmp_path / "out.mp4")
    assert _stream(tmp_path / "out.mp4")["nb_frames"] == "50"  # the first picture fills the gap


def _flash_and_beep(path: Path) -> tuple[float, float]:
    """Return when the first white picture is shown and when the first sound is heard, as a player does it."""
    flash = int(np.argmax(_pixels(path).mean(axis=(1, 2, 3)) > 128)) / 25
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0"]
    command += ["-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    raw = subprocess.run(command, capture_output=True, check=True, timeout=60, stdin=subprocess.DEVNULL).stdout  # noqa: S603
    return flash, int(np.argmax(np.abs(np.frombuffer(raw, dtype=np.int16).astype(int)) > 500)) / 8000


@pytest.mark.parametrize("late", ["video", "audio"])
@pytest.mark.parametrize("suffix", [".ts", ".mpg", ".mkv", ".mp4"])
def test_streams_that_start_apart_stay_in_sync(run: Runner, tmp_path: Path, suffix: str, late: str):
    """In MPEG-TS and MPEG-PS ffmpeg counts the time from the first of the streams that are in use."""
    picture = "drawbox=color=white:t=fill:enable='gte(t,2)'" + (",trim=start=1" if late == "video" else "")
    sound = "volume=0:enable='lt(t,2)'" + (",atrim=start=1" if late == "audio" else "")
    source = tmp_path / f"in{suffix}"
    inputs = ["-f", "lavfi", "-i", "color=black:s=160x90:r=25:d=4", "-f", "lavfi", "-i", "sine=d=4:r=44100"]
    codecs = ["-c:v", "mpeg2video" if suffix == ".mpg" else "libx264", "-pix_fmt", "yuv420p", "-c:a", "mp2"]
    run_ffmpeg([*inputs, "-vf", picture, "-af", sound, "-fps_mode", "passthrough", *codecs, str(source)])
    offset = float(_stream(source)["start_time"]) - float(_stream(source, "audio")["start_time"])
    assert offset == pytest.approx(1 if late == "video" else -1, abs=0.1)
    run(source, tmp_path / "out.mp4")
    assert _flash_and_beep(tmp_path / "out.mp4") == pytest.approx((2, 2), abs=0.08)


def test_odd_size_is_padded(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mkv", size="161x91", codec="ffv1")
    run(source, tmp_path / "out.mp4")
    result = _pixels(tmp_path / "out.mp4")
    assert result.shape == (50, 92, 162, 3)
    assert _difference(_pixels(source), result[:, :91, :161]) < 10  # the source has full chroma resolution


def test_audio_the_container_does_not_take_is_converted(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mkv", *_tone(2), "-c:a", "wmav2")
    run(source, tmp_path / "out.mp4")
    assert _stream(tmp_path / "out.mp4", "audio")["codec_name"] == "aac"
    assert int(_stream(tmp_path / "out.mp4")["nb_frames"]) == pytest.approx(50, abs=1)


@pytest.mark.parametrize(
    ("rate", "output", "codec"),
    [(8000, "out.mp4", "aac"), (12000, "out.mp4", "aac"), (16000, "out.mp4", "mp3"), (8000, "out.mov", "mp3")],
)
def test_mp3_is_copied_unless_mp4_forbids_its_sample_rate(
    run: Runner, tmp_path: Path, rate: int, output: str, codec: str
):
    source = _make(tmp_path / "in.mkv", *_tone(1), "-c:a", "libmp3lame", "-ar", str(rate), seconds=1)
    run(source, tmp_path / output)
    assert _stream(tmp_path / output, "audio")["codec_name"] == codec


def test_first_of_several_video_streams_is_used(run: Runner, tmp_path: Path):
    larger = ["-f", "lavfi", "-i", "color=red:s=320x180:r=25:d=2", "-map", "0:v", "-map", "1:v"]
    larger += ["-disposition:v", "default"]  # without -map ffmpeg would now choose the larger one
    source = _make(tmp_path / "in.mkv", *larger, "-pix_fmt", "yuv420p")
    run(source, tmp_path / "out.mp4")
    assert _difference(_pixels(source), _pixels(tmp_path / "out.mp4")) < 6


@pytest.mark.parametrize("space", ["bt709", "unknown"])
def test_hd_colours_are_kept_and_tagged(run: Runner, tmp_path: Path, space: str):
    colour = "scale=out_color_matrix=bt709,format=yuv420p,setparams=colorspace=" + space
    picture = ["-f", "lavfi", "-i", "color=0x20BF40:s=1280x720:r=25:d=0.2"]
    source = tmp_path / "in.mp4"
    run_ffmpeg([*picture, "-vf", colour, "-c:v", "libx264", str(source)])
    assert _stream(source).get("color_space", "unknown") == space
    run(source, tmp_path / "out.mp4")
    assert _difference(_pixels(source, matrix="bt709"), _pixels(tmp_path / "out.mp4", matrix="bt709")) < 4
    video = _stream(tmp_path / "out.mp4")
    assert {video[k] for k in ("color_space", "color_primaries", "color_transfer")} == {"bt709"}


def test_pixel_aspect_is_kept(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mp4", "-vf", "setsar=32/27", "-pix_fmt", "yuv420p", seconds=1)
    run(source, tmp_path / "out.mp4")
    assert _stream(tmp_path / "out.mp4")["sample_aspect_ratio"] == "32:27"


def test_hevc_is_tagged_for_apple_players(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mp4", "-pix_fmt", "yuv420p", seconds=1)
    run(source, tmp_path / "out.mov", encoder_codec="libx265")
    assert _stream(tmp_path / "out.mov")["codec_tag_string"] == "hvc1"


def test_encoder_that_cannot_start_is_reported(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mp4", "-pix_fmt", "yuv420p", seconds=8)
    output = tmp_path / "out.mp4"
    output.write_bytes(b"earlier result")
    with pytest.raises(MediaError, match=r"encoding .*out\.mp4 failed .*(?s:.*)nonsense"):
        run(source, output, preset="nonsense")
    assert output.read_bytes() == b"earlier result"


def test_encoder_that_ends_early_is_reported(run: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    options = ["-c:v", "libx264", "-frames:v", "20"]
    monkeypatch.setattr(cartoonizer, "_encoder_args", lambda _config: options)
    source = _make(tmp_path / "in.mp4", "-pix_fmt", "yuv420p", size="640x360", seconds=8)
    with pytest.raises(MediaError, match="encoding"):
        run(source, tmp_path / "out.mp4", batch_size=8)
    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("victim", [cartoonizer.NVDECReader, cartoonizer.NVENCWriter])
def test_process_that_dies_during_the_run_is_reported(run: Runner, tmp_path: Path, victim: type):
    class Killer(IdentityEngine):
        calls = 0

        def process_batch(self, batch: np.ndarray) -> bytes:
            self.calls += 1
            if self.calls == 5:
                next(pipe for pipe in run.pipes if isinstance(pipe, victim))._kill()
            return batch.tobytes()

    run.engine = Killer
    source = _make(tmp_path / "in.mp4", "-pix_fmt", "yuv420p", size="640x360", seconds=8)
    with pytest.raises(MediaError, match="decoding" if victim is cartoonizer.NVDECReader else "encoding"):
        run(source, tmp_path / "out.mp4")
    assert not (tmp_path / "out.mp4").exists()


def test_engine_failure_keeps_the_earlier_output(run: Runner, tmp_path: Path):
    class Broken(IdentityEngine):
        def process_batch(self, batch: np.ndarray) -> NoReturn:
            raise ZeroDivisionError("model failed")

    run.engine = Broken
    source = _make(tmp_path / "in.mp4", *_tone(8), "-pix_fmt", "yuv420p", seconds=8)
    output = tmp_path / "out.mp4"
    output.write_bytes(b"earlier result")
    with pytest.raises(ZeroDivisionError, match="model failed"):
        run(source, output)
    assert output.read_bytes() == b"earlier result"
    assert len(run.pipes) == 2


def test_truncated_input_is_converted_with_a_warning(run: Runner, tmp_path: Path, caplog: pytest.LogCaptureFixture):
    whole = _make(tmp_path / "whole.mkv", *_tone(8), "-pix_fmt", "yuv420p", "-c:a", "aac", seconds=8)
    source = tmp_path / "in.mkv"
    source.write_bytes(whole.read_bytes()[: whole.stat().st_size // 3])
    run(source, tmp_path / "out.mp4")
    assert 0 < int(_stream(tmp_path / "out.mp4")["nb_frames"]) < 150
    assert "it may be damaged" in caplog.text
    assert "File ended prematurely" in caplog.text


def test_input_without_any_decodable_frame_is_an_error(run: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mp4", *_tone(8), "-pix_fmt", "yuv420p", "-c:a", "aac", seconds=8)
    data = source.read_bytes()
    start, end = data.index(b"mdat") + 4, data.index(b"moov") - 4
    source.write_bytes(data[:start] + b"\xff" * (end - start) + data[end:])
    with pytest.raises(MediaError, match=r"decoding .*in\.mp4 \(after 0 frames\) failed .*(?s:.*)Invalid"):
        run(source, tmp_path / "out.mp4")
    assert not (tmp_path / "out.mp4").exists()


# ---------------------------------------------------------------------
# Rejected before the models are loaded
# ---------------------------------------------------------------------


@pytest.fixture
def no_engine(run: Runner) -> Runner:
    run.engine = MagicMock(side_effect=AssertionError("the model was loaded"))
    return run


@pytest.mark.parametrize(
    ("output", "settings", "message"),
    [
        ("out.webm", {}, "extension must be .mp4, .mov, .mkv"),
        ("", {}, "extension must be"),
        ("out.mp4", {"encoder_codec": "mpeg4"}, "unsupported encoder 'mpeg4'"),
        ("out.mp4", {"batch_size": 0}, "batch_size"),
        ("folder.mp4", {}, "is a directory"),
        ("IN.mp4" if sys.platform == "win32" else "./in.mp4", {}, "overwrite the input"),
    ],
)
def test_bad_settings(no_engine: Runner, tmp_path: Path, output: str, settings: dict, message: str):
    (tmp_path / "in.mp4").write_bytes(b"source")
    (tmp_path / "folder.mp4").mkdir()
    with pytest.raises(ValueError, match=message):
        no_engine(tmp_path / "in.mp4", tmp_path / output if output else Path(), **settings)
    assert (tmp_path / "in.mp4").read_bytes() == b"source"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows locks open files")
def test_locked_output_is_noticed_before_the_work(no_engine: Runner, tmp_path: Path):
    source = _make(tmp_path / "in.mp4", "-pix_fmt", "yuv420p", seconds=1)
    output = tmp_path / "out.mp4"
    output.write_bytes(b"earlier result")
    with output.open("rb"), pytest.raises(MediaError, match=r"cannot replace .*out\.mp4"):
        no_engine(source, output)
    assert output.read_bytes() == b"earlier result"


def test_checking_the_output_does_not_touch_it(tmp_path: Path):
    output = tmp_path / "Out.mp4"
    output.write_bytes(b"earlier result")
    before = output.stat()
    spelling = "OUT.mp4" if sys.platform == "win32" else "Out.mp4"  # Windows finds the file by any spelling
    cartoonizer._check_config(PipelineConfig(str(tmp_path / "in.mp4"), str(tmp_path / spelling)))
    assert [path.name for path in tmp_path.iterdir()] == ["Out.mp4"]
    assert output.stat() == before
    assert output.read_bytes() == b"earlier result"


def test_partial_file_name_cannot_be_the_input(no_engine: Runner, tmp_path: Path):
    config = PipelineConfig(str(tmp_path / "a.partial.mp4"), str(tmp_path / "a.mp4"))
    Path(config.input_path).write_bytes(b"source")
    with pytest.raises(ValueError, match="overwrite the input"):
        CartoonizerPipeline(config)


@pytest.mark.parametrize("content", [None, b"this is not a video" * 100])
def test_unreadable_input(no_engine: Runner, tmp_path: Path, content: bytes | None):
    source = tmp_path / "in.mp4"
    if content is not None:
        source.write_bytes(content)
    with pytest.raises(MediaError, match=r"in\.mp4"):
        no_engine(source, tmp_path / "out.mp4")
    assert not no_engine.pipes


def test_input_without_video(no_engine: Runner, tmp_path: Path):
    source = tmp_path / "in.m4a"
    run_ffmpeg([*_tone(1), str(source)])
    with pytest.raises(MediaError, match="no video stream"):
        no_engine(source, tmp_path / "out.mp4")


@pytest.mark.parametrize("temporal", [True, False])
def test_engine_follows_the_configuration(run: Runner, tmp_path: Path, temporal: bool):
    source = _make(tmp_path / "in.mp4", "-pix_fmt", "yuv420p", seconds=1)
    config = PipelineConfig(
        str(source), str(tmp_path / "out.mp4"), encoder_codec="libx264", use_temporal_stabilization=temporal
    )
    with (
        patch.object(cartoonizer, "AnimeGANEngine") as plain,
        patch.object(cartoonizer, "TemporalAnimeGANEngine") as stabilised,
    ):
        pipeline = CartoonizerPipeline(config)
    assert pipeline.engine is (stabilised if temporal else plain).return_value
    assert not run.pipes  # no process waits while the models load

"""Unit tests for apexmusic.processing.cartoonizer."""
import json
import sys
import unittest
from queue import Queue
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch import nn

# torchvision is an optional heavy dep; mock it before importing cartoonizer so
# the module-level `from torchvision.models.optical_flow import …` doesn't fail.
_mock_tv = MagicMock()
_STUBBED = [
    name
    for name in ("torchvision", "torchvision.models", "torchvision.models.optical_flow")
    if name not in sys.modules
]
_STUBS = {
    "torchvision": _mock_tv,
    "torchvision.models": _mock_tv.models,
    "torchvision.models.optical_flow": _mock_tv.models.optical_flow,
}
for _name in _STUBBED:
    sys.modules[_name] = _STUBS[_name]

from apexmusic.processing.cartoonizer import (  # noqa: E402
    CartoonizerPipeline,
    FlowWarper,
    MediaProbe,
    NVDECReader,
    NVENCWriter,
    PipelineConfig,
    SystemValidator,
    TemporalStabilizedAnimeGAN,
    VideoMetadata,
)

# The stubs are only needed while cartoonizer is imported (it keeps its own references). Leaving a
# MagicMock "torchvision" in sys.modules breaks any later `import diffusers` in the same session.
for _name in _STUBBED:
    sys.modules.pop(_name, None)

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

class TestMediaProbe(unittest.TestCase):
    """Testa a inspeção de fluxos de vídeo e áudio via FFprobe."""

    @patch("subprocess.run")
    def test_extract_metadata_standard(self, mock_run):
        """Valida o cálculo de FPS fracionário, dimensões e detecção de áudio."""
        video_json = json.dumps({
            "streams": [{
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "60000/1001",  # ~59.94 FPS
                "nb_frames": "1800"
            }]
        })
        audio_json = json.dumps({"streams": [{"index": 1}]})

        mock_run.side_effect = [
            MagicMock(stdout=video_json),
            MagicMock(stdout=audio_json),
        ]

        meta = MediaProbe.extract_metadata("video.mp4")
        assert meta.width == 1920
        assert meta.height == 1080
        assert pytest.approx(meta.fps, 0.01) == 59.94
        assert meta.total_frames == 1800
        assert meta.has_audio is True

    @patch("subprocess.run")
    def test_extract_metadata_fallback_duration(self, mock_run):
        """Valida o cálculo do total de frames quando 'nb_frames' está ausente no cabeçalho."""
        video_json = json.dumps({
            "streams": [{
                "width": 1280,
                "height": 720,
                "r_frame_rate": "30/1"
            }],
            "format": {"duration": "10.5"}  # 10.5s * 30fps = 315 frames
        })
        audio_json = json.dumps({"streams": []})

        mock_run.side_effect = [
            MagicMock(stdout=video_json),
            MagicMock(stdout=audio_json),
        ]

        meta = MediaProbe.extract_metadata("video_stream.mp4")
        assert meta.total_frames == 315
        assert meta.has_audio is False


# =====================================================================
# 3. Testes do Operador de Warping e Consistência Temporal
# =====================================================================

class TestFlowWarperAndTemporalConsistency(unittest.TestCase):
    """Testa a deformação de tensores por optical flow e o blending recorrente."""

    def setUp(self):
        self.warper = FlowWarper()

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


# =====================================================================
# 4. Testes de I/O Multithreaded com Pipes FFmpeg (NVDEC & NVENC)
# =====================================================================

class TestNVDECReaderAndNVENCWriter(unittest.TestCase):
    """Testa a fila de lotes assíncronos e o streaming de bytes para o subprocesso."""

    @patch("subprocess.Popen")
    def test_nvdec_reader_batching(self, mock_popen):
        """Valida a leitura de frames brutos do stdout e o empacotamento no tamanho do lote."""
        width, height = 8, 8
        frame_bytes = width * height * 3
        dummy_frame = b"\xFF" * frame_bytes

        # Simula a leitura de 3 frames seguida por EOF (b"")
        mock_stdout = MagicMock()
        mock_stdout.read.side_effect = [dummy_frame, dummy_frame, dummy_frame, b""]
        mock_proc = MagicMock()
        mock_proc.stdout = mock_stdout
        mock_popen.return_value = mock_proc

        cfg = PipelineConfig(input_path="dummy.mp4", output_path="out.mp4", batch_size=2)
        meta = VideoMetadata(width=width, height=height, fps=30.0, total_frames=3, has_audio=False)
        frame_queue = Queue()

        reader = NVDECReader(cfg, meta, frame_queue)
        # Executa a rotina interna diretamente de forma síncrona
        reader._worker()

        # Primeiro lote completo com batch_size = 2
        batch1 = frame_queue.get()
        assert len(batch1) == 2
        assert isinstance(batch1[0], np.ndarray)
        assert batch1[0].shape == (8, 8, 3)

        # Segundo lote remanescente com 1 frame
        batch2 = frame_queue.get()
        assert len(batch2) == 1

        # Sentinela de finalização
        sentinel = frame_queue.get()
        assert sentinel is None

    @patch("subprocess.Popen")
    def test_nvenc_writer_stream(self, mock_popen):
        """Valida o envio de streams de bytes brutos para o stdin do FFmpeg."""
        mock_stdin = MagicMock()
        mock_proc = MagicMock()
        mock_proc.stdin = mock_stdin
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        cfg = PipelineConfig(input_path="dummy.mp4", output_path="out.mp4", encoder_codec="h264_nvenc")
        meta = VideoMetadata(width=8, height=8, fps=30.0, total_frames=2, has_audio=False)

        writer = NVENCWriter(cfg, meta)
        test_payload = b"processed_rgb24_bytes"

        writer.write_bytes(test_payload)
        writer.write_bytes(None)  # Encerramento
        writer._worker()

        mock_stdin.write.assert_called_once_with(test_payload)
        mock_stdin.close.assert_called_once()


# =====================================================================
# 5. Teste de Integração Ponta a Ponta do Pipeline
# =====================================================================

class TestCartoonizerPipelineIntegration(unittest.TestCase):
    """Testa a orquestração ponta a ponta com subsistemas mockados."""

    @patch("apexmusic.processing.cartoonizer.SystemValidator.validate")
    @patch("apexmusic.processing.cartoonizer.MediaProbe.extract_metadata")
    @patch("apexmusic.processing.cartoonizer.NVDECReader")
    @patch("apexmusic.processing.cartoonizer.AnimeGANEngine")
    @patch("apexmusic.processing.cartoonizer.NVENCWriter")
    def test_pipeline_execution_flow(
        self, mock_writer_cls, mock_engine_cls, mock_reader_cls, mock_meta_extract, mock_validate
    ):
        mock_meta_extract.return_value = VideoMetadata(
            width=64, height=64, fps=30.0, total_frames=2, has_audio=True
        )

        cfg = PipelineConfig(
            input_path="input.mp4", output_path="output.mp4", use_temporal_stabilization=False
        )
        pipeline = CartoonizerPipeline(cfg)

        # Simula a chegada de um lote contendo 2 frames fictícios e término
        dummy_batch = [np.zeros((64, 64, 3), dtype=np.uint8)] * 2
        pipeline.frame_queue.put(dummy_batch)
        pipeline.frame_queue.put(None)

        pipeline.engine.process_batch.return_value = b"encoded_bytes"

        # Executa o orquestrador
        pipeline.execute()

        # Verifica chamadas essenciais
        mock_validate.assert_called_once()
        pipeline.reader.start.assert_called_once()
        pipeline.writer.start.assert_called_once()
        pipeline.engine.process_batch.assert_called_once_with(dummy_batch)
        pipeline.writer.write_bytes.assert_called_once_with(b"encoded_bytes")
        pipeline.reader.close.assert_called_once()
        pipeline.writer.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

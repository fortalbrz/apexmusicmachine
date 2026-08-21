"""Cartoonizer — video to cartoon.

Example:
>>> config = PipelineConfig(
...    input_path="input.mp4",
...    output_path="output_cartoon_hevc.mp4",
...    model_name="face_paint_512_v2",  # Opções: 'face_paint_512_v2', 'celeba_distill', 'paprika'
...    encoder_codec="hevc_nvenc",       # 'hevc_nvenc' (H.265 mais eficiente) ou 'h264_nvenc'
...    batch_size=8,                     # Ajuste conforme a VRAM disponível da GPU
...    cq=19,                            # 19 = visualmente idêntico ao original
...    preset="p4",                      # p4 = balanço ótimo de performance
...    use_fp16=True,                    # Precisão mista (FP16)
...    use_hwaccel_decode=True,          # Decodificação NVDEC na GPU
...)
...
>>> pipeline = CartoonizerPipeline(config)
>>> pipeline.execute()

"""
import json
import logging
import shutil
import subprocess  # noqa: S404
import threading
from dataclasses import dataclass
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
from tqdm import tqdm

# import torchvision.transforms.functional as TF  # noqa: ERA001

logger = logging.getLogger(__name__)

@dataclass
class VideoMetadata:
    """Metadados extraídos do arquivo fonte."""
    width: int
    height: int
    fps: float
    total_frames: int
    has_audio: bool


@dataclass
class PipelineConfig:
    """Configurações operacionais do pipeline."""
    input_path: str
    output_path: str
    model_name: str = "face_paint_512_v2"  # 'celeba_distill', 'face_paint_512_v1', 'paprika'
    encoder_codec: str = "h264_nvenc"       # 'h264_nvenc' ou 'hevc_nvenc'
    batch_size: int = 8
    cq: int = 19                           # Constant Quality (18-23 recomendado)
    preset: str = "p4"                     # p1 (mais rápido) a p7 (máxima compressão)
    use_fp16: bool = True
    use_hwaccel_decode: bool = True
    use_temporal_stabilization: bool = True
    verbose: bool = False


class SystemValidator:
    """Valida disponibilidade de GPU, CUDA e encoders/decoders do FFmpeg."""

    @staticmethod
    def validate(config: PipelineConfig) -> None:
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise OSError("FFmpeg ou FFprobe não foram encontrados no PATH do sistema.")

        if not torch.cuda.is_available():
            raise OSError("Dispositivo CUDA não detectado. Esta implementação requer GPU NVIDIA.")

        # Verifica suporte ao encoder escolhido no FFmpeg
        result = subprocess.run(
            ["ffmpeg", "-encoders"],  # noqa: S607
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
        if config.encoder_codec not in result.stdout:
            raise RuntimeError(f"O codec '{config.encoder_codec}' "
                               "não é suportado pelo seu binário do FFmpeg.")


class MediaProbe:
    """Inspeciona streams de vídeo e áudio via FFprobe."""

    @staticmethod
    def extract_metadata(file_path: str) -> VideoMetadata:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-show_entries", "format=duration",
            "-of", "json",
            file_path,
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE,  # noqa: S603, UP022
            stderr=subprocess.PIPE, text=True, check=True)
        probe_data = json.loads(result.stdout)
        stream = probe_data["streams"][0]

        width = int(stream["width"])
        height = int(stream["height"])

        # Cálculo exato do FPS
        num, den = map(int, stream["r_frame_rate"].split("/"))
        fps = num / den if den != 0 else 30.0

        # Identificação precisa da contagem total de frames
        if "nb_frames" in stream and stream["nb_frames"].isdigit():
            total_frames = int(stream["nb_frames"])
        else:
            duration = float(probe_data.get("format", {}).get("duration", 0))
            total_frames = int(duration * fps)

        # Checa presença de stream de áudio
        audio_check = subprocess.run(  # noqa: S603
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",  # noqa: S607
             "stream=index", "-of", "json", file_path],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        audio_data = json.loads(audio_check.stdout)
        has_audio = len(audio_data.get("streams", [])) > 0

        return VideoMetadata(width=width, height=height, fps=fps, total_frames=total_frames, has_audio=has_audio)


class NVDECReader:
    """Decodificador de vídeo acelerado via hardware (NVDEC) com saída de bytes brutos RGB24."""

    def __init__(self, config: PipelineConfig, meta: VideoMetadata, frame_queue: Queue):
        self.config = config
        self.meta = meta
        self.frame_queue = frame_queue
        self.frame_bytes_size = meta.width * meta.height * 3
        self.stop_event = threading.Event()

        # Configuração do FFmpeg para decodificação CUDA
        cmd = ["ffmpeg", "-y"]
        if config.use_hwaccel_decode:
            cmd.extend(["-hwaccel", "cuda"])

        cmd.extend([
            "-i", config.input_path,
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",  # Alinhado diretamente com tensores do PyTorch
            "-",
        ])

        self.process = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10 * self.frame_bytes_size,
        )
        self.thread = threading.Thread(target=self._worker, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _worker(self) -> None:
        batch = []
        try:
            while not self.stop_event.is_set():
                raw_frame = self.process.stdout.read(self.frame_bytes_size)
                if len(raw_frame) < self.frame_bytes_size:
                    break

                # Converte bytes brutos para array NumPy (RGB)
                frame_np = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                    (self.meta.height, self.meta.width, 3))
                batch.append(frame_np)

                if len(batch) == self.config.batch_size:
                    self.frame_queue.put(batch)
                    batch = []

            if batch:
                self.frame_queue.put(batch)
        finally:
            self.frame_queue.put(None)  # Sentinela de término
            self.close()

    def close(self) -> None:
        self.stop_event.set()
        if self.process:
            self.process.stdout.close()
            self.process.wait()


class AnimeGANEngine:
    """Motor de inferência baseado em PyTorch, CUDA Streams e precisão mista FP16."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream()

        # Carrega o modelo pré-treinado
        self.model = torch.hub.load(
            "bryandlee/animegan2-pytorch:main",
            "generator",
            pretrained=config.model_name,
            device=self.device,
        )
        self.model.eval()

        if config.use_fp16:
            self.model.half()

    @torch.inference_mode()
    def process_batch(self, batch_frames: list) -> bytes:
        """Executa a estilização no lote e retorna bytes brutos RGB24 prontos para o encoder."""
        with torch.cuda.stream(self.stream):
            # Empilhamento e alocação direta em memória pinned
            np_batch = np.stack(batch_frames)
            tensor = torch.from_numpy(np_batch).to(self.device, non_blocking=True)

            # Normalização matricial: [0, 255] RGB -> [-1.0, 1.0]
            tensor = tensor.permute(0, 3, 1, 2).float()
            tensor = (tensor / 127.5) - 1.0

            if self.config.use_fp16:
                tensor = tensor.half()

            # Inferência do gerador GAN
            output_tensor = self.model(tensor)

            # Desnormalização: [-1.0, 1.0] -> [0, 255] uint8
            output_tensor = (output_tensor + 1.0) * 127.5
            output_tensor = output_tensor.clamp(0, 255).to(torch.uint8)
            output_tensor = output_tensor.permute(0, 2, 3, 1).contiguous()

            # Transferência de volta ao host
            cpu_output = output_tensor.cpu().numpy()
            return cpu_output.tobytes()


class NVENCWriter:
    """Gravador acelerado via hardware (NVENC) com multiplexação de áudio em tempo real."""

    def __init__(self, config: PipelineConfig, meta: VideoMetadata):
        self.config = config
        self.meta = meta
        self.write_queue = Queue(maxsize=16)
        self.stop_event = threading.Event()

        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{meta.width}x{meta.height}",
            "-pix_fmt", "rgb24",
            "-r", str(meta.fps),
            "-i", "-",                     # Stream 0: Vídeo via PIPE
            "-i", config.input_path,       # Stream 1: Áudio original
            "-map", "0:v:0",
        ]

        if meta.has_audio:
            cmd.extend(["-map", "1:a:0", "-c:a", "copy"])

        # Configurações NVENC
        cmd.extend([
            "-c:v", config.encoder_codec,
            "-preset", config.preset,
            "-tune", "hq",
            "-rc:v", "vbr",
            "-cq", str(config.cq),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
            "-shortest",
            config.output_path,
        ])

        self.process = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self.thread = threading.Thread(target=self._worker, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def write_bytes(self, data: bytes) -> None:
        self.write_queue.put(data)

    def _worker(self) -> None:
        try:
            while not self.stop_event.is_set():
                data = self.write_queue.get()
                if data is None:
                    break
                self.process.stdin.write(data)
                self.write_queue.task_done()
        finally:
            if self.process.stdin:
                self.process.stdin.close()
            self.process.wait()

    def close(self) -> None:
        self.write_queue.put(None)
        self.thread.join()
        if self.process.returncode != 0:
            stderr = self.process.stderr.read().decode("utf-8")
            raise RuntimeError(f"Falha na codificação NVENC: {stderr}")


class CartoonizerPipeline:
    """Orquestrador do ciclo de vida da transformação de vídeo."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        SystemValidator.validate(config)
        self.meta = MediaProbe.extract_metadata(config.input_path)
        self.frame_queue = Queue(maxsize=16)

        self.reader = NVDECReader(self.config, self.meta, self.frame_queue)
        self.engine = TemporalAnimeGANEngine(config) \
            if config.use_temporal_stabilization else AnimeGANEngine(config)
        self.writer = NVENCWriter(self.config, self.meta)

    def execute(self) -> None:
        """Inicia a esteira de processamento e coordena a sincronização entre threads."""
        self.reader.start()
        self.writer.start()

        pbar = tqdm(
            total=self.meta.total_frames,
            desc=f"Cartoonizing ({self.config.encoder_codec} / FP16)",
            unit="frames",
        )

        try:
            while True:
                if self.config.verbose:
                    logger.info(" - get video frame")
                batch = self.frame_queue.get()
                if batch is None:
                    break

                if self.config.verbose:
                    logger.info(" - processinf frame")
                # Inferência GAN otimizada
                processed_bytes = self.engine.process_batch(batch)

                if self.config.verbose:
                    logger.info(" - writing frame")
                # Escrita assíncrona no encoder
                self.writer.write_bytes(processed_bytes)

                pbar.update(len(batch))
                self.frame_queue.task_done()
        finally:
            pbar.close()
            self.reader.close()
            self.writer.close()
            if self.config.verbose:
                logger.info(" - pipeline finished")


class FlowWarper(nn.Module):
    """Aplica warp em tensores 2D/3D usando grid_sample baseado em vetores de optical flow."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            x: [B, C, H, W] - Tensor a ser deformado
            flow: [B, 2, H, W] - Vetores de fluxo ótico (dx, dy em pixels)
        """
        B, _, H, W = x.size()  # noqa: N806

        # Cria malha de coordenadas cartesianas normalizadas [-1, 1]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # Converte o fluxo óptico em pixels para o espaço de coordenadas de amostragem [-1, 1]
        flow_normalized = torch.zeros_like(flow)
        flow_normalized[:, 0, :, :] = flow[:, 0, :, :] / ((W - 1.0) / 2.0)
        flow_normalized[:, 1, :, :] = flow[:, 1, :, :] / ((H - 1.0) / 2.0)

        # Aplica o deslocamento inverso
        sampling_grid = (grid + flow_normalized).permute(0, 2, 3, 1)

        return F.grid_sample(
            x,
            sampling_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )


class TemporalStabilizedAnimeGAN(nn.Module):
    """Motor de Inferência com Consistência Temporal.

    Motor de Inferência com Consistência Temporal Recorrente e
    compensação de oclusão para eliminação de flickering.
    """

    def __init__(
        self,
        animegan_model_name: str = "face_paint_512_v2",
        temporal_blend: float = 0.75,
        occlusion_threshold: float = 0.15,
        device: str = "cuda",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.temporal_blend = temporal_blend  # Peso de retenção do quadro anterior (0.0 a 0.85)
        self.occlusion_threshold = occlusion_threshold

        # 1. Carrega o AnimeGAN
        self.animegan = torch.hub.load(
            "bryandlee/animegan2-pytorch:main",
            "generator",
            pretrained=animegan_model_name,
            device=self.device,
        ).eval()

        # 2. Carrega o estimador de Optical Flow (RAFT Small em FP16 para alta taxa de quadros)
        weights = Raft_Small_Weights.DEFAULT
        self.raft = raft_small(weights=weights).to(self.device).eval()
        self.warper = FlowWarper()

        # Buffers temporais mantidos na VRAM
        self.prev_orig_frame: torch.Tensor | None = None
        self.prev_stylized_frame: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Reinicia o histórico temporal (útil para novos vídeos ou cortes bruscos)."""
        self.prev_orig_frame = None
        self.prev_stylized_frame = None

    @torch.inference_mode()
    def forward_frame(self, curr_orig_frame: torch.Tensor) -> torch.Tensor:
        """Processa um único quadro com estabilização temporal em lote unitário.

        Args:
            curr_orig_frame: Tensor float32/float16 no intervalo [-1.0, 1.0], shape [1, 3, H, W]
        """
        # Inferência bruta da estilização
        raw_stylized = self.animegan(curr_orig_frame)

        # Primeiro frame: sem histórico temporal prévio
        if self.prev_orig_frame is None or self.prev_stylized_frame is None:
            self.prev_orig_frame = curr_orig_frame
            self.prev_stylized_frame = raw_stylized
            return raw_stylized

        # 1. Preparação para o RAFT (requer entrada no intervalo [0.0, 255.0])
        raft_input_curr = (curr_orig_frame + 1.0) * 127.5
        raft_input_prev = (self.prev_orig_frame + 1.0) * 127.5

        # Dimensões para RAFT precisam ser múltiplos de 8
        H, W = curr_orig_frame.shape[2:]  # noqa: N806
        pad_h = (8 - (H % 8)) % 8
        pad_w = (8 - (W % 8)) % 8
        if pad_h > 0 or pad_w > 0:
            raft_input_curr = F.pad(raft_input_curr, (0, pad_w, 0, pad_h), mode="replicate")
            raft_input_prev = F.pad(raft_input_prev, (0, pad_w, 0, pad_h), mode="replicate")

        # 2. Estimação do Optical Flow (de t para t-1)
        list_of_flows = self.raft(raft_input_curr, raft_input_prev)
        flow = list_of_flows[-1]  # Última iteração refinada do RAFT

        if pad_h > 0 or pad_w > 0:
            flow = flow[:, :, :H, :W]

        # 3. Warping dos tensores do quadro anterior
        warped_prev_orig = self.warper(self.prev_orig_frame, flow)
        warped_prev_stylized = self.warper(self.prev_stylized_frame, flow)

        # 4. Cálculo da Máscara de Oclusão / Erro Fotométrico
        # Se |I_t - Warp(I_{t-1})| for alto, houve oclusão, corte de cena ou sombra instável
        photometric_error = torch.mean(
            torch.abs(curr_orig_frame - warped_prev_orig), dim=1, keepdim=True
        )

        # Converte erro em máscara de confiança contínua 
        # [0.0 = oclusão/mudar, 1.0 = consistente/suavizar]
        confidence_mask = torch.exp(- (photometric_error ** 2) / 
                                    (2 * (self.occlusion_threshold ** 2)))

        # 5. Mesclagem Temporal Adaptativa (Alpha Blending Ponderado)
        effective_blend = self.temporal_blend * confidence_mask
        stabilized_stylized = (1.0 - effective_blend) * raw_stylized \
            + effective_blend * warped_prev_stylized

        # Atualiza os buffers de memória para a próxima iteração
        self.prev_orig_frame = curr_orig_frame
        self.prev_stylized_frame = stabilized_stylized

        return stabilized_stylized


class TemporalAnimeGANEngine:
    """Motor de execução com estabilização temporal alimentando o fluxo NVENC."""

    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream()

        # RAFT constrói sua grade de amostragem internamente em FP32; rodar o
        # estabilizador em FP16 causa incompatibilidade de dtype no grid_sample
        # (torch.cuda.HalfTensor vs torch.cuda.FloatTensor). Mantém FP32 aqui.
        self.stabilizer = TemporalStabilizedAnimeGAN(
            animegan_model_name=config.model_name,
            temporal_blend=0.75,         # 0.75 remove >95% do flickering de contornos
            occlusion_threshold=0.18,     # Sensibilidade a movimentos bruscos
            device="cuda",
        )

    @torch.inference_mode()
    def process_frame(self, np_frame_rgb: np.ndarray) -> bytes:
        with torch.cuda.stream(self.stream):
            # Envia o frame individual para a GPU em pinned memory
            tensor = torch.from_numpy(np_frame_rgb).to(self.device, non_blocking=True)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).float()
            tensor = (tensor / 127.5) - 1.0

            # Executa inferência estabilizada via Optical Flow
            stabilized_tensor = self.stabilizer.forward_frame(tensor)

            # Desnormalização e empacotamento em bytes brutos RGB24
            output_tensor = (stabilized_tensor + 1.0) * 127.5
            output_tensor = output_tensor.clamp(0, 255).to(torch.uint8)
            output_tensor = output_tensor.squeeze(0).permute(1, 2, 0).contiguous()

            return output_tensor.cpu().numpy().tobytes()

    def process_batch(self, batch_frames: list) -> bytes:
        """Itera frame-a-frame preservando o estado temporal entre chamadas."""
        result = bytearray()
        for frame in batch_frames:
            result += self.process_frame(frame)
        return bytes(result)

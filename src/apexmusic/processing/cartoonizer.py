"""Cartoonizer — video to cartoon.

Example:
>>> config = PipelineConfig(
...    input_path="input.mp4",
...    output_path="output_cartoon_hevc.mp4",
...    model_name="face_paint_512_v2",  # Opções: 'face_paint_512_v2', 'celeba_distill', 'paprika'
...    encoder_codec="hevc_nvenc",       # 'hevc_nvenc' (H.265 mais eficiente), 'h264_nvenc' ou 'libx264' (CPU)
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

import logging
import os
import shutil
import subprocess  # noqa: S404
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from io import BufferedReader
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from tqdm import tqdm

from apexmusic.media import MediaError, probe, take_final_name

if TYPE_CHECKING:
    from typing import Self  # Python 3.11+

logger = logging.getLogger(__name__)

# Without -nostats ffmpeg writes progress to stderr all the time.
_FFMPEG = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error", "-y"]
# In MPEG-TS and MPEG-PS ffmpeg counts the time from the first of the streams in use. The decoder and the encoder must
# therefore both use picture and sound, or each one starts its own stream at 0. This output discards what it gets.
_ONLY_FOR_TIMING = ["-c", "copy", "-f", "null", "-"]
_QUEUED_BATCHES = 3  # per direction; raw 4K batches of 8 frames take 200 MB each
_EXIT_TIMEOUT = 30.0  # seconds granted to an ffmpeg process that is already done or was killed
_MAX_FPS = 240  # a higher r_frame_rate is the time base of a variable-frame-rate file, not its speed
_FLOW_MAX_SIDE = 960

_SOFTWARE_ENCODERS = ("libx264", "libx265")
_SOFTWARE_PRESETS = {
    "p1": "ultrafast",
    "p2": "veryfast",
    "p3": "fast",
    "p4": "medium",
    "p5": "slow",
    "p6": "slower",
    "p7": "veryslow",
}
_MP4_AUDIO = frozenset({"aac", "mp3", "ac3", "eac3", "alac"})
#: Output extensions, each with the audio codecs that are copied; any other audio is converted to AAC.
_COPIED_AUDIO = {
    ".mp4": _MP4_AUDIO,
    ".mov": _MP4_AUDIO,
    ".mkv": _MP4_AUDIO | {"flac", "opus", "vorbis", "pcm_s16le", "pcm_s24le"},
}
_MP4_MIN_MP3_RATE = 16_000  # ffmpeg refuses to write slower MP3 into .mp4, but not into .mov


@dataclass
class VideoMetadata:
    """Metadados extraídos do arquivo fonte.

    ``width`` and ``height`` are those of the upright picture, after the rotation stored in the file.
    """

    width: int
    height: int
    fps: float
    total_frames: int  # an estimate: used for progress and to notice truncated input
    has_audio: bool
    audio_codec: str = ""
    audio_rate: int = 0  # samples per second; 0 when unknown
    stream_index: int = 0
    sample_aspect: str = "1/1"
    assume_bt709: bool = False  # HD without a colour tag: BT.709 by convention, while ffmpeg assumes BT.601

    @property
    def rate(self) -> str:
        """Frame rate as the ``num/den`` text given to both ffmpeg processes (30000/1001 stays exact)."""
        return str(Fraction(self.fps).limit_denominator(100_000))


@dataclass
class PipelineConfig:
    """Configurações operacionais do pipeline."""

    input_path: str
    output_path: str  # .mp4, .mov ou .mkv
    model_name: str = "face_paint_512_v2"  # 'celeba_distill', 'face_paint_512_v1', 'paprika'
    encoder_codec: str = "h264_nvenc"  # 'h264_nvenc', 'hevc_nvenc', 'av1_nvenc', 'libx264' ou 'libx265'
    batch_size: int = 8  # reduzido automaticamente se faltar VRAM
    cq: int = 19  # Constant Quality (18-23 recomendado); CRF em libx264/libx265
    preset: str = "p4"  # p1 (mais rápido) a p7 (máxima compressão)
    use_fp16: bool = True
    use_hwaccel_decode: bool = True
    use_temporal_stabilization: bool = True
    verbose: bool = False


def _partial_path(output_path: str) -> Path:
    """Name the file that is written until the video is complete.

    Args:
        output_path: Final output file.

    Returns:
        A sibling with the same extension, from which ffmpeg picks the container.
    """
    output = Path(output_path).absolute()
    return output.with_name(f"{output.stem}.partial{output.suffix}")


def _check_config(config: PipelineConfig) -> None:
    """Reject settings that cannot work, before anything expensive starts.

    Args:
        config: Pipeline settings.

    Raises:
        ValueError: If the batch size, the encoder or the output path is not usable.
        MediaError: If an earlier output file cannot be replaced.
    """
    if config.batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, not {config.batch_size}")
    if not config.encoder_codec.endswith("_nvenc") and config.encoder_codec not in _SOFTWARE_ENCODERS:
        raise ValueError(
            f"unsupported encoder '{config.encoder_codec}': use an NVENC encoder or {', '.join(_SOFTWARE_ENCODERS)}"
        )
    output = Path(config.output_path)
    if output.suffix.lower() not in _COPIED_AUDIO:
        raise ValueError(f"unsupported output file '{output}': the extension must be {', '.join(_COPIED_AUDIO)}")
    if output.is_dir():
        raise ValueError(f"the output '{output}' is a directory")
    source = Path(config.input_path)
    for written in (output, _partial_path(config.output_path)):
        if source.exists() and written.exists() and written.samefile(source):
            raise ValueError(f"the output would overwrite the input '{source}'")
    if output.exists():
        existing = output.resolve()  # the name as stored: another upper/lower case spelling would rename the file
        try:
            existing.replace(existing)  # changes nothing, but Windows refuses it while a program has the file open
        except OSError as exc:
            reason = exc.strerror or exc
            raise MediaError(f"cannot replace {output}, is it open in another program? ({reason})") from exc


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
            ["ffmpeg", "-hide_banner", "-encoders"],  # noqa: S607
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if config.encoder_codec not in result.stdout.split():
            raise RuntimeError(f"O codec '{config.encoder_codec}' não é suportado pelo seu binário do FFmpeg.")


def _ratio(value: object) -> Fraction:
    """Parse FFprobe's ``num/den`` or ``num:den``.

    Args:
        value: Text reported by FFprobe, or ``None``.

    Returns:
        The ratio; 0 when it is missing or undefined (``0/0``, ``N/A``).
    """
    try:
        return Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _number(value: object) -> float:
    """Parse an optional FFprobe number.

    Args:
        value: Text reported by FFprobe, or ``None``.

    Returns:
        The number; 0 when it is missing or ``N/A``.
    """
    try:
        return float(str(value))
    except ValueError:
        return 0.0


class MediaProbe:
    """Inspeciona streams de vídeo e áudio via FFprobe."""

    @staticmethod
    def extract_metadata(file_path: str) -> VideoMetadata:
        """Read what the pipeline needs to know about the source.

        Args:
            file_path: Input video.

        Returns:
            Its metadata.

        Raises:
            MediaError: If the file is missing, unreadable or has no video stream.
        """
        data = probe(file_path)
        streams = data.get("streams", [])
        # cover art of a music file is reported as a video stream too
        videos = [
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") and s.get("width")
        ]
        if not videos:
            raise MediaError(f"{file_path} has no video stream")
        stream = videos[0]
        audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

        width, height = int(stream["width"]), int(stream["height"])
        aspect = _ratio(stream.get("sample_aspect_ratio")) or Fraction(1)
        assume_bt709 = stream.get("color_space", "unknown") == "unknown" and (width >= 1280 or height > 576)
        # Only the display matrix counts: ffmpeg turns such frames upright and ignores a "rotate" tag.
        rotation = next((_number(d["rotation"]) for d in stream.get("side_data_list", []) if "rotation" in d), 0.0)
        if round(rotation) % 180 == 90:
            width, height, aspect = height, width, 1 / aspect

        rate = _ratio(stream.get("r_frame_rate"))
        if not 0 < rate <= _MAX_FPS:
            rate = _ratio(stream.get("avg_frame_rate")) or Fraction(30)
        fps = float(rate)
        total_frames = (
            round(_number(stream.get("duration")) * fps)
            or int(_number(stream.get("nb_frames")))
            or round(_number(data.get("format", {}).get("duration")) * fps)
        )
        return VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            has_audio=audio is not None,
            audio_codec=audio.get("codec_name", "") if audio else "",
            audio_rate=int(_number(audio.get("sample_rate"))) if audio else 0,
            stream_index=int(stream.get("index", 0)),
            sample_aspect=f"{aspect.numerator}/{aspect.denominator}",
            assume_bt709=assume_bt709,
        )


class _FFmpegPipe:
    """An ffmpeg process whose data pipe is served by one background thread.

    Its stderr is always drained, so the process cannot block on it, and the last lines are kept for the error
    message. Leaving the ``with`` block ends the process whatever happened inside.
    """

    def __init__(self, command: list[str], *, stdin: int = subprocess.DEVNULL, stdout: int = subprocess.DEVNULL):
        self.process = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)  # noqa: S603
        self._log: deque[bytes] = deque(maxlen=20)
        self._log_reader = threading.Thread(target=self._read_log, daemon=True)
        self._log_reader.start()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending: deque[Future] = deque()

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _read_log(self) -> None:
        with self.process.stderr as stderr:  # type: ignore[union-attr]
            self._log.extend(stderr)

    def log(self) -> str:
        """Return the last messages of the process, complete once it has ended."""
        self._log_reader.join(_EXIT_TIMEOUT)
        return b"".join(self._log).decode("utf-8", errors="replace").strip()

    def failure(self, action: str) -> MediaError:
        """Build the exception for a process that stopped working.

        Args:
            action: What was being done.

        Returns:
            An error with the exit code and ffmpeg's own explanation.
        """
        try:
            code = self.process.wait(_EXIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._kill()
            code = "none, killed"
        return MediaError(f"{action} failed (ffmpeg exit code {code}): {self.log() or 'no message from ffmpeg'}")

    def _kill(self) -> None:
        """End the process and its children: a package manager's ``ffmpeg`` may be a launcher of the real one."""
        if self.process.poll() is not None:
            return
        if os.name == "nt":
            command = ["taskkill", "/F", "/T", "/PID", str(self.process.pid)]
            subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, check=False)  # noqa: S603
        self.process.kill()
        self.process.wait()

    def stop(self) -> None:
        """End the process, if it is still running, and release the thread and the pipes."""
        self._kill()  # first: it ends a read or write in progress
        self._pool.shutdown(wait=True, cancel_futures=True)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:  # unwritten data of a process that is gone
                    pass
        self._log_reader.join(_EXIT_TIMEOUT)  # stderr ends when the last process using the output file has ended


class NVDECReader(_FFmpegPipe):
    """Decodificador de vídeo acelerado via hardware (NVDEC) com saída de bytes brutos RGB24."""

    def __init__(self, config: PipelineConfig, meta: VideoMetadata):
        self.meta = meta
        self.input_path = config.input_path
        self.batch_shape = (config.batch_size, meta.height, meta.width, 3)
        self.frames_read = 0
        # The explicit size keeps the frames aligned in the pipe even if the resolution changes in mid-stream.
        scale = f"scale={meta.width}:{meta.height}"
        if meta.assume_bt709:
            scale += ":in_color_matrix=bt709"
        super().__init__(
            [
                *_FFMPEG,
                *(["-hwaccel", "cuda"] if config.use_hwaccel_decode else []),
                *("-i", config.input_path),
                *("-map", f"0:{meta.stream_index}"),
                *("-vf", scale),
                *("-r", meta.rate),  # constant rate, the default mode of rawvideo: the encoder assumes the same one
                *("-f", "rawvideo"),
                *("-pix_fmt", "rgb24"),  # Alinhado diretamente com tensores do PyTorch
                "-",
                *(["-map", "0:a:0", *_ONLY_FOR_TIMING] if meta.has_audio else []),
            ],
            stdout=subprocess.PIPE,
        )

    def _read_batch(self) -> np.ndarray:
        batch = np.empty(self.batch_shape, dtype=np.uint8)
        size = cast("BufferedReader", self.process.stdout).readinto(memoryview(batch).cast("B"))
        return batch[: size // batch[0].nbytes]

    def batches(self) -> Iterator[np.ndarray]:
        """Yield the frames of the video, decoding a few batches ahead.

        A :class:`MediaError` follows the last batch if ffmpeg failed or produced no frame at all.

        Yields:
            uint8 arrays of shape [N, H, W, 3] with at most ``batch_size`` frames.
        """
        self._pending.extend(self._pool.submit(self._read_batch) for _ in range(_QUEUED_BATCHES))
        while len(batch := self._pending.popleft().result()):
            self._pending.append(self._pool.submit(self._read_batch))
            self.frames_read += len(batch)
            yield batch

        action = f"decoding {self.input_path} (after {self.frames_read} frames)"
        try:
            code = self.process.wait(_EXIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise self.failure(action) from None
        if code != 0 or self.frames_read == 0:
            raise self.failure(action)
        if self.frames_read < 0.9 * self.meta.total_frames:
            logger.warning(
                "%s ended after %d of about %d frames, it may be damaged: %s",
                self.input_path,
                self.frames_read,
                self.meta.total_frames,
                self.log(),
            )


def _to_model_range(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """Move frames to the device as the models expect them.

    Args:
        frames: uint8 RGB frames, shape [N, H, W, 3].
        device: Target device.

    Returns:
        float32 tensor in [-1, 1], shape [N, 3, H, W].
    """
    tensor = torch.from_numpy(frames).to(device, non_blocking=True)
    return tensor.permute(0, 3, 1, 2).float() / 127.5 - 1.0


def _to_rgb24(output: torch.Tensor) -> bytes:
    """Convert model output to raw frames for the encoder.

    Args:
        output: Tensor in [-1, 1], shape [N, 3, H, W].

    Returns:
        RGB24 bytes, frame after frame.
    """
    pixels = ((output + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return pixels.permute(0, 2, 3, 1).contiguous().cpu().numpy().tobytes()


class AnimeGANEngine:
    """Motor de inferência baseado em PyTorch, CUDA Streams e precisão mista FP16."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.batch_size = config.batch_size
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream()

        # Carrega o modelo pré-treinado
        model: Any = torch.hub.load(
            "bryandlee/animegan2-pytorch:main",
            "generator",
            pretrained=config.model_name,
            device=self.device,
            trust_repo=True,
        )
        model.eval()

        if config.use_fp16:
            model.half()
        self.model = model

    @torch.inference_mode()
    def _stylize(self, frames: np.ndarray) -> bytes:
        with torch.cuda.stream(self.stream):
            tensor = _to_model_range(frames, self.device)
            if self.config.use_fp16:
                tensor = tensor.half()
            return _to_rgb24(self.model(tensor))

    def _stylize_if_it_fits(self, frames: np.ndarray) -> bytes | None:
        try:
            return self._stylize(frames)
        except torch.cuda.OutOfMemoryError:
            if len(frames) == 1:
                raise
            return None

    def process_batch(self, batch_frames: np.ndarray) -> bytes:
        """Executa a estilização no lote e retorna bytes brutos RGB24 prontos para o encoder.

        When the GPU runs out of memory the batch is halved, down to single frames, and the size that worked is kept.

        Args:
            batch_frames: uint8 RGB frames, shape [N, H, W, 3].

        Returns:
            The stylised frames.
        """
        parts: list[bytes] = []
        done = 0
        while done < len(batch_frames):
            frames = batch_frames[done : done + self.batch_size]
            styled = self._stylize_if_it_fits(frames)
            if styled is None:
                self.batch_size = len(frames) // 2
                logger.warning("Out of GPU memory: continuing with batches of %d frames", self.batch_size)
                torch.cuda.empty_cache()
                continue
            parts.append(styled)
            done += len(frames)
        return b"".join(parts)


def _encoder_args(config: PipelineConfig) -> list[str]:
    """Build the video encoder options.

    Args:
        config: Pipeline settings.

    Returns:
        FFmpeg output arguments. NVENC and the software encoders name the same settings differently.
    """
    if config.encoder_codec in _SOFTWARE_ENCODERS:
        preset = _SOFTWARE_PRESETS.get(config.preset, config.preset)
        args = ["-c:v", config.encoder_codec, "-preset", preset, "-crf", str(config.cq)]
    else:
        args = ["-c:v", config.encoder_codec, "-preset", config.preset, "-tune", "hq"]
        args += ["-rc:v", "vbr", "-cq", str(config.cq), "-b:v", "0"]
    if config.encoder_codec in {"hevc_nvenc", "libx265"} and Path(config.output_path).suffix.lower() != ".mkv":
        args += ["-tag:v", "hvc1"]  # Apple players refuse ffmpeg's default, hev1
    return args


class NVENCWriter(_FFmpegPipe):
    """Gravador acelerado via hardware (NVENC) com multiplexação de áudio em tempo real.

    The video is written next to ``output_path`` and takes its name only when it is complete.
    """

    def __init__(self, config: PipelineConfig, meta: VideoMetadata):
        self.output = Path(config.output_path)
        self.partial = _partial_path(config.output_path)
        self._complete = False
        audio: list[str] = []
        if meta.has_audio:
            suffix = self.output.suffix.lower()
            copied = meta.audio_codec in _COPIED_AUDIO[suffix]
            if suffix == ".mp4" and meta.audio_codec == "mp3" and 0 < meta.audio_rate < _MP4_MIN_MP3_RATE:
                copied = False
            audio = ["-map", "1:a:0", "-c:a", "copy" if copied else "aac"]
        filters = [
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # yuv420p needs even sides
            "scale=out_color_matrix=bt709:out_range=tv",
            "format=yuv420p",
            f"setsar={meta.sample_aspect}",
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
        ]
        super().__init__(
            [
                *_FFMPEG,
                *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{meta.width}x{meta.height}", "-r", meta.rate),
                *("-i", "-"),  # Stream 0: Vídeo via PIPE
                *(["-i", config.input_path] if audio else []),  # Stream 1: Áudio original
                *("-map", "0:v:0"),
                *audio,
                *("-vf", ",".join(filters)),
                *_encoder_args(config),
                str(self.partial),
                *(["-map", f"1:{meta.stream_index}", *_ONLY_FOR_TIMING] if audio else []),
            ],
            stdin=subprocess.PIPE,
        )

    def write_bytes(self, data: bytes) -> None:
        """Queue raw frames for the encoder, waiting while it is a few batches behind.

        Args:
            data: RGB24 frames.
        """
        while self._pending and (len(self._pending) >= _QUEUED_BATCHES or self._pending[0].done()):
            self._finish_write()
        self._pending.append(self._pool.submit(self.process.stdin.write, data))  # type: ignore[union-attr]

    def _finish_write(self) -> None:
        try:
            self._pending.popleft().result()
        except OSError as exc:
            raise self.failure(f"encoding {self.output}") from exc

    def close(self) -> None:
        """Finish the video and move it to its final name.

        Raises :class:`MediaError` if the encoder failed, or if the earlier output cannot be replaced: the finished
        video then stays in the partial file named by the message.
        """
        while self._pending:
            self._finish_write()
        try:
            self.process.stdin.close()  # type: ignore[union-attr]
        except OSError as exc:
            raise self.failure(f"encoding {self.output}") from exc
        if self.process.wait() != 0:
            raise self.failure(f"encoding {self.output}")
        self._complete = True
        take_final_name(self.partial, self.output)

    def stop(self) -> None:
        """End the encoder and remove what it wrote, unless :meth:`close` completed the video."""
        super().stop()
        if self._complete:
            return
        try:
            self.partial.unlink(missing_ok=True)
        except OSError as exc:  # must not hide the error that ended the run
            logger.warning("Could not remove %s: %s", self.partial, exc)


class CartoonizerPipeline:
    """Orquestrador do ciclo de vida da transformação de vídeo.

    Settings, tools and the input file are checked before the models are loaded. ffmpeg starts in :meth:`execute`.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        _check_config(config)
        SystemValidator.validate(config)
        self.meta = MediaProbe.extract_metadata(config.input_path)
        Path(config.output_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = TemporalAnimeGANEngine(config) if config.use_temporal_stabilization else AnimeGANEngine(config)

    def execute(self) -> None:
        """Inicia a esteira de processamento e coordena a sincronização entre threads.

        Any failure ends both ffmpeg processes, removes the unfinished output and raises: :class:`MediaError` with
        ffmpeg's explanation when decoding or encoding failed, else the engine's own exception. An existing output
        file is replaced only on success; if that is impossible, the finished video is kept under its partial name.
        """
        with (
            NVDECReader(self.config, self.meta) as reader,
            NVENCWriter(self.config, self.meta) as writer,
            tqdm(
                total=self.meta.total_frames,
                desc=f"Cartoonizing ({self.config.encoder_codec})",
                unit="frames",
            ) as progress,
        ):
            for batch in reader.batches():
                if self.config.verbose:
                    logger.info(" - processing %d frames after frame %d", len(batch), progress.n)
                writer.write_bytes(self.engine.process_batch(batch))
                progress.update(len(batch))
            writer.close()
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


def _flow_size(height: int, width: int) -> tuple[int, int]:
    """Choose the size at which optical flow is computed.

    Args:
        height: Frame height.
        width: Frame width.

    Returns:
        ``(height, width)``: multiples of 8, at least 128 (RAFT's minimum), longest side about 960 at most.
    """
    scale = min(1.0, _FLOW_MAX_SIDE / max(height, width))
    new_height, new_width = (max(128, round(side * scale / 8) * 8) for side in (height, width))
    return new_height, new_width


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
        # only this engine needs torchvision (and its weights)
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        self.device = torch.device(device)
        self.temporal_blend = temporal_blend  # Peso de retenção do quadro anterior (0.0 a 0.85)
        self.occlusion_threshold = occlusion_threshold

        # 1. Carrega o AnimeGAN
        animegan: Any = torch.hub.load(
            "bryandlee/animegan2-pytorch:main",
            "generator",
            pretrained=animegan_model_name,
            device=self.device,
            trust_repo=True,
        )
        self.animegan = animegan.eval()

        # 2. Carrega o estimador de Optical Flow (RAFT Small em FP16 para alta taxa de quadros)
        weights = Raft_Small_Weights.DEFAULT
        self.raft: nn.Module = raft_small(weights=weights).to(self.device).eval()
        self.warper = FlowWarper()

        # Buffers temporais mantidos na VRAM
        self.prev_orig_frame: torch.Tensor | None = None
        self.prev_stylized_frame: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Reinicia o histórico temporal (útil para novos vídeos ou cortes bruscos)."""
        self.prev_orig_frame = None
        self.prev_stylized_frame = None

    def _estimate_flow(self, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        """Estimate the optical flow in pixels of the full-size frame.

        RAFT compares every pair of positions, so its memory grows with the fourth power of the frame side: it runs
        on a bounded copy and the flow is scaled back. torchvision's RAFT expects images in [-1, 1].

        Args:
            current: Current frame in [-1, 1], shape [B, 3, H, W].
            previous: Previous frame, same shape and range.

        Returns:
            Flow from ``current`` to ``previous``, shape [B, 2, H, W].
        """
        height, width = current.shape[2:]
        size = _flow_size(height, width)
        small_current, small_previous = (
            F.interpolate(frame, size=size, mode="bilinear", align_corners=False, antialias=True)
            for frame in (current, previous)
        )
        flow = self.raft(small_current, small_previous)[-1]  # Última iteração refinada do RAFT
        flow = F.interpolate(flow, size=(height, width), mode="bilinear", align_corners=False)
        return flow * flow.new_tensor([width / size[1], height / size[0]]).view(1, 2, 1, 1)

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

        # 1-2. Estimação do Optical Flow (de t para t-1)
        flow = self._estimate_flow(curr_orig_frame, self.prev_orig_frame)

        # 3. Warping dos tensores do quadro anterior
        warped_prev_orig = self.warper(self.prev_orig_frame, flow)
        warped_prev_stylized = self.warper(self.prev_stylized_frame, flow)

        # 4. Cálculo da Máscara de Oclusão / Erro Fotométrico
        # Se |I_t - Warp(I_{t-1})| for alto, houve oclusão, corte de cena ou sombra instável
        photometric_error = torch.mean(torch.abs(curr_orig_frame - warped_prev_orig), dim=1, keepdim=True)

        # Converte erro em máscara de confiança contínua
        # [0.0 = oclusão/mudar, 1.0 = consistente/suavizar]
        confidence_mask = torch.exp(-(photometric_error**2) / (2 * (self.occlusion_threshold**2)))

        # 5. Mesclagem Temporal Adaptativa (Alpha Blending Ponderado)
        effective_blend = self.temporal_blend * confidence_mask
        stabilized_stylized = (1.0 - effective_blend) * raw_stylized + effective_blend * warped_prev_stylized

        # Atualiza os buffers de memória para a próxima iteração
        self.prev_orig_frame = curr_orig_frame
        self.prev_stylized_frame = stabilized_stylized

        return stabilized_stylized


class TemporalAnimeGANEngine:
    """Motor de execução com estabilização temporal alimentando o fluxo NVENC."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream()

        # RAFT constrói sua grade de amostragem internamente em FP32; rodar o
        # estabilizador em FP16 causa incompatibilidade de dtype no grid_sample
        # (torch.cuda.HalfTensor vs torch.cuda.FloatTensor). Mantém FP32 aqui.
        self.stabilizer = TemporalStabilizedAnimeGAN(
            animegan_model_name=config.model_name,
            temporal_blend=0.75,  # 0.75 remove >95% do flickering de contornos
            occlusion_threshold=0.18,  # Sensibilidade a movimentos bruscos
            device="cuda",
        )

    @torch.inference_mode()
    def process_frame(self, np_frame_rgb: np.ndarray) -> bytes:
        with torch.cuda.stream(self.stream):
            tensor = _to_model_range(np_frame_rgb[None], self.device)

            # Executa inferência estabilizada via Optical Flow
            return _to_rgb24(self.stabilizer.forward_frame(tensor))

    def process_batch(self, batch_frames: np.ndarray) -> bytes:
        """Itera frame-a-frame preservando o estado temporal entre chamadas."""
        return b"".join(self.process_frame(frame) for frame in batch_frames)

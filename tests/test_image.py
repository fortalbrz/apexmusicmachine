"""Tests for image and video generation: tiny random pipelines on CPU, no download and no GPU."""

import inspect
import json
import logging
import subprocess  # noqa: S404
import sys
from types import SimpleNamespace
from typing import Any

import accelerate
import diffusers as typed_diffusers
import pyllmrouter
import pytest
import torch
from PIL import Image, ImageChops
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
    Gemma2Config,
    Gemma2Model,
    PreTrainedTokenizerFast,
)

from apexmusic.llm import image as image_module
from apexmusic.llm.image import DEFAULT_VIDEO_MODEL, ImageGenerator, VideoGenerator, generate_image
from apexmusic.media import probe, probe_duration

#: Untyped: diffusers declares every class as "the class, or a placeholder for a missing dependency".
diffusers: Any = typed_diffusers

pytestmark = pytest.mark.usefixtures("_no_gpu")


@pytest.fixture
def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the GPU: nothing in this file may touch it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


# ---------------------------------------------------------------------------
# Tiny random models, saved to disk so the real loading code runs
# ---------------------------------------------------------------------------


def _tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = Tokenizer(models.WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2, "cat": 3}, unk_token="<unk>"))
    vocabulary.pre_tokenizer = pre_tokenizers.Whitespace()  # pyrefly: ignore[bad-assignment]
    return PreTrainedTokenizerFast(
        tokenizer_object=vocabulary, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>", model_max_length=16
    )


def _clip_text() -> CLIPTextModel:
    return CLIPTextModel(
        CLIPTextConfig(
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=1,
            vocab_size=8,
            projection_dim=32,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
        )
    )


def _vae() -> Any:
    return diffusers.AutoencoderKL(
        block_out_channels=(32, 32),
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        latent_channels=4,
    )


@pytest.fixture(scope="module")
def sd_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A tiny Stable Diffusion."""
    torch.manual_seed(0)
    unet = diffusers.UNet2DConditionModel(
        block_out_channels=(32, 64),
        layers_per_block=1,
        sample_size=16,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=8,
    )
    folder = tmp_path_factory.mktemp("sd")
    diffusers.StableDiffusionPipeline(
        vae=_vae(),
        text_encoder=_clip_text(),
        tokenizer=_tokenizer(),
        unet=unet,
        scheduler=diffusers.DDIMScheduler(steps_offset=1, clip_sample=False),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).save_pretrained(folder)
    return str(folder)


@pytest.fixture(scope="module")
def ms_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A tiny text-to-video-ms: text only."""
    torch.manual_seed(0)
    unet = diffusers.UNet3DConditionModel(
        block_out_channels=(32, 64),
        layers_per_block=1,
        sample_size=16,
        down_block_types=("CrossAttnDownBlock3D", "DownBlock3D"),
        up_block_types=("UpBlock3D", "CrossAttnUpBlock3D"),
        cross_attention_dim=32,
        attention_head_dim=4,
        norm_num_groups=8,
    )
    folder = tmp_path_factory.mktemp("ms")
    diffusers.TextToVideoSDPipeline(
        vae=_vae(),
        text_encoder=_clip_text(),
        tokenizer=_tokenizer(),
        unet=unet,
        scheduler=diffusers.DDIMScheduler(),
    ).save_pretrained(folder)
    return str(folder)


@pytest.fixture(scope="module")
def svd_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A tiny Stable Video Diffusion: image only, no prompt."""
    torch.manual_seed(0)
    unet = diffusers.UNetSpatioTemporalConditionModel(
        block_out_channels=(32, 64),
        layers_per_block=1,
        sample_size=16,
        down_block_types=("CrossAttnDownBlockSpatioTemporal", "DownBlockSpatioTemporal"),
        up_block_types=("UpBlockSpatioTemporal", "CrossAttnUpBlockSpatioTemporal"),
        cross_attention_dim=32,
        num_attention_heads=8,
        projection_class_embeddings_input_dim=96,
        addition_time_embed_dim=32,
        num_frames=3,
    )
    vision = CLIPVisionConfig(
        hidden_size=32,
        projection_dim=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=224,
        intermediate_size=37,
        patch_size=112,
    )
    vae = diffusers.AutoencoderKLTemporalDecoder(
        block_out_channels=(32, 32), down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"), latent_channels=4
    )
    folder = tmp_path_factory.mktemp("svd")
    diffusers.StableVideoDiffusionPipeline(
        vae=vae,
        image_encoder=CLIPVisionModelWithProjection(vision),
        unet=unet,
        scheduler=diffusers.EulerDiscreteScheduler(prediction_type="v_prediction", use_karras_sigmas=True),
        feature_extractor=CLIPImageProcessor(crop_size=224, size=224),  # pyrefly: ignore[unexpected-keyword]
    ).save_pretrained(folder)
    return str(folder)


@pytest.fixture(scope="module")
def sana_model(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A tiny SANA-Video, the default family: text and image with the same weights."""
    torch.manual_seed(0)
    transformer = diffusers.SanaVideoTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=12,
        num_layers=1,
        num_cross_attention_heads=2,
        cross_attention_head_dim=12,
        cross_attention_dim=24,
        caption_channels=8,
        sample_size=30,
        rope_max_seq_len=32,
    )
    encoder = Gemma2Model(
        Gemma2Config(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
        )
    )
    folder = tmp_path_factory.mktemp("sana")
    diffusers.SanaVideoPipeline(
        tokenizer=_tokenizer(),
        text_encoder=encoder,
        vae=diffusers.AutoencoderKLWan(base_dim=3, dim_mult=[1, 1, 1, 1], num_res_blocks=1),
        transformer=transformer,
        scheduler=diffusers.DPMSolverMultistepScheduler(
            use_flow_sigmas=True, prediction_type="flow_prediction", flow_shift=8.0
        ),
    ).save_pretrained(folder)
    return str(folder)


@pytest.fixture
def small_sana(sana_model: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """The tiny SANA-Video with its 480p resolution bins replaced by a small one."""
    from diffusers.pipelines.sana_video import pipeline_sana_video, pipeline_sana_video_i2v

    for module in (pipeline_sana_video, pipeline_sana_video_i2v):
        monkeypatch.setattr(module, "ASPECT_RATIO_480_BIN", {"1.0": [32.0, 32.0]})
    return sana_model


def _spy(monkeypatch: pytest.MonkeyPatch, pipeline_class: type) -> list[dict[str, Any]]:
    """Record the arguments of every call of a pipeline class, which then runs normally."""
    calls: list[dict[str, Any]] = []
    # __wrapped__ is the undecorated function, whose signature the generators inspect
    original: Any = pipeline_class.__call__

    def call(self: Any, **arguments: Any) -> Any:
        calls.append(arguments)
        return original(self, **arguments)

    call.__wrapped__ = original  # type: ignore[attr-defined]
    monkeypatch.setattr(pipeline_class, "__call__", call)
    return calls


def _same(first: Image.Image, second: Image.Image) -> bool:
    return ImageChops.difference(first, second).getbbox() is None


# ---------------------------------------------------------------------------
# generate_image
# ---------------------------------------------------------------------------


class TestGenerateImage:
    @pytest.fixture
    def router(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
        """Record what reaches the router."""
        calls: list[tuple[Any, ...]] = []

        def fake(prompt: str, provider: str | None = None, model: str | None = None, **options: Any) -> Any:
            calls.append((prompt, provider, model, options))
            return pyllmrouter.GeneratedImage(b"png", "image/png", provider or "auto", model or "")

        monkeypatch.setattr(pyllmrouter, "generate_image", fake)
        return calls

    @staticmethod
    def _configure(provider: str) -> None:
        pyllmrouter.config_path().write_text(f'[image]\nprovider = "{provider}"\n', encoding="utf-8")

    def test_defaults_to_local_diffusers(self, router):
        result = generate_image("a cat", model="m", size="512x512", seed=3)

        assert result.provider == "diffusers"
        assert router == [("a cat", "diffusers", "m", {"size": "512x512", "seed": 3})]

    def test_precedence_is_argument_environment_config_default(self, router, monkeypatch):
        self._configure("codex")
        assert generate_image("x").provider == "codex"
        monkeypatch.setenv("LLMROUTER_IMAGE_PROVIDER", "openai")
        assert generate_image("x").provider == "openai"
        assert generate_image("x", provider="gemini").provider == "gemini"
        monkeypatch.setenv("LLMROUTER_IMAGE_PROVIDER", "  ")
        assert generate_image("x", provider=" ").provider == "codex"

    def test_the_model_variable_wins_over_the_routers_file(self, router, monkeypatch):
        pyllmrouter.config_path().write_text('[image]\ndiffusers_model = "file"\n', encoding="utf-8")
        generate_image("x")
        monkeypatch.setenv("DIFFUSERS_IMAGE_MODEL", "variable")
        generate_image("x")
        generate_image("x", model="argument")
        assert [model for _, _, model, _ in router] == [None, "variable", "argument"]

    @pytest.mark.parametrize("source", ["argument", "environment", "config"])
    def test_auto_is_the_routers_own_selection(self, source, monkeypatch):
        class Fake:
            def __init__(self, model: str | None = None) -> None:
                self.model = model

            def generate(self, prompt: str, **_: Any) -> pyllmrouter.GeneratedImage:
                return pyllmrouter.GeneratedImage(prompt.encode(), "image/png", "gemini", "")

        def probe_only_gemini(name: str) -> SimpleNamespace:
            return SimpleNamespace(name=name, available=name == "gemini", detail="")

        monkeypatch.setattr("pyllmrouter.images.probe_image_provider", probe_only_gemini)
        monkeypatch.setattr("pyllmrouter.images.get_image_class", lambda _: Fake)
        if source == "environment":
            monkeypatch.setenv("LLMROUTER_IMAGE_PROVIDER", "auto")
        elif source == "config":
            self._configure("auto")

        assert generate_image("x", provider="auto" if source == "argument" else None).provider == "gemini"


def test_importing_the_module_is_cheap():
    code = "import sys, apexmusic.llm.image; sys.exit(bool({'torch', 'diffusers', 'transformers'} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0  # noqa: S603


# ---------------------------------------------------------------------------
# ImageGenerator
# ---------------------------------------------------------------------------


class TestImageGenerator:
    def test_defaults(self, monkeypatch):
        generator = ImageGenerator()
        assert generator.model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"
        assert (generator.device, generator.dtype) == ("cpu", torch.float32)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert (ImageGenerator().device, ImageGenerator().dtype) == ("cuda", torch.float16)
        # missed-04: the dtype follows the device, not the machine
        assert ImageGenerator(device="cpu").dtype == torch.float32
        assert ImageGenerator(device="cpu", dtype=torch.bfloat16).dtype == torch.bfloat16

    def test_loads_lazily_and_keeps_the_safety_checker(self, sd_model, monkeypatch):
        loads: list[dict[str, Any]] = []
        original = diffusers.StableDiffusionPipeline.from_pretrained

        def load(*args: Any, **options: Any) -> Any:
            loads.append(options)
            return original(*args, **options)

        monkeypatch.setattr(diffusers.StableDiffusionPipeline, "from_pretrained", load)
        generator = ImageGenerator(sd_model)
        assert loads == []
        assert generator.txt2img_pipeline is generator.txt2img_pipeline
        assert loads == [{"torch_dtype": torch.float32}]

    def test_text_and_image_input_share_weights_and_dtype(self, sd_model):
        generator = ImageGenerator(sd_model, dtype=torch.float16)

        text, image = generator.txt2img_pipeline, generator.img2img_pipeline

        assert image.unet is text.unet
        assert image.vae is text.vae
        assert {text.unet.dtype, text.vae.dtype, text.text_encoder.dtype} == {torch.float16}

    def test_attention_slicing_is_opt_in(self, sd_model):
        def processors(generator: ImageGenerator) -> set[str]:
            return {type(p).__name__ for p in generator.txt2img_pipeline.unet.attn_processors.values()}

        assert processors(ImageGenerator(sd_model)) == {"AttnProcessor2_0"}
        assert processors(ImageGenerator(sd_model, enable_attention_slicing=True)) == {"SlicedAttnProcessor"}

    def test_seed_is_reproducible_and_local(self, sd_model):
        generator = ImageGenerator(sd_model)
        state = torch.get_rng_state()

        def draw(seed: int) -> Image.Image:
            return generator.generate("cat", height=32, width=32, num_inference_steps=1, seed=seed)[0]

        first, again, other = draw(7), draw(7), draw(8)

        assert _same(first, again)
        assert not _same(first, other)
        assert torch.equal(state, torch.get_rng_state())

    def test_text_arguments_reach_the_pipeline(self, sd_model, monkeypatch):
        calls = _spy(monkeypatch, diffusers.StableDiffusionPipeline)

        images = ImageGenerator(sd_model).generate_from_prompt(
            "cat", "dog", height=32, width=48, num_inference_steps=1, guidance_scale=2.0, num_images_per_prompt=2
        )

        assert [i.size for i in images] == [(48, 32)] * 2
        assert calls[0].pop("generator") is None
        assert calls == [
            {
                "prompt": "cat",
                "negative_prompt": "dog",
                "height": 32,
                "width": 48,
                "num_inference_steps": 1,
                "guidance_scale": 2.0,
                "num_images_per_prompt": 2,
            }
        ]

    def test_reference_is_upright_and_bounded(self, sd_model, tmp_path):
        photo = tmp_path / "phone.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6  # orientation: rotated by 90 degrees
        Image.new("RGB", (300, 400), "green").save(photo, exif=exif)
        generator = ImageGenerator(sd_model)

        images = generator.generate(
            "cat", reference_images=[photo, Image.new("L", (30, 21))], height=32, width=64, num_inference_steps=2
        )

        assert [i.size for i in images] == [(64, 48), (24, 16)]

    @pytest.mark.parametrize(("strength", "steps"), [(0, 50), (0.3, 3)])
    def test_no_step_to_run_returns_the_reference(self, sd_model, strength, steps):
        reference = Image.new("RGB", (32, 32), "blue")
        images = ImageGenerator(sd_model).generate_from_reference(
            "cat", reference, strength=strength, num_inference_steps=steps, num_images_per_prompt=2
        )
        assert len(images) == 2
        assert all(_same(image, reference) for image in images)

    def test_context_manager_drops_the_pipelines(self, sd_model):
        with ImageGenerator(sd_model) as generator:
            first = generator.img2img_pipeline
        assert generator.img2img_pipeline is not first


# ---------------------------------------------------------------------------
# VideoGenerator
# ---------------------------------------------------------------------------


class TestVideoModelChoice:
    def test_precedence(self, monkeypatch):
        assert VideoGenerator().model_id == DEFAULT_VIDEO_MODEL == "Efficient-Large-Model/SANA-Video_2B_480p_diffusers"
        monkeypatch.setenv("APEXMUSIC_VIDEO_MODEL", "env/model")
        assert VideoGenerator().model_id == "env/model"
        assert VideoGenerator("arg/model").model_id == "arg/model"

    def test_bad_offload_values(self):
        with pytest.raises(ValueError, match="offload"):
            VideoGenerator(offload="everything")
        with pytest.raises(ValueError, match="CUDA"):
            VideoGenerator(device="cpu", offload="model")

    def test_settings_fill_what_the_caller_leaves_out(self, ms_model, monkeypatch):
        for name, text in {"FRAMES": "3", "STEPS": "2", "GUIDANCE": "0", "VARIANT": "fp16", "OFFLOAD": "none"}.items():
            monkeypatch.setenv(f"APEXMUSIC_VIDEO_{name}", text)
        generator = VideoGenerator(ms_model, device="cpu")
        assert (generator.variant, generator.offload) == ("fp16", "none")
        generator = VideoGenerator(ms_model, device="cpu", variant="main", offload="auto")
        assert (generator.variant, generator.offload) == ("main", "auto")

        generator.variant = None  # the small test model has only its main files
        calls = _spy(monkeypatch, type(generator.pipeline))
        assert len(generator.generate("cat", height=32, width=32)) == 3
        assert len(generator.generate("cat", height=32, width=32, num_frames=2, num_inference_steps=1)) == 2
        assert [(c["num_inference_steps"], c["guidance_scale"]) for c in calls] == [(2, 0), (1, 0)]

    def test_bad_frame_count(self, ms_model):
        with pytest.raises(ValueError, match="num_frames"):
            VideoGenerator(ms_model).generate("cat", num_frames=0)

    def test_unknown_pipeline_class(self, tmp_path):
        (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "FuturePipeline"}), encoding="utf-8")
        with pytest.raises(ValueError, match="FuturePipeline"):
            VideoGenerator(str(tmp_path)).generate("cat")


class TestTextToVideo:
    def test_frames_are_pil_images_and_can_be_saved(self, ms_model, tmp_path):
        generator = VideoGenerator(ms_model, device="cpu")

        frames = generator.generate("cat", num_frames=4, num_inference_steps=1, height=32, width=48, seed=1)

        assert [f.size for f in frames] == [(48, 32)] * 4
        assert all(isinstance(f, Image.Image) for f in frames)
        output = generator.frames_to_video(frames, tmp_path / "out" / "clip.mp4")
        assert output == tmp_path / "out" / "clip.mp4"
        assert generator.fps == 8
        assert probe_duration(output) == pytest.approx(0.5)

    def test_frames_to_video_with_audio(self, ms_model, tmp_path):
        audio = tmp_path / "tone.wav"
        subprocess.run(  # noqa: S603
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=3", str(audio)],  # noqa: S607
            check=True,
        )
        frames = [Image.new("RGB", (65, 63))] * 8

        output = VideoGenerator(ms_model).frames_to_video(frames, tmp_path / "clip.mp4", fps=4, audio_path=audio)

        assert {s["codec_type"] for s in probe(output)["streams"]} == {"video", "audio"}
        assert probe_duration(output) == pytest.approx(2, abs=0.1)

    def test_seed_is_reproducible_and_local(self, ms_model):
        generator = VideoGenerator(ms_model)
        state = torch.get_rng_state()

        def draw(seed: int) -> Image.Image:
            frames = generator.generate_from_prompt(
                "cat", num_frames=1, num_inference_steps=1, height=32, width=32, seed=seed
            )
            return frames[0]

        assert _same(draw(7), draw(7))
        assert not _same(draw(7), draw(8))
        assert torch.equal(state, torch.get_rng_state())

    def test_reference_is_refused_before_loading(self, ms_model, monkeypatch):
        monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", None)
        with pytest.raises(ValueError, match="reference image"):
            VideoGenerator(ms_model).generate("cat", reference_image=Image.new("RGB", (32, 32)))

    def test_variant_is_loaded(self, ms_model, tmp_path):
        pipeline = diffusers.DiffusionPipeline.from_pretrained(ms_model, torch_dtype=torch.float16)
        pipeline.save_pretrained(tmp_path, variant="fp16")

        assert VideoGenerator(str(tmp_path), variant="fp16").pipeline.unet.dtype == torch.float32  # CPU

    def test_attention_slicing_is_opt_in(self, ms_model):
        def sliced(generator: VideoGenerator) -> bool:
            names = {type(p).__name__ for p in generator.pipeline.unet.attn_processors.values()}
            return "SlicedAttnProcessor" in names

        assert not sliced(VideoGenerator(ms_model))
        assert sliced(VideoGenerator(ms_model, enable_attention_slicing=True))


class TestImageToVideo:
    def test_model_without_prompt(self, svd_model, monkeypatch, caplog):
        calls = _spy(monkeypatch, diffusers.StableVideoDiffusionPipeline)
        generator = VideoGenerator(svd_model)

        with caplog.at_level(logging.INFO, logger=image_module.__name__):
            frames = generator.generate_with_reference(
                "cat", Image.new("RGB", (90, 40), "red"), guidance_scale=3.0, num_inference_steps=1, height=32, width=32
            )

        assert [f.size for f in frames] == [(32, 32)] * 3  # the model's own frame count
        assert calls[0]["image"].size == (32, 32)  # cropped, not stretched
        assert not {"prompt", "guidance_scale", "strength"} & calls[0].keys()
        assert "guidance_scale, prompt" in caplog.text
        assert generator.fps == 7

    def test_reference_is_required(self, svd_model, monkeypatch):
        monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", None)
        with pytest.raises(ValueError, match="reference image"):
            VideoGenerator(svd_model).generate("cat")


class TestSana:
    def test_text_and_image_with_the_same_weights(self, small_sana, monkeypatch, caplog):
        text_calls = _spy(monkeypatch, diffusers.SanaVideoPipeline)
        image_calls = _spy(monkeypatch, diffusers.SanaImageToVideoPipeline)
        options: dict[str, Any] = {"num_frames": 4, "num_inference_steps": 2, "height": 40, "width": 30, "seed": 1}

        with VideoGenerator(small_sana) as generator, caplog.at_level(logging.INFO, logger=image_module.__name__):
            text = generator.generate("cat", **options)
            still = generator.generate("cat", Image.new("RGB", (50, 50), "blue"), **options)
            again = generator.generate("cat", **options)

        assert [f.size for f in text] == [f.size for f in still] == [(32, 32)] * 5
        assert _same(text[4], again[4])
        assert (len(text_calls), len(image_calls)) == (2, 1)
        assert text_calls[0]["frames"] == 5
        assert text_calls[0]["prompt"] == "cat motion score: 30."
        assert text_calls[0]["guidance_scale"] == pytest.approx(6)
        assert "30x40 -> 32x32" in caplog.text
        assert "4 -> 5" in caplog.text
        assert generator.fps == 16

    def test_long_prompt_keeps_the_text_the_model_expects(self, small_sana, monkeypatch, caplog):
        calls = _spy(monkeypatch, diffusers.SanaVideoPipeline)
        generator = VideoGenerator(small_sana)
        generator.generate("cat " * 400, num_frames=1, num_inference_steps=1, height=32, width=32)

        sent = calls[0]["prompt"]
        assert sent.endswith("cat motion score: 30.")
        tokenizer = generator.pipeline.tokenizer
        assert 290 < len(tokenizer.encode(sent)) <= 298  # what the pipeline reads of a prompt
        assert "400 tokens" in caplog.text

    def test_image_pipeline_keeps_mixed_precision(self, sana_model):
        generator = VideoGenerator(sana_model, dtype=torch.bfloat16)
        text = generator.pipeline
        image = generator._sibling(diffusers.SanaImageToVideoPipeline)

        assert image.transformer is text.transformer
        assert (text.transformer.dtype, text.text_encoder.dtype) == (torch.bfloat16, torch.bfloat16)
        assert text.vae.dtype == torch.float32
        assert text.vae.use_tiling
        assert text.vae.use_slicing

    @pytest.mark.parametrize("mode", ["model", "sequential"])
    def test_offloading_survives_switching_pipelines(self, small_sana, mode, monkeypatch):
        """Accelerate's hooks live on the shared modules: the CPU stands in for the GPU here."""
        sequential = accelerate.cpu_offload
        # diffusers asks for "cpu:0", which accelerate handles only as "cpu" (a GPU is always "cuda:N")
        cpu = torch.device("cpu")
        monkeypatch.setattr(accelerate, "cpu_offload", lambda model, _, **rest: sequential(model, cpu, **rest))
        generator = VideoGenerator(small_sana)
        monkeypatch.setattr(generator, "_choose_mode", lambda _: mode)
        options: dict[str, Any] = {"num_frames": 5, "num_inference_steps": 1, "height": 32, "width": 32, "seed": 1}
        picture = Image.new("RGB", (32, 32), "blue")

        frames = [generator.generate("cat", reference, **options)[4] for reference in (None, picture, None, picture)]

        assert _same(frames[0], frames[2])
        assert _same(frames[1], frames[3])
        assert hasattr(generator.pipeline.transformer, "_hf_hook")
        if mode == "model":  # only a pipeline that owns the hooks frees the GPU after its run
            assert all(pipeline._all_hooks for pipeline in generator._pipelines.values())


def test_preset_values_are_valid_for_their_model():
    for name, preset in image_module._VIDEO_PRESETS.items():
        parameters = image_module._parameters(getattr(diffusers, name))
        assert preset.frames_argument in parameters, name
        assert all(side and side % preset.size_multiple == 0 for side in (preset.width, preset.height)), name
        assert preset.frames is None or (preset.frames - 1) % preset.frame_step == 0, name
        if preset.image_class:
            companion = getattr(diffusers, preset.image_class)
            assert "image" in image_module._parameters(companion), name
            own_parts, its_parts = (
                inspect.signature(c).parameters.keys() for c in (getattr(diffusers, name), companion)
            )
            assert own_parts == its_parts, name


def test_unknown_model_uses_the_pipeline_signature(caplog):
    preset = image_module._preset_for(diffusers.HunyuanVideoPipeline)

    assert (preset.width, preset.height, preset.frames) == (1280, 720, 129)
    assert (preset.steps, preset.guidance, preset.fps) == (50, 6.0, 8)
    assert preset.frames_argument == "num_frames"
    assert preset.image_class is None
    assert "frame rate of HunyuanVideoPipeline is unknown" in caplog.text


def test_wan_image_to_video_plays_at_its_own_rate():
    assert image_module._preset_for(diffusers.WanImageToVideoPipeline).fps == 16


# ---------------------------------------------------------------------------
# GPU memory: decided from sizes, checked with stand-ins
# ---------------------------------------------------------------------------

_GIB = 1024**3


class FakePipeline:
    """Records how it is placed on the device; its modules have a size but no storage."""

    def __init__(self, *gigabytes: float) -> None:
        self.components: dict[str, Any] = {
            f"part{i}": torch.nn.Linear(1024, int(size * 1024 * 256), bias=False, device="meta")
            for i, size in enumerate(gigabytes)
        }
        self.components["scheduler"] = object()
        self.placed: list[tuple[str, str]] = []
        self.fail = False

    def to(self, device: str) -> None:
        self.placed.append(("to", device))

    def enable_model_cpu_offload(self, device: str) -> None:
        self.placed.append(("model", device))

    def enable_sequential_cpu_offload(self, device: str) -> None:
        self.placed.append(("sequential", device))

    def __call__(self, **_: Any) -> SimpleNamespace:
        if self.fail:
            raise torch.OutOfMemoryError
        return SimpleNamespace(frames=[[Image.new("RGB", (8, 8))]])


class TestMemory:
    @pytest.fixture
    def load(self, monkeypatch, ms_model):
        """Build a generator on a pretended GPU with some free memory."""

        def build(free: float, *sizes: float, model: str = ms_model, **options: Any) -> tuple[Any, FakePipeline, dict]:
            pipeline, seen = FakePipeline(*sizes), {}

            def from_pretrained(_: str, **arguments: Any) -> FakePipeline:
                seen.update(arguments)
                return pipeline

            monkeypatch.setattr(diffusers.DiffusionPipeline, "from_pretrained", from_pretrained)
            monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (int(free * _GIB), int(8 * _GIB)))
            return VideoGenerator(model, device="cuda", **options), pipeline, seen

        return build

    @pytest.mark.parametrize(
        ("free", "sizes", "expected"),
        [
            (24, (5, 4, 0.5), "to"),
            (11, (5.2, 4.1, 0.5), "model"),
            (7, (5.2, 4.1, 0.5), "sequential"),  # SANA-Video on an 8 GB card: 9 GiB in "model" mode
            (7.5, (2.6, 0.7, 0.2), "model"),
            (7.5, (9.5, 3.6, 0.5), "sequential"),
            (2, (5, 4, 0.5), "sequential"),
        ],
    )
    def test_auto_follows_the_free_memory(self, load, free, sizes, expected):
        generator, pipeline, _ = load(free, *sizes)
        generator.generate("cat")
        generator.generate("cat")
        assert pipeline.placed == [(expected, "cuda")]

    @pytest.mark.parametrize(
        ("offload", "expected"), [("none", "to"), ("model", "model"), ("sequential", "sequential")]
    )
    def test_explicit_mode(self, load, offload, expected):
        generator, pipeline, _ = load(1, 5, offload=offload)
        generator.generate("cat")
        assert pipeline.placed == [(expected, "cuda")]

    def test_a_failed_run_does_not_leave_weights_on_the_gpu(self, load):
        generator, pipeline, _ = load(12, 5, 4)
        pipeline.fail = True
        with pytest.raises(torch.OutOfMemoryError):
            generator.generate("cat")
        pipeline.fail = False
        generator.generate("cat")
        assert pipeline.placed == [("model", "cuda"), ("model", "cuda")]

    def test_precision_per_model(self, load, sana_model):
        generator, _, seen = load(24, 1)
        assert generator.pipeline is not None
        assert seen == {"torch_dtype": torch.float16, "variant": None}

        generator, _, seen = load(24, 1, model=sana_model, variant="fp16")
        assert generator.pipeline is not None
        assert seen == {"torch_dtype": {"default": torch.bfloat16, "vae": torch.float32}, "variant": "fp16"}

    def test_close_releases_and_reloads(self, load, monkeypatch):
        emptied: list[bool] = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
        generator, pipeline, _ = load(12, 5, 4)
        with generator:
            generator.generate("cat")
        assert emptied == [True]
        generator.generate("cat")
        assert pipeline.placed == [("model", "cuda")] * 2

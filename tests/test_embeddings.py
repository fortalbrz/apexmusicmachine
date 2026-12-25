"""Embeddings go through pyllmrouter: application layer, inference engine, CLI wiring, and the "no direct SDK" guard."""

import ast
import json
import re
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest
import requests
from pyllmrouter import BaseEmbedder, LLMError, Provider, ProviderStatus, detect_embedding_provider
from pyllmrouter.errors import ProviderUnavailableError
from pyllmrouter.providers import GeminiEmbedder, LlamaCppEmbedder, OllamaEmbedder
from typer.testing import CliRunner

from apexmusic import __main__ as cli
from apexmusic.constants import DEFAULT_OLLAMA_EMBEDDING
from apexmusic.llm.embeddings import (
    APEX_DEFAULT_EMBEDDING_MODELS,
    LEGACY_COLLECTION,
    LEGACY_SIGNATURE,
    collection_name,
    create_app_embedder,
)
from apexmusic.processing.inference import LyricInferenceEngine

VOCAB = ("rain", "fire", "love", "night")


class BagOfWords(BaseEmbedder):
    """Deterministic embedder: word counts over a tiny vocabulary (so nearest-neighbour search is checkable)."""

    provider: ClassVar[Provider] = Provider.OLLAMA
    default_model: ClassVar[str] = "bow"

    def __init__(self, model=None, *, provider=Provider.OLLAMA, fail=False):
        super().__init__(model)
        self._provider = provider
        self.fail = fail
        self.requests: list[list[str]] = []

    @property
    def signature(self) -> str:
        return f"{self._provider.value}:{self.model}"

    @classmethod
    def check_available(cls, model=None):
        del model
        return ProviderStatus(cls.provider, True, "fake")

    def _embed_batch(self, texts):
        self.requests.append(list(texts))
        if self.fail:
            raise LLMError("embedding backend down")
        return [[float(t.lower().count(w)) + 0.01 for w in VOCAB] for t in texts]


def _lyrics_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "lyrics"
    folder.mkdir()
    (folder / "storm.md").write_text("[Verse]\nrain rain rain falls\nrain on the glass", encoding="utf-8")
    (folder / "blaze.md").write_text("[Verse]\nfire fire burns bright\nfire in the sky", encoding="utf-8")
    return folder


# --------------------------------------------------------------------------- application layer
class TestCreateAppEmbedder:
    def test_default_models_cover_ollama_only(self):
        assert APEX_DEFAULT_EMBEDDING_MODELS == {Provider.OLLAMA: DEFAULT_OLLAMA_EMBEDDING}

    def test_ollama_uses_the_application_default_model(self):
        embedder = create_app_embedder("ollama")
        assert isinstance(embedder, OllamaEmbedder)
        assert embedder.model == DEFAULT_OLLAMA_EMBEDDING

    def test_model_precedence(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_EMBED_MODEL", "from-env")
        assert create_app_embedder("ollama").model == "from-env"  # env beats the application default
        assert create_app_embedder("ollama", "explicit").model == "explicit"  # explicit beats env
        assert create_app_embedder("ollama", "   ").model == "from-env"

    def test_gemini_uses_its_own_default(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        embedder = create_app_embedder("gemini")
        assert isinstance(embedder, GeminiEmbedder)
        assert embedder.model == "gemini-embedding-001"

    def test_provider_precedence_environment_variables(self, monkeypatch):
        monkeypatch.setenv("EMBEDDING_BACKEND", "ollama")
        assert create_app_embedder().provider is Provider.OLLAMA
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert create_app_embedder("gemini").provider is Provider.GEMINI  # explicit beats EMBEDDING_BACKEND

    def test_llmrouter_embedding_variable_is_honoured(self, monkeypatch):
        monkeypatch.setenv("LLMROUTER_EMBEDDING_PROVIDER", "ollama")
        assert create_app_embedder().provider is Provider.OLLAMA

    def test_chat_provider_settings_do_not_select_the_embedder(self, monkeypatch):
        monkeypatch.setenv("LLM_BACKEND", "claude")
        monkeypatch.setenv("LLMROUTER_PROVIDER", "anthropic")
        monkeypatch.setenv("EMBEDDING_BACKEND", "ollama")
        assert create_app_embedder().provider is Provider.OLLAMA

    @pytest.mark.parametrize("name", ["claude", "codex", "antigravity", "claude-agent-token"])
    def test_providers_without_an_embeddings_api_are_a_clear_error(self, name):
        with pytest.raises(ProviderUnavailableError, match="no embeddings API"):
            create_app_embedder(name)

    def test_auto_detection_runs_only_when_nothing_is_set(self):
        with patch("pyllmrouter.registry.probe_embedder", side_effect=AssertionError("must not probe")):
            create_app_embedder("ollama")
        statuses = {
            Provider.GEMINI: ProviderStatus(Provider.GEMINI, False, "no key"),
            Provider.OLLAMA: ProviderStatus(Provider.OLLAMA, True, "ok"),
            Provider.LLAMACPP: ProviderStatus(Provider.LLAMACPP, True, "ok"),
        }
        with patch("pyllmrouter.registry.probe_embedder", lambda p, *_a, **_k: statuses[p]):
            assert create_app_embedder().provider is Provider.OLLAMA

    def test_probing_checks_the_application_model(self):
        """The auto-detection probe must test the model Apex really uses (qwen3-embedding:4b), not the default."""
        seen = []

        def fake_check(cls, model=None):
            seen.append(model)
            return ProviderStatus(Provider.OLLAMA, True, "ok")

        with patch.object(OllamaEmbedder, "check_available", classmethod(fake_check)):
            detect_embedding_provider(order=["ollama"], default_models=APEX_DEFAULT_EMBEDDING_MODELS)
        assert seen == [DEFAULT_OLLAMA_EMBEDDING]

    def test_auto_detection_looks_for_the_requested_model(self):
        """Only the requested model is pulled: the application default must not be what is probed."""

        def fake_check(cls, model=None):
            return ProviderStatus(Provider.OLLAMA, model == "nomic-embed-text", "stub")

        def fake_down(cls, model=None):
            return ProviderStatus(Provider.LLAMACPP, False, "down")

        with (
            patch.object(OllamaEmbedder, "check_available", classmethod(fake_check)),
            patch.object(LlamaCppEmbedder, "check_available", classmethod(fake_down)),
        ):
            embedder = create_app_embedder(None, "nomic-embed-text")
        assert (embedder.provider, embedder.model) == (Provider.OLLAMA, "nomic-embed-text")


class TestLlamaCppModelName:
    """llama-server embeds with whatever file it has loaded, so the index must be named after that file."""

    def _served(self, *ids: str) -> MagicMock:
        return MagicMock(**{"json.return_value": {"data": [{"id": i} for i in ids]}})

    def test_the_served_model_names_the_embedding_space(self, monkeypatch):
        monkeypatch.setenv("LLAMACPP_EMBED_SERVER", "http://box:8081")
        with patch("requests.get", return_value=self._served("bge-m3.gguf")) as get:
            embedder = create_app_embedder("llamacpp")
        assert get.call_args.args == ("http://box:8081/v1/models",)
        assert embedder.signature == "llamacpp:bge-m3.gguf"

    def test_a_chosen_model_is_not_looked_up(self, monkeypatch):
        with patch("requests.get", side_effect=AssertionError("must not ask")):
            assert create_app_embedder("llamacpp", "mine").model == "mine"
            monkeypatch.setenv("LLAMACPP_EMBED_MODEL", "from-env")
            assert create_app_embedder("llamacpp").model == "from-env"

    def test_an_unknown_model_keeps_the_generic_name_and_warns(self, monkeypatch, caplog):
        monkeypatch.setenv("LLAMACPP_API_KEY", "SECRETKEY")
        answers = [requests.ConnectionError("down"), self._served(), self._served("a", "b")]
        for answer in answers:
            caplog.clear()
            with patch("requests.get", side_effect=[answer]):
                assert create_app_embedder("llamacpp").model == "default"
            assert "--embedding-model" in caplog.text
            assert "SECRETKEY" not in caplog.text


class TestCollectionName:
    def test_legacy_space_keeps_the_legacy_collection(self):
        assert f"ollama:{DEFAULT_OLLAMA_EMBEDDING}" == LEGACY_SIGNATURE
        assert collection_name(LEGACY_SIGNATURE) == LEGACY_COLLECTION == "lyrics"

    @pytest.mark.parametrize(
        "signature",
        [
            "ollama:nomic-embed-text",
            "gemini:gemini-embedding-001",
            "llamacpp:default",
            "ollama:" + "x" * 200,
            "a:b/c d",
        ],
    )
    def test_other_spaces_get_valid_chroma_names(self, signature):
        name = collection_name(signature)
        assert 3 <= len(name) <= 63
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]", name)
        assert name.startswith("lyrics__")

    def test_names_are_deterministic_and_collision_free(self):
        assert collection_name("ollama:a") == collection_name("ollama:a")
        names = {collection_name(f"ollama:model-{i}") for i in range(200)}
        assert len(names) == 200
        assert collection_name("ollama:a.b") != collection_name("ollama:a-b")  # same slug, different hash


# --------------------------------------------------------------------------- inference engine (real ChromaDB)
class TestInferenceEngine:
    def _engine(self, tmp_path, embedder=None):
        if not (tmp_path / "lyrics").exists():
            _lyrics_dir(tmp_path)
        return LyricInferenceEngine(
            lyrics_dir=str(tmp_path / "lyrics"), db_path=str(tmp_path / "db"), embedder=embedder or BagOfWords()
        )

    def test_indexing_embeds_the_chunks_through_the_embedder(self, tmp_path):
        embedder = BagOfWords()
        engine = self._engine(tmp_path, embedder)
        assert engine.index_lyrics() == 2
        assert sum(len(batch) for batch in embedder.requests) == engine._collection.count()
        assert engine.index_lyrics() == 0  # already indexed: no new embedding requests
        before = len(embedder.requests)
        engine.index_lyrics()
        assert len(embedder.requests) == before

    def test_force_reindex_replaces_the_documents(self, tmp_path):
        embedder = BagOfWords()
        engine = self._engine(tmp_path, embedder)
        engine.index_lyrics()
        count = engine._collection.count()
        before = len(embedder.requests)
        assert engine.index_lyrics(force=True) == 2
        assert len(embedder.requests) > before
        assert engine._collection.count() == count  # replaced, not duplicated

    def test_retrieval_uses_the_query_embedding(self, tmp_path):
        engine = self._engine(tmp_path)
        engine.index_lyrics()
        captured = {}

        class FakeChat:
            def chat_stream(self, prompt):
                captured["prompt"] = prompt
                yield "[Verse]\nnew words"

        with patch("apexmusic.llm.chat.create_llm", return_value=FakeChat()):
            result = engine.generate("a night of rain", n_results=1)
        assert "new words" in result
        assert "rain rain rain" in captured["prompt"]  # the nearest chunk (storm.md) was retrieved
        assert "fire fire" not in captured["prompt"]

    def test_the_topic_is_embedded_by_the_same_embedder(self, tmp_path):
        embedder = BagOfWords()
        engine = self._engine(tmp_path, embedder)
        engine.index_lyrics()
        embedder.requests.clear()

        class FakeChat:
            def chat_stream(self, prompt):
                yield "x"

        with patch("apexmusic.llm.chat.create_llm", return_value=FakeChat()):
            engine.generate("fire topic", n_results=1)
        assert embedder.requests == [["fire topic"]]

    def test_each_embedding_space_has_its_own_collection(self, tmp_path):
        _lyrics_dir(tmp_path)
        first = self._engine(tmp_path, BagOfWords("m1"))
        first.index_lyrics()
        second = self._engine(tmp_path, BagOfWords("m2"))  # same database, another embedding model
        assert second._collection.name != first._collection.name
        assert second._collection.count() == 0  # never mixes vectors of different models
        assert second.index_lyrics() == 2
        assert first._collection.count() > 0

    def test_the_default_ollama_space_reuses_the_legacy_collection(self, tmp_path):
        _lyrics_dir(tmp_path)
        engine = self._engine(tmp_path, BagOfWords(DEFAULT_OLLAMA_EMBEDDING))
        assert engine._collection.name == LEGACY_COLLECTION

    def test_a_legacy_collection_created_with_chromas_ollama_function_still_opens(self, tmp_path):
        import chromadb
        from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

        db = str(tmp_path / "db")
        legacy = chromadb.PersistentClient(path=db).get_or_create_collection(
            name="lyrics",
            embedding_function=OllamaEmbeddingFunction(  # type: ignore[arg-type]
                url="http://localhost:11434/api/embeddings", model_name=DEFAULT_OLLAMA_EMBEDDING
            ),
            metadata={"hnsw:space": "cosine"},
        )
        legacy.add(documents=["old song"], ids=["old_0"], embeddings=[[1.0, 0.0, 0.0, 0.0]])
        _lyrics_dir(tmp_path)
        engine = LyricInferenceEngine(
            lyrics_dir=str(tmp_path / "lyrics"), db_path=db, embedder=BagOfWords(DEFAULT_OLLAMA_EMBEDDING)
        )
        assert engine._collection.count() == 1  # the existing index is reused

    def test_embedding_failures_surface_as_llm_errors(self, tmp_path):
        engine = self._engine(tmp_path, BagOfWords(fail=True))
        with pytest.raises(LLMError, match="embedding backend down"):
            engine.index_lyrics()

    def test_embedding_failures_are_runtime_errors_so_the_cli_reports_them(self):
        assert issubclass(LLMError, RuntimeError)  # the handlers catch RuntimeError and exit 1

    def test_the_embedder_is_created_from_the_options_when_not_given(self, tmp_path):
        _lyrics_dir(tmp_path)
        with patch("apexmusic.llm.embeddings.create_embedder", return_value=BagOfWords("m")) as create:
            engine = LyricInferenceEngine(
                lyrics_dir=str(tmp_path / "lyrics"),
                db_path=str(tmp_path / "db"),
                embedding_provider="ollama",
                embedding_model="nomic-embed-text",
            )
        assert create.call_args.args == ("ollama", "nomic-embed-text")
        assert create.call_args.kwargs["default_models"] == APEX_DEFAULT_EMBEDDING_MODELS
        assert engine.embedder.signature == "ollama:m"

    def test_an_empty_collection_is_reported(self, tmp_path):
        engine = self._engine(tmp_path)
        with pytest.raises(RuntimeError, match="empty"):
            engine.generate("anything")


# --------------------------------------------------------------------------- CLI wiring
class TestCliEmbeddingOptions:
    def test_state_defaults_mean_auto_detect(self):
        assert not cli._State().embedding_provider
        assert not cli._State().embedding_model

    @pytest.mark.parametrize(
        ("command", "handler"),
        [("lyrics", "_handle_new_lyrics_data"), ("infer-lyrics", "_handle_infer_lyrics")],
    )
    def test_global_embedding_options_reach_the_handlers(self, monkeypatch, command, handler):
        seen = {}
        monkeypatch.setattr(cli, handler, lambda **kw: seen.update(kw) or 0)
        args = ["--embedding-provider", "gemini", "--embedding-model", "gemini-embedding-001", command, "rain"]
        assert CliRunner().invoke(cli.app, args).exit_code == 0
        assert (seen["embedding_provider"], seen["embedding_model"]) == ("gemini", "gemini-embedding-001")

    @pytest.mark.parametrize(
        ("command", "handler"),
        [("lyrics", "_handle_new_lyrics_data"), ("infer-lyrics", "_handle_infer_lyrics")],
    )
    def test_nothing_set_means_none_so_the_embedder_is_auto_detected(self, monkeypatch, command, handler):
        monkeypatch.setattr(cli, "_state", cli._State())
        seen = {}
        monkeypatch.setattr(cli, handler, lambda **kw: seen.update(kw) or 0)
        assert CliRunner().invoke(cli.app, [command, "rain"]).exit_code == 0
        assert seen["embedding_provider"] is None
        assert seen["embedding_model"] is None

    def test_handlers_pass_the_options_to_the_engine(self):
        with patch("apexmusic.processing.inference.LyricInferenceEngine", autospec=True) as engine_cls:
            engine_cls.return_value._collection = MagicMock()
            engine_cls.return_value._collection.count.return_value = 1
            engine_cls.return_value.generate.return_value = "la la"
            cli._handle_infer_lyrics(
                topic="t",
                lyrics_dir="l",
                db_path="d",
                model=None,
                reindex=False,
                output_file="",
                embedding_provider="ollama",
                embedding_model="nomic-embed-text",
            )
        engine_cls.assert_called_once_with(
            lyrics_dir="l", db_path="d", embedding_provider="ollama", embedding_model="nomic-embed-text"
        )

    def test_the_pipeline_lyric_step_honours_the_global_llm_and_embedding_options(self, monkeypatch, tmp_path):
        monkeypatch.setattr(cli, "_state", cli._State())
        monkeypatch.setattr(cli, "_require_tools", lambda *_names: None)
        seen = {}

        def stop_here(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop")

        monkeypatch.setattr(cli, "_generate_lyrics", stop_here)
        options = ["--provider", "gemini", "--model", "g1"]
        options += ["--embedding-provider", "ollama", "--embedding-model", "nomic-embed-text"]
        command = ["pipeline", "B", "--skip-download", "--skip-upload", "-o", str(tmp_path)]
        assert CliRunner().invoke(cli.app, [*options, *command]).exit_code == 1
        assert seen["backend"] == "gemini"
        assert seen["model"] == "g1"
        assert seen["embedding_provider"] == "ollama"
        assert seen["embedding_model"] == "nomic-embed-text"


class TestProvidersCommandShowsEmbeddings:
    def _statuses(self):
        chat = [ProviderStatus(Provider.ANTHROPIC, True, "key set"), ProviderStatus(Provider.OLLAMA, False, "down")]
        embed = [
            ProviderStatus(Provider.GEMINI, True, "key set"),
            ProviderStatus(Provider.OLLAMA, True, "model pulled"),
        ]
        return chat, embed

    def test_text_output_has_both_tables(self):
        chat, embed = self._statuses()
        with (
            patch("pyllmrouter.probe_providers", return_value=chat),
            patch("pyllmrouter.probe_embedders", return_value=embed),
        ):
            result = CliRunner().invoke(cli.app, ["providers"])
        assert result.exit_code == 0
        assert "LLM providers" in result.output
        assert "Embedding providers" in result.output
        assert "1. [OK ] gemini" in result.output

    def test_embeddings_only_json(self):
        chat, embed = self._statuses()
        with (
            patch("pyllmrouter.probe_providers", return_value=chat),
            patch("pyllmrouter.probe_embedders", return_value=embed),
        ):
            result = CliRunner().invoke(cli.app, ["providers", "--embeddings", "--json"])
        assert result.exit_code == 0
        assert [row["provider"] for row in json.loads(result.output)] == ["gemini", "ollama"]

    def test_exit_code_follows_the_shown_kind(self):
        embed_none = [ProviderStatus(Provider.OLLAMA, False, "down")]
        chat_ok = [ProviderStatus(Provider.ANTHROPIC, True, "key set")]
        with (
            patch("pyllmrouter.probe_providers", return_value=chat_ok),
            patch("pyllmrouter.probe_embedders", return_value=embed_none),
        ):
            assert CliRunner().invoke(cli.app, ["providers"]).exit_code == 0  # chat available
            assert CliRunner().invoke(cli.app, ["providers", "--embeddings"]).exit_code == 1

    def test_the_system_test_reports_the_embedding_providers(self, capsys):
        _chat, embed = self._statuses()
        with (
            patch("pyllmrouter.probe_providers", return_value=[ProviderStatus(Provider.ANTHROPIC, True, "k")]),
            patch("pyllmrouter.probe_embedders", return_value=embed),
            patch("torch.cuda.is_available", return_value=False),
        ):
            assert cli._handle_test() == 0
        assert "OK embedding provider gemini: key set" in capsys.readouterr().out

    def test_the_system_test_flags_missing_embeddings(self, caplog):
        none = [ProviderStatus(Provider.OLLAMA, False, "down")]
        with (
            patch("pyllmrouter.probe_providers", return_value=[ProviderStatus(Provider.ANTHROPIC, True, "k")]),
            patch("pyllmrouter.probe_embedders", return_value=none),
            patch("torch.cuda.is_available", return_value=False),
        ):
            cli._handle_test()
        assert "No embedding provider available" in caplog.text


# ----------------------------------------------------------------- guard: ALL model access goes through pyllmrouter
SRC = Path(__file__).resolve().parent.parent / "src" / "apexmusic"
FORBIDDEN_IMPORTS = (
    "ollama",
    "anthropic",
    "openai",
    "openai_codex",
    "claude_agent_sdk",
    "google.genai",
    "google.generativeai",
    "chromadb.utils.embedding_functions",
)
FORBIDDEN_ENDPOINTS = (
    "11434",
    "api.anthropic.com",
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "/api/embed",
)


def _python_files():
    return sorted(p for p in SRC.rglob("*.py") if "egg-info" not in str(p))


class TestAllLlmAccessGoesThroughpyllmrouter:
    @pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(SRC)))
    def test_no_direct_model_sdk_imports(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported += [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
        bad = [m for m in imported if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_IMPORTS)]
        assert not bad, f"{path.name} imports a model SDK directly ({bad}); use pyllmrouter"

    @pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(SRC)))
    def test_no_hardcoded_model_endpoints(self, path):
        text = path.read_text(encoding="utf-8")
        bad = [e for e in FORBIDDEN_ENDPOINTS if e in text]
        assert not bad, f"{path.name} hard-codes a model endpoint ({bad}); use pyllmrouter"

    def test_the_guard_actually_sees_the_source_tree(self):
        names = {p.name for p in _python_files()}
        assert {"chat.py", "embeddings.py", "inference.py", "translation.py", "video.py", "__main__.py"} <= names

    def test_the_llm_modules_depend_on_pyllmrouter(self):
        for name in ("llm/chat.py", "llm/embeddings.py"):
            assert "from pyllmrouter import" in (SRC / name).read_text(encoding="utf-8"), name

    def test_pyproject_has_no_direct_ollama_dependency(self):
        pyproject = (SRC.parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        assert "pyllmrouter[all]" in pyproject
        assert not re.search(r'^\s*"ollama[>=<~ ]', pyproject, flags=re.MULTILINE)

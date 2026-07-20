"""Tests for LyricsTranslationService."""

from unittest.mock import MagicMock, patch

from apexmusic.processing.translation import LyricsTranslationService

SAMPLE_LYRICS = """\
[Verse]
I walk alone in the dark
[Chorus]
(soft, breathy vocals)
Burning like a star
"""


def _mock_chat(response: str = "mocked response") -> MagicMock:
    chat = MagicMock()
    chat.chat.return_value = response
    return chat


class TestConstructor:
    def test_defaults(self):
        svc = LyricsTranslationService()
        assert svc._backend == "ollama"
        assert svc._model is None
        assert svc.languages == ["es", "pt-BR", "de"]

    def test_custom_languages(self):
        svc = LyricsTranslationService(languages=["fr", "ja"])
        assert svc.languages == ["fr", "ja"]

    def test_backend_claude(self):
        svc = LyricsTranslationService(backend="claude")
        assert svc._backend == "claude"

    def test_backend_env_fallback(self, monkeypatch):
        monkeypatch.setenv("LLM_BACKEND", "claude")
        svc = LyricsTranslationService()
        assert svc._backend == "claude"


class TestCreateChat:
    def test_creates_ollama_chat(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch("apexmusic.processing.translation.OllamaChat") as mock_ollama:
            svc._create_chat()
            mock_ollama.assert_called_once()

    def test_creates_claude_chat(self):
        svc = LyricsTranslationService(backend="claude")
        with patch("apexmusic.processing.translation.ClaudeChat") as mock_claude:
            svc._create_chat()
            mock_claude.assert_called_once()


class TestGenerateTitle:
    def test_returns_stripped_response(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat("  Burning Star  ")):
            result = svc._generate_title(SAMPLE_LYRICS)
        assert result == "Burning Star"

    def test_prompt_contains_lyrics_tags(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat("A Title")
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._generate_title(SAMPLE_LYRICS)
        prompt = mock.chat.call_args[0][0]
        assert "[Chorus]" in prompt
        assert "(soft, breathy vocals)" in prompt

    def test_returns_empty_string_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = RuntimeError("network error")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._generate_title(SAMPLE_LYRICS)
        assert not result


class TestGenerateAnalysis:
    def test_returns_stripped_response(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat("  Para one.\n\nPara two.  ")):
            result = svc._generate_analysis(SAMPLE_LYRICS, "Burning Star")
        assert result == "Para one.\n\nPara two."

    def test_prompt_contains_lyrics_and_title(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat("analysis text")
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._generate_analysis(SAMPLE_LYRICS, "Burning Star")
        prompt = mock.chat.call_args[0][0]
        assert "Burning Star" in prompt
        assert "[Chorus]" in prompt

    def test_returns_empty_string_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = RuntimeError("timeout")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._generate_analysis(SAMPLE_LYRICS, "Burning Star")
        assert not result


class TestGenerateSocialPost:
    def test_returns_stripped_response(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat("  omg this bops 🔥  ")):
            result = svc._generate_social_post(SAMPLE_LYRICS, "Burning Star")
        assert result == "omg this bops 🔥"

    def test_prompt_contains_title_and_lyrics(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat("social post")
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._generate_social_post(SAMPLE_LYRICS, "Burning Star")
        prompt = mock.chat.call_args[0][0]
        assert "Burning Star" in prompt
        assert "Burning like a star" in prompt

    def test_returns_empty_string_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = ConnectionError("refused")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._generate_social_post(SAMPLE_LYRICS, "Burning Star")
        assert not result

"""Tests for LyricsTranslationService."""

import os
import unittest
from unittest.mock import MagicMock, patch

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL
from apexmusic.processing.translation import LyricsTranslationService, _parse_translation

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


class TestConstructor(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            svc = LyricsTranslationService()
        self.assertEqual(svc._backend, "ollama")
        self.assertIsNone(svc._model)
        self.assertEqual(svc.languages, ["es", "pt-BR", "de"])

    def test_claude_backend_defaults_to_default_claude_model(self):
        svc = LyricsTranslationService(backend="claude")
        with (
            patch.dict(os.environ, {"CLAUDE_TOKEN": "k"}, clear=True),
            patch("apexmusic.processing.translation.ClaudeChat") as mock_claude,
        ):
            svc._create_chat()
        mock_claude.assert_called_once_with(model=DEFAULT_CLAUDE_MODEL)

    def test_ollama_model_resolves_default_when_env_unset(self):
        svc = LyricsTranslationService(backend="ollama")
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("apexmusic.processing.translation.OllamaChat") as mock_ollama,
        ):
            svc._create_chat()
        mock_ollama.assert_called_once_with(model=DEFAULT_OLLAMA_MODEL)

    def test_ollama_model_honours_env(self):
        svc = LyricsTranslationService(backend="ollama")
        with (
            patch.dict(os.environ, {"OLLAMA_MODEL": "my-model"}, clear=True),
            patch("apexmusic.processing.translation.OllamaChat") as mock_ollama,
        ):
            svc._create_chat()
        mock_ollama.assert_called_once_with(model="my-model")

    def test_explicit_model_beats_env(self):
        svc = LyricsTranslationService(backend="ollama", model="explicit")
        with (
            patch.dict(os.environ, {"OLLAMA_MODEL": "my-model"}, clear=True),
            patch("apexmusic.processing.translation.OllamaChat") as mock_ollama,
        ):
            svc._create_chat()
        mock_ollama.assert_called_once_with(model="explicit")

    def test_custom_languages(self):
        svc = LyricsTranslationService(languages=["fr", "ja"])
        self.assertEqual(svc.languages, ["fr", "ja"])

    def test_backend_claude(self):
        svc = LyricsTranslationService(backend="claude")
        self.assertEqual(svc._backend, "claude")

    def test_backend_env_fallback(self):
        with patch.dict(os.environ, {"LLM_BACKEND": "claude"}):
            svc = LyricsTranslationService()
        self.assertEqual(svc._backend, "claude")


class TestCreateChat(unittest.TestCase):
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


class TestGenerateTitle(unittest.TestCase):
    def test_returns_stripped_response(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat("  Burning Star  ")):
            result = svc._generate_title(SAMPLE_LYRICS)
        self.assertEqual(result, "Burning Star")

    def test_prompt_contains_lyrics_tags(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat("A Title")
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._generate_title(SAMPLE_LYRICS)
        prompt = mock.chat.call_args[0][0]
        self.assertIn("[Chorus]", prompt)
        self.assertIn("(soft, breathy vocals)", prompt)

    def test_returns_empty_string_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = RuntimeError("network error")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._generate_title(SAMPLE_LYRICS)
        self.assertEqual(result, "")


class TestGenerateAnalysis(unittest.TestCase):
    def test_returns_stripped_response(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat("  Para one.\n\nPara two.  ")):
            result = svc._generate_analysis(SAMPLE_LYRICS, "Burning Star")
        self.assertEqual(result, "Para one.\n\nPara two.")

    def test_prompt_contains_lyrics_and_title(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat("analysis text")
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._generate_analysis(SAMPLE_LYRICS, "Burning Star")
        prompt = mock.chat.call_args[0][0]
        self.assertIn("Burning Star", prompt)
        self.assertIn("[Chorus]", prompt)

    def test_returns_empty_string_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = RuntimeError("timeout")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._generate_analysis(SAMPLE_LYRICS, "Burning Star")
        self.assertEqual(result, "")


class TestGenerateSocialPost(unittest.TestCase):
    def test_returns_stripped_response(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat("  omg this bops 🔥  ")):
            result = svc._generate_social_post(SAMPLE_LYRICS, "Burning Star")
        self.assertEqual(result, "omg this bops 🔥")

    def test_prompt_contains_title_and_lyrics(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat("social post")
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._generate_social_post(SAMPLE_LYRICS, "Burning Star")
        prompt = mock.chat.call_args[0][0]
        self.assertIn("Burning Star", prompt)
        self.assertIn("Burning like a star", prompt)

    def test_returns_empty_string_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = ConnectionError("refused")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._generate_social_post(SAMPLE_LYRICS, "Burning Star")
        self.assertEqual(result, "")


class TestParseTranslation(unittest.TestCase):
    def test_all_fields_present(self):
        raw = "TITLE:\nEl título\nLYRICS:\nLetra aquí\nANALYSIS:\nAnálisis\nBRIEF:\nPublicación"
        result = _parse_translation(raw, "es")
        self.assertEqual(result["language"], "es")
        self.assertEqual(result["title"], "El título")
        self.assertEqual(result["lyrics"], "Letra aquí")
        self.assertEqual(result["analysis"], "Análisis")
        self.assertEqual(result["brief"], "Publicación")

    def test_missing_label_returns_empty_string(self):
        raw = "TITLE:\nEl título\nLYRICS:\nLetra"
        result = _parse_translation(raw, "es")
        self.assertEqual(result["analysis"], "")
        self.assertEqual(result["brief"], "")

    def test_preserves_multiline_lyrics(self):
        raw = "TITLE:\nT\nLYRICS:\nLine one\nLine two\n[Chorus]\nANALYSIS:\nA\nBRIEF:\nB"
        result = _parse_translation(raw, "de")
        self.assertEqual(result["lyrics"], "Line one\nLine two\n[Chorus]")


class TestTranslateOne(unittest.TestCase):
    RAW_RESPONSE = (
        "TITLE:\nEstrella en llamas\n"
        "LYRICS:\n[Verse]\nCamino solo\n[Chorus]\n(soft, breathy vocals)\nArdiendo\n"
        "ANALYSIS:\nAnálisis detallado\n"
        "BRIEF:\nPublicación social"
    )

    def test_returns_parsed_dict(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat(self.RAW_RESPONSE)):
            result = svc._translate_one("Burning Star", SAMPLE_LYRICS, "analysis", "brief", "es")
        self.assertEqual(result["language"], "es")
        self.assertEqual(result["title"], "Estrella en llamas")

    def test_prompt_preserves_tags_unchanged(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat(self.RAW_RESPONSE)
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._translate_one("Burning Star", SAMPLE_LYRICS, "analysis", "brief", "es")
        prompt = mock.chat.call_args[0][0]
        self.assertIn("[Chorus]", prompt)
        self.assertIn("(soft, breathy vocals)", prompt)

    def test_returns_empty_fields_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = RuntimeError("timeout")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._translate_one("T", SAMPLE_LYRICS, "a", "b", "de")
        self.assertEqual(
            result,
            {
                "language": "de",
                "title": "",
                "lyrics": "",
                "analysis": "",
                "brief": "",
            },
        )

    def test_fresh_chat_per_call(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(svc, "_create_chat", return_value=_mock_chat(self.RAW_RESPONSE)) as mock_factory:
            svc._translate_one("T", SAMPLE_LYRICS, "a", "b", "es")
            svc._translate_one("T", SAMPLE_LYRICS, "a", "b", "de")
        self.assertEqual(mock_factory.call_count, 2)


class TestProcess(unittest.TestCase):
    def _make_svc(self, languages=None):
        return LyricsTranslationService(backend="ollama", languages=languages or ["es", "de"])

    def _lang_entry(self, lang):
        return {"language": lang, "title": "T", "lyrics": "L", "analysis": "A", "brief": "B"}

    def test_returns_all_top_level_keys(self):
        svc = self._make_svc(["es", "de"])
        with (
            patch.object(svc, "_generate_title", return_value="Burning Star"),
            patch.object(svc, "_generate_analysis", return_value="Deep analysis."),
            patch.object(svc, "_generate_social_post", return_value="omg this slaps"),
            patch.object(svc, "_translate_one", side_effect=lambda _, __, ___, ____, lang: self._lang_entry(lang)),
        ):
            result = svc.process(SAMPLE_LYRICS)
        self.assertEqual(set(result.keys()), {"title", "lyrics", "analysis", "brief", "translations"})

    def test_lyrics_passed_through_unchanged(self):
        svc = self._make_svc(["es"])
        with (
            patch.object(svc, "_generate_title", return_value="T"),
            patch.object(svc, "_generate_analysis", return_value="A"),
            patch.object(svc, "_generate_social_post", return_value="B"),
            patch.object(svc, "_translate_one", return_value=self._lang_entry("es")),
        ):
            result = svc.process(SAMPLE_LYRICS)
        self.assertEqual(result["lyrics"], SAMPLE_LYRICS)

    def test_one_translation_entry_per_language(self):
        svc = self._make_svc(["es", "pt-BR", "de"])
        with (
            patch.object(svc, "_generate_title", return_value="T"),
            patch.object(svc, "_generate_analysis", return_value="A"),
            patch.object(svc, "_generate_social_post", return_value="B"),
            patch.object(svc, "_translate_one", side_effect=lambda _, __, ___, ____, lang: self._lang_entry(lang)),
        ):
            result = svc.process(SAMPLE_LYRICS)
        self.assertEqual(len(result["translations"]), 3)
        self.assertEqual([t["language"] for t in result["translations"]], ["es", "pt-BR", "de"])

    def test_failed_title_does_not_abort_remaining_fields(self):
        svc = self._make_svc(["es"])
        with (
            patch.object(svc, "_generate_title", return_value=""),
            patch.object(svc, "_generate_analysis", return_value="Real analysis."),
            patch.object(svc, "_generate_social_post", return_value="post"),
            patch.object(svc, "_translate_one", return_value=self._lang_entry("es")),
        ):
            result = svc.process(SAMPLE_LYRICS)
        self.assertEqual(result["title"], "")
        self.assertEqual(result["analysis"], "Real analysis.")

    def test_failed_language_does_not_abort_other_languages(self):
        svc = self._make_svc(["es", "pt-BR", "de"])
        failed = {"language": "pt-BR", "title": "", "lyrics": "", "analysis": "", "brief": ""}

        def fake_translate(title, lyrics, analysis, brief, lang):
            if lang == "pt-BR":
                return failed
            return self._lang_entry(lang)

        with (
            patch.object(svc, "_generate_title", return_value="T"),
            patch.object(svc, "_generate_analysis", return_value="A"),
            patch.object(svc, "_generate_social_post", return_value="B"),
            patch.object(svc, "_translate_one", side_effect=fake_translate),
        ):
            result = svc.process(SAMPLE_LYRICS)

        self.assertEqual(len(result["translations"]), 3)
        pt_br = next(t for t in result["translations"] if t["language"] == "pt-BR")
        self.assertEqual(pt_br["title"], "")
        es = next(t for t in result["translations"] if t["language"] == "es")
        self.assertEqual(es["title"], "T")


if __name__ == "__main__":
    unittest.main()

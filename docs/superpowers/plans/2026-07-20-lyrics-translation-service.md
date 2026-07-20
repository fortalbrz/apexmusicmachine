# LyricsTranslationService Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `LyricsTranslationService` — a single-class service that takes raw song lyrics and returns a dict containing an English title, two-paragraph analysis, Gen Z social post, and per-language translations of all four fields.

**Architecture:** One public method (`process()`) drives four private helpers sequentially; each helper instantiates a fresh `OllamaChat` or `ClaudeChat` via `_create_chat()` so failures are isolated to individual fields. Translation runs one LLM call per target language; responses are parsed from a labeled-block format by the module-level `_parse_translation()` helper.

**Tech Stack:** Python 3.12+, `apexmusic.llm.chat` (ClaudeChat / OllamaChat), `unittest.mock` for tests, `uv run pytest` as test runner.

## Global Constraints

- Python 3.12+ syntax (`str | None` union, `match` statements allowed).
- Google-style docstrings on all public and private methods.
- Logging: lazy `%`-style only — `logger.exception("msg %s", arg)`, never f-strings in log calls.
- Error handling: `try/except Exception` → log + return sentinel (`""` or empty dict); never raise from LLM calls (AGENTS.md §4).
- Package management: `uv add pkg` only; never bare `pip install`.
- Run all commands with `uv run` prefix (e.g. `uv run pytest`).
- CI fix order: `uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest -x`.

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `src/apexmusic/processing/translation.py` | Create | `LyricsTranslationService` class + `_parse_translation()` module helper |
| `tests/processing/__init__.py` | Create | Empty — makes `tests/processing/` a package for pytest discovery |
| `tests/processing/test_translation.py` | Create | Unit tests (all LLM calls mocked; no live network) |

---

### Task 1: Constructor, `_create_chat()`, and test scaffolding

**Files:**
- Create: `src/apexmusic/processing/translation.py`
- Create: `tests/processing/__init__.py`
- Create: `tests/processing/test_translation.py`

**Interfaces:**
- Produces:
  - `LyricsTranslationService.__init__(backend: str | None, model: str | None, languages: list[str] | None)`
  - `LyricsTranslationService._create_chat() -> AbstractChat`
  - `LyricsTranslationService._backend: str`, `._model: str | None`, `.languages: list[str]`

- [ ] **Step 1: Create `tests/processing/__init__.py`**

Create an empty file at `tests/processing/__init__.py` (no content needed — it exists only for pytest package discovery).

- [ ] **Step 2: Create the test file**

`tests/processing/test_translation.py`:

```python
"""Tests for LyricsTranslationService."""
from unittest.mock import MagicMock, patch

import pytest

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
        with patch("apexmusic.processing.translation.OllamaChat") as MockOllama:
            svc._create_chat()
            MockOllama.assert_called_once()

    def test_creates_claude_chat(self):
        svc = LyricsTranslationService(backend="claude")
        with patch("apexmusic.processing.translation.ClaudeChat") as MockClaude:
            svc._create_chat()
            MockClaude.assert_called_once()
```

- [ ] **Step 3: Run tests to verify they fail**

```
uv run pytest tests/processing/test_translation.py -v
```

Expected: `ModuleNotFoundError` or `ImportError` — the module does not exist yet.

- [ ] **Step 4: Create `src/apexmusic/processing/translation.py`**

```python
"""Lyrics metadata and translation service using Ollama or Claude LLM backends."""

import logging
import os
import re

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL
from apexmusic.llm.chat import AbstractChat

logger = logging.getLogger(__name__)

_DEFAULT_LANGUAGES = ["es", "pt-BR", "de"]

_TITLE_PROMPT = """\
Given the following song lyrics, create one impactful song title of five words or fewer.
Prefer a phrase drawn from or inspired by the chorus.
Output the title only — no explanation, no punctuation beyond the title itself.

LYRICS:
{lyrics}"""

_ANALYSIS_PROMPT = """\
You are a professional music critic writing for an industry briefing.
Analyze the following song lyrics (titled "{title}") in exactly two paragraphs (no headers).
Cover: musicality and sonic texture, lyrical craft and imagery, central themes,
and psychological subtext or emotional arc. Be specific; avoid generic praise.

LYRICS:
{lyrics}"""

_SOCIAL_PROMPT = """\
Write a social media post announcing the music video release for the song titled "{title}".
Use Gen Z internet culture style — fun, creative, current slang, high energy.
One post only. No hashtag lists at the end.

LYRICS:
{lyrics}"""

_TRANSLATION_PROMPT = """\
Translate the four labeled fields below into {language}.
Rules:
- Use natural, colloquial language; adapt idioms and slang to the target culture.
- For the LYRICS field: prioritize flow and rhythm so the lyrics can be sung to
  the original melody. Match line lengths where possible.
- CRITICAL: Keep ALL text inside parentheses (...) or brackets [...] completely
  unchanged. These are production tags and must not be translated or altered.
- For BRIEF: keep the Gen Z energy and style alive in the target language.

Return your answer using exactly this format (preserve the labels):
TITLE:
<translated title>
LYRICS:
<translated lyrics>
ANALYSIS:
<translated analysis>
BRIEF:
<translated social post>

--- SOURCE ---
TITLE:
{title}
LYRICS:
{lyrics}
ANALYSIS:
{analysis}
BRIEF:
{brief}"""


class LyricsTranslationService:
    """Generate title, analysis, social post, and translations for song lyrics.

    Uses Ollama or Claude as the LLM backend. Each processing step runs in
    an isolated chat session so failures are contained to individual fields.

    Args:
        backend: LLM backend — ``"ollama"`` (default) or ``"claude"``.
            Falls back to the ``LLM_BACKEND`` environment variable.
        model: Model name override. Falls back to ``OLLAMA_MODEL`` / ``CLAUDE_MODEL``
            environment variables per backend.
        languages: Target translation languages. Defaults to ``["es", "pt-BR", "de"]``.
    """

    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
        languages: list[str] | None = None,
    ) -> None:
        self._backend = backend or os.environ.get("LLM_BACKEND", "ollama")
        self._model = model
        self.languages = languages if languages is not None else list(_DEFAULT_LANGUAGES)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, lyrics: str) -> dict:
        """Generate title, analysis, social post, and translations for *lyrics*.

        Args:
            lyrics: Raw song lyrics string.

        Returns:
            Dict with keys ``title``, ``lyrics``, ``analysis``, ``brief``,
            and ``translations`` (list of per-language dicts, one per language).
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_chat(self) -> AbstractChat:
        """Instantiate a fresh LLM client for the configured backend.

        Returns:
            A new ``ClaudeChat`` or ``OllamaChat`` instance.
        """
        if self._backend == "claude":
            from apexmusic.llm.chat import ClaudeChat

            model = self._model or os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
            return ClaudeChat(model=model)
        from apexmusic.llm.chat import OllamaChat

        model = self._model or os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        return OllamaChat(model=model)

    def _generate_title(self, lyrics: str) -> str:
        raise NotImplementedError

    def _generate_analysis(self, lyrics: str, title: str) -> str:
        raise NotImplementedError

    def _generate_social_post(self, lyrics: str, title: str) -> str:
        raise NotImplementedError

    def _translate_one(
        self, title: str, lyrics: str, analysis: str, brief: str, language: str
    ) -> dict:
        raise NotImplementedError
```

- [ ] **Step 5: Run tests to verify constructor and `_create_chat` tests pass**

```
uv run pytest tests/processing/test_translation.py::TestConstructor tests/processing/test_translation.py::TestCreateChat -v
```

Expected: all 6 tests pass.

- [ ] **Step 6: Run linting**

```
uv run ruff format . && uv run ruff check . --fix
```

Expected: no errors.

- [ ] **Step 7: Commit**

```bash
git add src/apexmusic/processing/translation.py tests/processing/__init__.py tests/processing/test_translation.py
git commit -m "feat: scaffold LyricsTranslationService with constructor and _create_chat"
```

---

### Task 2: `_generate_title()`

**Files:**
- Modify: `src/apexmusic/processing/translation.py` — replace `_generate_title` stub
- Modify: `tests/processing/test_translation.py` — append `TestGenerateTitle`

**Interfaces:**
- Consumes: `LyricsTranslationService._create_chat()` (Task 1), `_TITLE_PROMPT` module constant.
- Produces: `LyricsTranslationService._generate_title(lyrics: str) -> str`

- [ ] **Step 1: Append tests to `tests/processing/test_translation.py`**

```python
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
        assert result == ""
```

- [ ] **Step 2: Run tests to verify they fail**

```
uv run pytest tests/processing/test_translation.py::TestGenerateTitle -v
```

Expected: `NotImplementedError` for all three tests.

- [ ] **Step 3: Replace the `_generate_title` stub in `translation.py`**

```python
    def _generate_title(self, lyrics: str) -> str:
        """Ask the LLM for an impactful song title drawn from *lyrics*.

        Args:
            lyrics: Raw song lyrics.

        Returns:
            Title string, or ``""`` on LLM error.
        """
        prompt = _TITLE_PROMPT.format(lyrics=lyrics)
        try:
            return self._create_chat().chat(prompt).strip()
        except Exception:
            logger.exception("Title generation failed")
            return ""
```

- [ ] **Step 4: Run tests to verify they pass**

```
uv run pytest tests/processing/test_translation.py::TestGenerateTitle -v
```

Expected: all 3 tests pass.

- [ ] **Step 5: Run linting**

```
uv run ruff format . && uv run ruff check . --fix
```

- [ ] **Step 6: Commit**

```bash
git add src/apexmusic/processing/translation.py tests/processing/test_translation.py
git commit -m "feat: implement _generate_title in LyricsTranslationService"
```

---

### Task 3: `_generate_analysis()`

**Files:**
- Modify: `src/apexmusic/processing/translation.py` — replace `_generate_analysis` stub
- Modify: `tests/processing/test_translation.py` — append `TestGenerateAnalysis`

**Interfaces:**
- Consumes: `LyricsTranslationService._create_chat()` (Task 1), `_ANALYSIS_PROMPT`.
- Produces: `LyricsTranslationService._generate_analysis(lyrics: str, title: str) -> str`

Note: the spec class diagram omits `title` from this signature, but the analysis prompt template requires `{title}`. The method takes both `lyrics` and `title`; `process()` in Task 6 passes them as `_generate_analysis(lyrics, title)`.

- [ ] **Step 1: Append tests to `tests/processing/test_translation.py`**

```python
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
        assert result == ""
```

- [ ] **Step 2: Run tests to verify they fail**

```
uv run pytest tests/processing/test_translation.py::TestGenerateAnalysis -v
```

Expected: `NotImplementedError`.

- [ ] **Step 3: Replace the `_generate_analysis` stub in `translation.py`**

```python
    def _generate_analysis(self, lyrics: str, title: str) -> str:
        """Generate a two-paragraph professional analysis of *lyrics*.

        Args:
            lyrics: Raw song lyrics.
            title: Song title for framing the analysis prompt.

        Returns:
            Analysis string, or ``""`` on LLM error.
        """
        prompt = _ANALYSIS_PROMPT.format(lyrics=lyrics, title=title)
        try:
            return self._create_chat().chat(prompt).strip()
        except Exception:
            logger.exception("Analysis generation failed")
            return ""
```

- [ ] **Step 4: Run tests to verify they pass**

```
uv run pytest tests/processing/test_translation.py::TestGenerateAnalysis -v
```

Expected: all 3 tests pass.

- [ ] **Step 5: Run linting**

```
uv run ruff format . && uv run ruff check . --fix
```

- [ ] **Step 6: Commit**

```bash
git add src/apexmusic/processing/translation.py tests/processing/test_translation.py
git commit -m "feat: implement _generate_analysis in LyricsTranslationService"
```

---

### Task 4: `_generate_social_post()`

**Files:**
- Modify: `src/apexmusic/processing/translation.py` — replace `_generate_social_post` stub
- Modify: `tests/processing/test_translation.py` — append `TestGenerateSocialPost`

**Interfaces:**
- Consumes: `LyricsTranslationService._create_chat()` (Task 1), `_SOCIAL_PROMPT`.
- Produces: `LyricsTranslationService._generate_social_post(lyrics: str, title: str) -> str`

- [ ] **Step 1: Append tests to `tests/processing/test_translation.py`**

```python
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
        assert result == ""
```

- [ ] **Step 2: Run tests to verify they fail**

```
uv run pytest tests/processing/test_translation.py::TestGenerateSocialPost -v
```

Expected: `NotImplementedError`.

- [ ] **Step 3: Replace the `_generate_social_post` stub in `translation.py`**

```python
    def _generate_social_post(self, lyrics: str, title: str) -> str:
        """Write a Gen Z-style social media post for the music video release.

        Args:
            lyrics: Raw song lyrics.
            title: Song title used in the post.

        Returns:
            Social media post string, or ``""`` on LLM error.
        """
        prompt = _SOCIAL_PROMPT.format(lyrics=lyrics, title=title)
        try:
            return self._create_chat().chat(prompt).strip()
        except Exception:
            logger.exception("Social post generation failed")
            return ""
```

- [ ] **Step 4: Run tests to verify they pass**

```
uv run pytest tests/processing/test_translation.py::TestGenerateSocialPost -v
```

Expected: all 3 tests pass.

- [ ] **Step 5: Run linting**

```
uv run ruff format . && uv run ruff check . --fix
```

- [ ] **Step 6: Commit**

```bash
git add src/apexmusic/processing/translation.py tests/processing/test_translation.py
git commit -m "feat: implement _generate_social_post in LyricsTranslationService"
```

---

### Task 5: `_parse_translation()` and `_translate_one()`

**Files:**
- Modify: `src/apexmusic/processing/translation.py` — add module-level `_parse_translation`, replace `_translate_one` stub
- Modify: `tests/processing/test_translation.py` — update import, append `TestParseTranslation` and `TestTranslateOne`

**Interfaces:**
- Consumes: `LyricsTranslationService._create_chat()` (Task 1), `_TRANSLATION_PROMPT`.
- Produces:
  - `_parse_translation(raw: str, language: str) -> dict` — module-level, also imported in tests
  - `LyricsTranslationService._translate_one(title: str, lyrics: str, analysis: str, brief: str, language: str) -> dict`
  - Return dict always has keys: `language`, `title`, `lyrics`, `analysis`, `brief` (all `str`).

- [ ] **Step 1: Update the import line at the top of `tests/processing/test_translation.py`**

Change:

```python
from apexmusic.processing.translation import LyricsTranslationService
```

To:

```python
from apexmusic.processing.translation import LyricsTranslationService, _parse_translation
```

- [ ] **Step 2: Append tests to `tests/processing/test_translation.py`**

```python
class TestParseTranslation:
    def test_all_fields_present(self):
        raw = (
            "TITLE:\nEl título\n"
            "LYRICS:\nLetra aquí\n"
            "ANALYSIS:\nAnálisis\n"
            "BRIEF:\nPublicación"
        )
        result = _parse_translation(raw, "es")
        assert result["language"] == "es"
        assert result["title"] == "El título"
        assert result["lyrics"] == "Letra aquí"
        assert result["analysis"] == "Análisis"
        assert result["brief"] == "Publicación"

    def test_missing_label_returns_empty_string(self):
        raw = "TITLE:\nEl título\nLYRICS:\nLetra"
        result = _parse_translation(raw, "es")
        assert result["analysis"] == ""
        assert result["brief"] == ""

    def test_preserves_multiline_lyrics(self):
        raw = (
            "TITLE:\nT\n"
            "LYRICS:\nLine one\nLine two\n[Chorus]\n"
            "ANALYSIS:\nA\n"
            "BRIEF:\nB"
        )
        result = _parse_translation(raw, "de")
        assert result["lyrics"] == "Line one\nLine two\n[Chorus]"


class TestTranslateOne:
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
        assert result["language"] == "es"
        assert result["title"] == "Estrella en llamas"

    def test_prompt_preserves_tags_unchanged(self):
        svc = LyricsTranslationService(backend="ollama")
        mock = _mock_chat(self.RAW_RESPONSE)
        with patch.object(svc, "_create_chat", return_value=mock):
            svc._translate_one("Burning Star", SAMPLE_LYRICS, "analysis", "brief", "es")
        prompt = mock.chat.call_args[0][0]
        assert "[Chorus]" in prompt
        assert "(soft, breathy vocals)" in prompt

    def test_returns_empty_fields_on_llm_error(self):
        svc = LyricsTranslationService(backend="ollama")
        broken = MagicMock()
        broken.chat.side_effect = RuntimeError("timeout")
        with patch.object(svc, "_create_chat", return_value=broken):
            result = svc._translate_one("T", SAMPLE_LYRICS, "a", "b", "de")
        assert result == {
            "language": "de",
            "title": "",
            "lyrics": "",
            "analysis": "",
            "brief": "",
        }

    def test_fresh_chat_per_call(self):
        svc = LyricsTranslationService(backend="ollama")
        with patch.object(
            svc, "_create_chat", return_value=_mock_chat(self.RAW_RESPONSE)
        ) as mock_factory:
            svc._translate_one("T", SAMPLE_LYRICS, "a", "b", "es")
            svc._translate_one("T", SAMPLE_LYRICS, "a", "b", "de")
        assert mock_factory.call_count == 2
```

- [ ] **Step 3: Run tests to verify they fail**

```
uv run pytest tests/processing/test_translation.py::TestParseTranslation tests/processing/test_translation.py::TestTranslateOne -v
```

Expected: `ImportError` for `_parse_translation`; `NotImplementedError` for `_translate_one`.

- [ ] **Step 4: Add `_parse_translation` to `translation.py` (before the class definition)**

```python
def _parse_translation(raw: str, language: str) -> dict:
    """Extract labeled fields from the LLM translation response.

    Uses a regex to locate ``TITLE:``, ``LYRICS:``, ``ANALYSIS:``, and ``BRIEF:``
    labels that occupy their own line, then slices the text between consecutive
    matches. Missing labels produce an empty string for that field.

    Args:
        raw: Raw LLM response text.
        language: Language tag passed through to the result dict.

    Returns:
        Dict with keys ``language``, ``title``, ``lyrics``, ``analysis``, ``brief``.
    """
    labels = ["TITLE", "LYRICS", "ANALYSIS", "BRIEF"]
    keys = ["title", "lyrics", "analysis", "brief"]
    result: dict[str, str] = {
        "language": language,
        "title": "",
        "lyrics": "",
        "analysis": "",
        "brief": "",
    }
    pattern = re.compile(r"^(" + "|".join(labels) + r"):\s*$", re.MULTILINE)
    matches = list(pattern.finditer(raw))
    for i, match in enumerate(matches):
        label = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        key = keys[labels.index(label)]
        result[key] = raw[start:end].strip()
    return result
```

- [ ] **Step 5: Replace the `_translate_one` stub in `translation.py`**

```python
    def _translate_one(
        self, title: str, lyrics: str, analysis: str, brief: str, language: str
    ) -> dict:
        """Translate all four content fields into *language*.

        Args:
            title: English song title.
            lyrics: English song lyrics; tags in ``(...)`` and ``[...]`` are preserved.
            analysis: English analysis text.
            brief: English social media post.
            language: BCP-47 tag or description, e.g. ``"pt-BR"``.

        Returns:
            Dict with keys ``language``, ``title``, ``lyrics``, ``analysis``, ``brief``.
            All content fields are ``""`` on LLM error.
        """
        prompt = _TRANSLATION_PROMPT.format(
            language=language,
            title=title,
            lyrics=lyrics,
            analysis=analysis,
            brief=brief,
        )
        empty: dict[str, str] = {
            "language": language,
            "title": "",
            "lyrics": "",
            "analysis": "",
            "brief": "",
        }
        try:
            raw = self._create_chat().chat(prompt, max_tokens=4096)
        except Exception:
            logger.exception("Translation failed for language %s", language)
            return empty
        return {**empty, **_parse_translation(raw, language)}
```

- [ ] **Step 6: Run tests to verify they pass**

```
uv run pytest tests/processing/test_translation.py::TestParseTranslation tests/processing/test_translation.py::TestTranslateOne -v
```

Expected: all 7 tests pass.

- [ ] **Step 7: Run linting**

```
uv run ruff format . && uv run ruff check . --fix
```

- [ ] **Step 8: Commit**

```bash
git add src/apexmusic/processing/translation.py tests/processing/test_translation.py
git commit -m "feat: implement _parse_translation and _translate_one"
```

---

### Task 6: `process()` — integration

**Files:**
- Modify: `src/apexmusic/processing/translation.py` — replace `process` stub
- Modify: `tests/processing/test_translation.py` — append `TestProcess`

**Interfaces:**
- Consumes: `_generate_title(lyrics)`, `_generate_analysis(lyrics, title)`, `_generate_social_post(lyrics, title)`, `_translate_one(title, lyrics, analysis, brief, language)` — all from prior tasks.
- Produces: `LyricsTranslationService.process(lyrics: str) -> dict`

The returned dict always has keys `title`, `lyrics`, `analysis`, `brief`, `translations`. `translations` is a list with one dict per language (each with keys `language`, `title`, `lyrics`, `analysis`, `brief`).

- [ ] **Step 1: Append tests to `tests/processing/test_translation.py`**

```python
class TestProcess:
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
            patch.object(svc, "_translate_one", side_effect=lambda t, l, a, b, lang: self._lang_entry(lang)),
        ):
            result = svc.process(SAMPLE_LYRICS)
        assert set(result.keys()) == {"title", "lyrics", "analysis", "brief", "translations"}

    def test_lyrics_passed_through_unchanged(self):
        svc = self._make_svc(["es"])
        with (
            patch.object(svc, "_generate_title", return_value="T"),
            patch.object(svc, "_generate_analysis", return_value="A"),
            patch.object(svc, "_generate_social_post", return_value="B"),
            patch.object(svc, "_translate_one", return_value=self._lang_entry("es")),
        ):
            result = svc.process(SAMPLE_LYRICS)
        assert result["lyrics"] == SAMPLE_LYRICS

    def test_one_translation_entry_per_language(self):
        svc = self._make_svc(["es", "pt-BR", "de"])
        with (
            patch.object(svc, "_generate_title", return_value="T"),
            patch.object(svc, "_generate_analysis", return_value="A"),
            patch.object(svc, "_generate_social_post", return_value="B"),
            patch.object(svc, "_translate_one", side_effect=lambda t, l, a, b, lang: self._lang_entry(lang)),
        ):
            result = svc.process(SAMPLE_LYRICS)
        assert len(result["translations"]) == 3
        assert [t["language"] for t in result["translations"]] == ["es", "pt-BR", "de"]

    def test_failed_title_does_not_abort_remaining_fields(self):
        svc = self._make_svc(["es"])
        with (
            patch.object(svc, "_generate_title", return_value=""),
            patch.object(svc, "_generate_analysis", return_value="Real analysis."),
            patch.object(svc, "_generate_social_post", return_value="post"),
            patch.object(svc, "_translate_one", return_value=self._lang_entry("es")),
        ):
            result = svc.process(SAMPLE_LYRICS)
        assert result["title"] == ""
        assert result["analysis"] == "Real analysis."
```

- [ ] **Step 2: Run tests to verify they fail**

```
uv run pytest tests/processing/test_translation.py::TestProcess -v
```

Expected: `NotImplementedError`.

- [ ] **Step 3: Replace the `process` stub in `translation.py`**

```python
    def process(self, lyrics: str) -> dict:
        """Generate title, analysis, social post, and translations for *lyrics*.

        Args:
            lyrics: Raw song lyrics string.

        Returns:
            Dict with keys ``title``, ``lyrics``, ``analysis``, ``brief``,
            and ``translations`` (list of per-language dicts, one per language).
        """
        title = self._generate_title(lyrics)
        analysis = self._generate_analysis(lyrics, title)
        brief = self._generate_social_post(lyrics, title)
        translations = [
            self._translate_one(title, lyrics, analysis, brief, lang)
            for lang in self.languages
        ]
        return {
            "title": title,
            "lyrics": lyrics,
            "analysis": analysis,
            "brief": brief,
            "translations": translations,
        }
```

- [ ] **Step 4: Run the full translation test suite**

```
uv run pytest tests/processing/test_translation.py -v
```

Expected: all tests pass; no `NotImplementedError` stubs remain.

- [ ] **Step 5: Run linting and type check**

```
uv run ruff format . && uv run ruff check . --fix && uv run pyrefly check
```

Expected: no errors.

- [ ] **Step 6: Run the full project test suite**

```
uv run pytest -x
```

Expected: all tests pass, coverage gate met.

- [ ] **Step 7: Commit**

```bash
git add src/apexmusic/processing/translation.py tests/processing/test_translation.py
git commit -m "feat: implement process() — complete LyricsTranslationService"
```

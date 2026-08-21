# Design: LyricsTranslationService

**Date:** 2026-07-20
**File:** `src/apexmusic/processing/translation.py`

---

## Overview

A new service class that accepts raw song lyrics and produces an enriched package: an original English title, a professional analysis, a Gen Z social media post, and multilingual translations of all four fields. It follows the same LLM-backend pattern as `LyricInferenceEngine` — selectable between Ollama and Claude via a constructor argument.

---

## Architecture

### Class: `LyricsTranslationService`

```python
class LyricsTranslationService:
    def __init__(
        self,
        backend: str = "ollama",
        model: str | None = None,
        languages: list[str] | None = None,
    ) -> None: ...

    def process(self, lyrics: str) -> dict: ...

    # Private helpers
    def _create_chat(self) -> AbstractChat: ...
    def _generate_title(self, lyrics: str) -> str: ...
    def _generate_analysis(self, lyrics: str) -> str: ...
    def _generate_social_post(self, lyrics: str, title: str) -> str: ...
    def _translate_one(
        self, title: str, lyrics: str, analysis: str, brief: str, language: str
    ) -> dict: ...
```

**Constructor arguments:**

| Arg | Type | Default | Description |
|---|---|---|---|
| `backend` | `str` | `"ollama"` | LLM backend: `"ollama"` or `"claude"`. Also reads `LLM_BACKEND` env var as fallback. |
| `model` | `str \| None` | `None` | Model override. Falls back to `OLLAMA_MODEL` / `CLAUDE_MODEL` env vars per backend. |
| `languages` | `list[str] \| None` | `None` | Target languages. Defaults to `["es", "pt-BR", "de"]`. |

---

## Data Flow

`process(lyrics: str) -> dict` executes four steps sequentially:

1. `_generate_title(lyrics)` → `title: str`
2. `_generate_analysis(lyrics)` → `analysis: str`
3. `_generate_social_post(lyrics, title)` → `brief: str`
4. For each language in `self.languages`:
   `_translate_one(title, lyrics, analysis, brief, language)` → per-language dict

Each helper creates a **fresh chat instance** via `_create_chat()` — identical to the pattern in `LyricInferenceEngine.generate()`. This keeps steps stateless and independently isolated.

### Output structure

```python
{
    "title": str,        # original English title
    "lyrics": str,       # original lyrics (input, passed through unchanged)
    "analysis": str,     # original English analysis
    "brief": str,        # original English social media post
    "translations": [
        {
            "language": "es",
            "title": str,
            "lyrics": str,
            "analysis": str,
            "brief": str,
        },
        # one entry per language
    ]
}
```

---

## Prompts

All steps use `chat.chat()` (non-streaming) since each output is needed in full before the next step begins.

### Title generation

```
Given the following song lyrics, create one impactful song title of five words or fewer.
Prefer a phrase drawn from or inspired by the chorus.
Output the title only — no explanation, no punctuation beyond the title itself.

LYRICS:
{lyrics}
```

### Analysis

```
You are a professional music critic writing for an industry briefing.
Analyze the following song lyrics (titled "{title}") in exactly two paragraphs (no headers).
Cover: musicality and sonic texture, lyrical craft and imagery, central themes,
and psychological subtext or emotional arc. Be specific; avoid generic praise.

LYRICS:
{lyrics}
```

### Social media post

```
Write a social media post announcing the music video release for the song titled "{title}".
Use Gen Z internet culture style — fun, creative, current slang, high energy.
One post only. No hashtag lists at the end.

LYRICS:
{lyrics}
```

### Translation (one call per language)

```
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
{brief}
```

The response is parsed by splitting on the `TITLE:` / `LYRICS:` / `ANALYSIS:` / `BRIEF:` labels. If a label is missing, that field is `""`.

---

## Error Handling

Follows AGENTS.md §4 (non-stop batch):

- Every `_*` helper wraps its LLM call in `try/except Exception`.
- On failure: log with `logger.exception(...)` (lazy `%`-style per ruff), return `""`.
- `process()` never raises; a failed step yields an empty string for that field.
- A failed language translation produces a dict with empty fields but is still included in `translations` so callers can detect the gap.

---

## Testing

**File:** `tests/processing/test_translation.py`

Test cases:

| Case | What is asserted |
|---|---|
| Happy path | `process()` returns dict with all required top-level keys and one entry per language in `translations`. |
| Correct language tags | Each `translations[i]["language"]` matches the configured language list. |
| LLM failure on title | `title` is `""`, remaining fields (analysis, brief, translations) still produced. |
| LLM failure on one language | That language entry has empty fields; other languages are unaffected. |
| Tag preservation (prompt) | The translation prompt sent to the mock contains the literal string unchanged (e.g. `[Chorus]`, `(soft, breathy vocals)`). |
| Custom languages | Passing `languages=["fr", "ja"]` produces exactly two translation entries. |

All tests mock `ClaudeChat` / `OllamaChat` — no live LLM calls in CI.

---

## File locations

| File | Purpose |
|---|---|
| `src/apexmusic/processing/translation.py` | New service class |
| `tests/processing/test_translation.py` | Unit tests |

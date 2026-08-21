"""Lyrics metadata and translation service using Ollama or Claude LLM backends."""

import logging
import os
import re

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL
from apexmusic.llm.chat import AbstractChat, ClaudeChat, OllamaChat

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
        self._model = model or (DEFAULT_CLAUDE_MODEL if self._backend == 'claude' 
            else DEFAULT_OLLAMA_MODEL)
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
        title = self._generate_title(lyrics)
        analysis = self._generate_analysis(lyrics, title)
        brief = self._generate_social_post(lyrics, title)
        translations = [self._translate_one(title, lyrics, analysis, brief, lang) for lang in self.languages]
        return {
            "title": title,
            "lyrics": lyrics,
            "analysis": analysis,
            "brief": brief,
            "translations": translations,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_chat(self) -> AbstractChat:
        """Instantiate a fresh LLM client for the configured backend.

        Returns:
            A new ``ClaudeChat`` or ``OllamaChat`` instance.
        """
        if self._backend == "claude":
            model = self._model or os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
            return ClaudeChat(model=model)
        model = self._model or os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        return OllamaChat(model=model)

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

    def _translate_one(self, title: str, lyrics: str, analysis: str, brief: str, language: str) -> dict:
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

"""Lyrics metadata and translation service on top of any ``pyllmrouter`` LLM provider."""

import logging
import re

from apexmusic.llm.chat import AbstractChat, create_llm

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


_FIELDS = ("title", "lyrics", "analysis", "brief")
# upper case only: a lyric line such as "Title: of my heart" is not a label
_LABEL = re.compile(r"^[ \t#*_]*(TITLE|LYRICS|ANALYSIS|BRIEF)[ \t*_]*:[*_]*[ \t]*", re.MULTILINE)


def _parse_translation(raw: str, language: str) -> dict:
    """Extract labeled fields from the LLM translation response.

    Finds the labels ``TITLE:``, ``LYRICS:``, ``ANALYSIS:`` and ``BRIEF:`` at the start of a line, with or without
    Markdown formatting and with the text on the same or the next line, and slices the text between them. Only the
    first label of each kind counts, in this order. Fields without text stay empty and are logged.

    Args:
        raw: Raw LLM response text.
        language: Language tag passed through to the result dict.

    Returns:
        Dict with keys ``language``, ``title``, ``lyrics``, ``analysis``, ``brief``.
    """
    result: dict[str, str] = {"language": language, **dict.fromkeys(_FIELDS, "")}
    labels: list[tuple[int, re.Match[str]]] = []
    for match in _LABEL.finditer(raw):
        position = _FIELDS.index(match[1].lower())
        if not labels or position > labels[-1][0]:
            labels.append((position, match))
    ends = [match.start() for _, match in labels[1:]] + [len(raw)] * bool(labels)
    for (position, match), end in zip(labels, ends, strict=True):
        result[_FIELDS[position]] = raw[match.end() : end].strip()
    result["title"] = result["title"].strip("*_ ")

    missing = [field for field in _FIELDS if not result[field]]
    if missing:
        logger.warning("The translation into %s has no %s", language, ", ".join(missing))
    return result


class LyricsTranslationService:
    """Generate title, analysis, social post, and translations for song lyrics.

    Uses any ``pyllmrouter`` provider as the LLM backend. Each processing step runs in
    an isolated chat session so failures are contained to individual fields.

    Args:
        backend: LLM provider (``"claude"``, ``"gemini"``, ``"ollama"``, ``"llamacpp"``, ...).
            Falls back to ``LLM_BACKEND`` / ``LLMROUTER_PROVIDER``, then to auto-detection of the
            first available provider.
        model: Model name override. Falls back to the provider's model environment variable
            (``OLLAMA_MODEL``, ``CLAUDE_MODEL``, ...) and then to the application default.
        languages: Target translation languages. Defaults to ``["es", "pt-BR", "de"]``.
    """

    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
        languages: list[str] | None = None,
    ) -> None:
        self._backend = backend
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
            A new chat instance of the configured (or auto-detected) provider.
        """
        return create_llm(self._backend, self._model)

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
            raw = self._create_chat().chat(prompt)
        except Exception:
            logger.exception("Translation failed for language %s", language)
            return empty
        return {**empty, **_parse_translation(raw, language)}

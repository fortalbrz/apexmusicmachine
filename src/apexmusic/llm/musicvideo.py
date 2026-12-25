#!/usr/bin/env python3
"""Apex Music Machine - Music Video Director Service.

_ __ ___   _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

This module provides the MusicVideoDirector class for orchestrating the creation
of music video concepts, scene sequences, and video generation prompts using LLM services.

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

import json
import logging
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from apexmusic.common import parse_duration
from apexmusic.llm.chat import AbstractChat, LLMError

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

DEFAULT_DURATION = timedelta(minutes=4)
DEFAULT_LANGUAGE = "portuguese"

# Lyrics also carry production tags ("[Dolby Surround]", "[End]"), which are not parts of the song.
_SECTION_NAME = re.compile(
    r"\b(intro|verse|chorus|bridge|hook|break|drop|solo|interlude|instrumental|outro|verso|refr[aã]o|ponte)\b",
    re.IGNORECASE,
)


def _as_text(value: object) -> str:
    """Turn any JSON value into text (lists and objects become comma-separated values).

    Args:
        value: Parsed JSON value.

    Returns:
        The text; empty for ``None``.
    """
    if isinstance(value, list | dict):
        return ", ".join(_as_text_list(value))
    return "" if value is None else str(value).strip()


def _as_text_list(value: object) -> list[str]:
    """Turn any JSON value into a list of non-empty texts.

    Args:
        value: Parsed JSON value.

    Returns:
        The items of a list, the values of an object, or the value itself as the only item.
    """
    items = list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) else [value]
    return [text for text in map(_as_text, items) if text]


def _as_text_dict(value: object) -> dict[str, str]:
    """Turn a JSON object into a mapping of texts.

    Args:
        value: Parsed JSON value.

    Returns:
        The non-empty entries; nothing when the value is not an object.
    """
    if not isinstance(value, dict):
        return {}
    return {str(key): text for key, item in value.items() if (text := _as_text(item))}


def _object_like(kind: type) -> Callable[[Any], dict | None]:
    """Build a filter that accepts JSON objects with at least one field of a dataclass.

    Args:
        kind: The dataclass.

    Returns:
        A function for ``MusicVideoDirector._parse_json_response``.
    """
    names = {field.name for field in fields(kind)}
    return lambda value: value if isinstance(value, dict) and names & value.keys() else None


class MusicSection(Enum):
    """Enumeration of music sections found in song lyrics."""

    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre-chorus"
    CHORUS = "chorus"
    BREAK = "break"
    OUTRO = "outro"


@dataclass
class Scene:
    """Represents a single scene in the music video sequence."""

    sequence_number: int
    start_time: float
    end_time: float
    duration: float
    section_type: str
    description: str
    visual_elements: list[str]
    mood: str
    camera_movement: str
    kling_prompt: str | None = None


@dataclass
class MusicAnalysis:
    """Results of music sentiment and structural analysis."""

    overall_sentiment: str
    emotional_arc: str
    dominant_feelings: list[str]
    key_themes: list[str]
    suggested_aesthetics: list[str]
    color_palette: list[str]
    video_title: str
    video_description: str


@dataclass
class VideoConceptPlan:
    """Complete music video concept plan."""

    concept_title: str
    concept_description: str
    visual_style: str
    narrative_arc: str
    key_visual_metaphors: list[str]
    color_scheme: dict[str, str]
    camera_style: str
    overall_mood: str


class MusicVideoDirector:
    """Service class for orchestrating music video creation using LLM capabilities.

    This class analyzes song lyrics, creates video concepts, generates scene sequences,
    and produces detailed prompts for video generation tools like Kling.

    Attributes:
        lyrics: Song lyrics with section annotations
        duration: Total song duration in seconds
        clip_description: General description or creative direction for the video
        chat_service: LLM service instance for analysis and prompt generation
    """

    def __init__(self, llm_service: AbstractChat, artist_name: str = "Apex Music Machine") -> None:
        """Initialize the MusicVideoDirector.

        Args:
            llm_service: Instance of AbstractChat for LLM communication.
            artist_name: Name of the artist for the music video.
        """
        self.chat_service: AbstractChat = llm_service
        self.artist_name: str = artist_name
        self.song_title: str = ""
        self.lyrics: str = ""
        self.prompt: str = ""
        self.duration: timedelta = DEFAULT_DURATION
        self.sections: list[dict] = []
        self.audio_file: str | None = None
        self.clip_description: str = ""
        self.music_analysis: MusicAnalysis | None = None
        self.video_concept: VideoConceptPlan | None = None
        self.scene_sequence: list[Scene] = []
        #: Sequence numbers of the scenes whose prompt was built from the scene fields because the LLM failed.
        self.failed_prompts: list[int] = []
        self.language: str = DEFAULT_LANGUAGE

    def run(self, clip_description: str, **kwargs) -> None:
        """Start the plan of a song, discarding everything known about the previous one.

        The LLM is called later, by :meth:`get_full_plan`, :meth:`save` or the individual steps. Every request
        starts a new conversation, so the history of the chat service is cleared.

        Args:
            clip_description: General description or creative direction for the video.
            **kwargs: song_title, lyrics, duration (``timedelta``, seconds or ``"mm:ss"``), prompt, language and
                audio_file; a value that is missing or ``None`` takes its default. An invalid duration is a
                ``ValueError``.
        """
        song_title: str = kwargs.get("song_title") or "untitled"
        logger.info("Starting music video director for '%s' by %s...", song_title, self.artist_name)

        self.clip_description = clip_description
        self.song_title = song_title
        self.lyrics = kwargs.get("lyrics") or ""
        self.prompt = kwargs.get("prompt") or ""
        self.language = kwargs.get("language") or DEFAULT_LANGUAGE
        audio_file = kwargs.get("audio_file")
        self.audio_file = str(audio_file) if audio_file else None
        duration = kwargs.get("duration")
        if duration is None:
            duration = DEFAULT_DURATION
        seconds = duration.total_seconds() if isinstance(duration, timedelta) else duration
        self.duration = timedelta(seconds=parse_duration(seconds))
        self.music_analysis = None
        self.video_concept = None
        self.scene_sequence = []
        self.failed_prompts = []
        self._parse_sections()

    def _parse_sections(self) -> None:
        """Parse song sections from annotated lyrics, leaving out production tags."""
        self.sections = []
        pattern = r"\[([^\]]+)\]"
        matches = list(re.finditer(pattern, self.lyrics))

        for i, match in enumerate(matches):
            section_name = match.group(1).lower()
            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(self.lyrics)
            section_content = self.lyrics[start_pos:end_pos].strip()

            self.sections.append({"name": section_name, "content": section_content, "match_index": i})

        self.sections = [s for s in self.sections if _SECTION_NAME.search(s["name"])] or self.sections

    def analyze_sentiment(self) -> MusicAnalysis:
        """Analyze the music sentiment, emotional content, and thematic elements.

        Uses the LLM service to perform comprehensive sentiment analysis of the song lyrics.

        Returns:
            MusicAnalysis: Object containing sentiment analysis results.
        """
        logger.info("Analysing sentiment for '%s'...", self.song_title)
        if self.music_analysis is not None:
            return self.music_analysis

        analysis_prompt = f"""Analyze the sentiment, emotional content, and themes of the following song lyrics.

Song Title: {self.song_title}
Song Artist: {self.artist_name}
Song Language: {self.language}

Music Description:
{self.prompt}

Song Lyrics:
{self.lyrics}

General Context/Description:
{self.clip_description}

Please provide a detailed analysis in JSON format with the following structure:
{{
    "overall_sentiment": "A brief overall sentiment (e.g., uplifting, melancholic, energetic)",
    "emotional_arc": "How emotions evolve throughout the song",
    "dominant_feelings": ["List of 3-5 primary emotions"],
    "key_themes": ["List of 3-5 main themes or topics"],
    "suggested_aesthetics": ["List of 3-4 visual aesthetics that would match the mood"],
    "color_palette": ["List of 4-6 colors that capture the emotional essence"],
    "video_title": "A text description for social media using the structure: Genre and keywords related to the mood of the song (e.g., music for studying, lofi hip hop, motivational rock) - Song title - Artist name (Musical genre/Vibe) | Official Video",
    "video_description": "Write a 2 lines compelling video description for YouTube (language for Generation Z on the internet, creative and engaging) that includes the song title, artist name, and a brief description of the video's concept and mood. Include relevant keywords for SEO optimization."
}}

Return ONLY valid JSON, no additional text."""  # noqa: E501

        data = self._ask_json(analysis_prompt, 0.7, _object_like(MusicAnalysis)) or {}
        default_title = f"{self.song_title} - {self.artist_name}"

        self.music_analysis = MusicAnalysis(
            overall_sentiment=_as_text(data.get("overall_sentiment")),
            emotional_arc=_as_text(data.get("emotional_arc")),
            dominant_feelings=_as_text_list(data.get("dominant_feelings")),
            key_themes=_as_text_list(data.get("key_themes")),
            suggested_aesthetics=_as_text_list(data.get("suggested_aesthetics")),
            color_palette=_as_text_list(data.get("color_palette")),
            video_title=_as_text(data.get("video_title")) or default_title,
            video_description=_as_text(data.get("video_description")) or default_title,
        )

        return self.music_analysis

    def define_concept(self) -> VideoConceptPlan:
        """Define the music video concept based on lyrics and analysis.

        Returns:
            VideoConceptPlan: Comprehensive video concept including visual style and narrative.
        """
        logger.info("Defining video concept for '%s'...", self.song_title)
        if self.video_concept is not None:
            return self.video_concept

        analysis = self.analyze_sentiment()

        concept_prompt = f"""Create a compelling music video concept for the following song.

Song Duration: {self.duration.total_seconds()} seconds.
Lyrics with Sections:
{self.lyrics}

Initial Creative Direction:
{self.clip_description}

Analysis Results:
- Overall Sentiment: {analysis.overall_sentiment}
- Emotional Arc: {analysis.emotional_arc}
- Dominant Feelings: {", ".join(analysis.dominant_feelings)}
- Key Themes: {", ".join(analysis.key_themes)}
- Suggested Aesthetics: {", ".join(analysis.suggested_aesthetics)}

Please develop a cohesive music video concept in JSON format:
{{
    "concept_title": "A catchy title for the video concept",
    "concept_description": "A detailed paragraph describing the overall concept",
    "visual_style": "The primary visual style (e.g., cinematic, abstract, documentary)",
    "narrative_arc": "How the narrative/visuals progress through the song",
    "key_visual_metaphors": ["List of 3-4 visual metaphors to use"],
    "color_scheme": {{"primary": "color", "secondary": "color", "accent": "color", "background": "color"}},
    "camera_style": "Description of preferred camera movements and techniques",
    "overall_mood": "The overall atmospheric and emotional mood to maintain"
}}

Return ONLY valid JSON, no additional text."""

        data = self._ask_json(concept_prompt, 0.8, _object_like(VideoConceptPlan)) or {}

        self.video_concept = VideoConceptPlan(
            concept_title=_as_text(data.get("concept_title")) or "Untitled Video",
            concept_description=_as_text(data.get("concept_description")),
            visual_style=_as_text(data.get("visual_style")),
            narrative_arc=_as_text(data.get("narrative_arc")),
            key_visual_metaphors=_as_text_list(data.get("key_visual_metaphors")),
            color_scheme=_as_text_dict(data.get("color_scheme")),
            camera_style=_as_text(data.get("camera_style")),
            overall_mood=_as_text(data.get("overall_mood")),
        )

        return self.video_concept

    def create_scene_sequence(self, max_scene_duration: float = 10.0) -> list[Scene]:
        """Create a sequence of video scenes matching song sections.

        The scenes last the same time and cover the whole song. When the LLM returns fewer scenes than needed,
        each one is cut into equal parts no longer than ``max_scene_duration``.

        Args:
            max_scene_duration: Maximum duration for each scene in seconds (default 10).

        Returns:
            List[Scene]: Sequence of scenes with timing and descriptions.

        Raises:
            LLMError: If the LLM returned no usable scene, twice.
        """
        logger.info("Creating scene sequence for '%s'...", self.song_title)
        if self.scene_sequence:
            return self.scene_sequence

        concept = self.define_concept()
        total = self.duration.total_seconds()
        needed = math.ceil(total / max_scene_duration)

        scene_prompt = (
            f"Create a detailed scene sequence for a music video with total duration of"
            f" {total:g} seconds.\n\n"
            f"Video Concept:\n"
            f"- Title: {concept.concept_title}\n"
            f"- Description: {concept.concept_description}\n"
            f"- Visual Style: {concept.visual_style}\n"
            f"- Narrative Arc: {concept.narrative_arc}\n"
            f"- Key Visual Metaphors: {', '.join(concept.key_visual_metaphors)}\n\n"
            f"Song Structure:\n"
            f"{self._format_song_structure()}\n\n"
            f"Create exactly {needed} scenes: they all last the same time, at most {max_scene_duration:g} seconds,"
            " and together cover the whole song.\n"
            "Create scenes that align with song sections and follow the narrative arc.\n\n"
            "Return a JSON array of scenes:\n"
            "[\n"
            "  {\n"
            '    "sequence_number": 1,\n'
            '    "section_type": "intro",\n'
            '    "description": "Detailed description of what happens in this scene",\n'
            '    "visual_elements": ["element1", "element2", "element3"],\n'
            '    "mood": "The emotional mood of the scene",\n'
            '    "camera_movement": "Specific camera technique (pan, dolly, static, etc.)"\n'
            "  },\n"
            "  ...\n"
            "]\n\n"
            "Return ONLY valid JSON array, no additional text."
        )

        def _usable(value: object) -> list[dict] | None:
            items = value if isinstance(value, list) else [value] if needed == 1 else []
            return [s for s in items if isinstance(s, dict) and _as_text(s.get("description"))] or None

        found = self._ask_json(scene_prompt, 0.75, _usable)
        if not found:
            raise LLMError("the LLM returned no usable scene list for the music video")

        parts = math.ceil(needed / len(found))
        count = parts * len(found)
        for idx in range(count):
            data = found[idx // parts]
            start, end = total * idx / count, total * (idx + 1) / count
            self.scene_sequence.append(
                Scene(
                    sequence_number=idx + 1,
                    start_time=start,
                    end_time=end,
                    duration=end - start,
                    section_type=_as_text(data.get("section_type")),
                    description=_as_text(data.get("description")),
                    visual_elements=_as_text_list(data.get("visual_elements")),
                    mood=_as_text(data.get("mood")),
                    camera_movement=_as_text(data.get("camera_movement")),
                )
            )

        return self.scene_sequence

    def create_video_generator_prompts(self) -> list[Scene]:
        """Generate detailed Kling video generation prompts for each scene.

        Creates comprehensive prompts specifying all aspects of camera work,
        aesthetics, composition, lighting, and visual details for video generation.
        Scenes that already have a prompt are left alone. When the LLM fails on a scene, the failure is logged,
        its number is added to ``failed_prompts`` and the prompt is built from the scene fields.

        Returns:
            List[Scene]: Scenes with populated kling_prompt field.
        """
        logger.info("Generating video generator prompts for '%s'...", self.song_title)
        self.create_scene_sequence()
        concept = self.define_concept()

        system_message = (
            "You are an expert at writing detailed, cinematic prompts for AI video generation"
            " tools like Kling.\n"
            "Your prompts should be highly specific, visual, and include all technical details"
            " needed for high-quality video generation."
        )

        for scene in self.scene_sequence:
            if scene.kling_prompt:
                continue
            primary_color = concept.color_scheme.get("primary", "varies")
            secondary_color = concept.color_scheme.get("secondary", "varies")
            prompt_request = (
                f"Create a detailed Kling video generation prompt for this scene:\n\n"
                f"Scene Number: {scene.sequence_number}\n"
                f"Duration: {scene.duration:.1f} seconds\n"
                f"Section Type: {scene.section_type}\n"
                f"Mood: {scene.mood}\n\n"
                f"Scene Description:\n{scene.description}\n\n"
                f"Visual Elements:\n{', '.join(scene.visual_elements)}\n\n"
                f"Camera Movement:\n{scene.camera_movement}\n\n"
                f"Video Style Guide:\n"
                f"- Overall Style: {concept.visual_style}\n"
                f"- Color Scheme: Primary: {primary_color}, Secondary: {secondary_color}\n"
                f"- Overall Mood: {concept.overall_mood}\n"
                f"- Camera Style: {concept.camera_style}\n\n"
                "Create a comprehensive Kling prompt that includes:\n"
                "1. Scene setting and environment details\n"
                "2. Character/subject positioning and actions\n"
                "3. Specific camera angle and movement (pan, tilt, dolly, etc.)\n"
                "4. Lighting conditions and quality\n"
                "5. Color palette and visual tone\n"
                "6. Visual effects or transitions (if applicable)\n"
                "7. Motion and pace of actions\n"
                "8. Specific aesthetic details (composition, depth of field, etc.)\n\n"
                "The prompt should be vivid, specific, and between 150-300 words."
                " Make it cinematic and visually comprehensive."
            )

            try:
                scene.kling_prompt = self._ask(prompt_request, 0.75, system_message).strip()
                reason = "" if scene.kling_prompt else "the reply is empty"
            except LLMError as exc:
                reason = str(exc) or type(exc).__name__
            if reason:
                logger.error("No prompt for scene %d, using its description: %s", scene.sequence_number, reason)
                self.failed_prompts.append(scene.sequence_number)
                details = (
                    scene.description,
                    ", ".join(scene.visual_elements),
                    scene.camera_movement,
                    scene.mood,
                    concept.visual_style,
                )
                scene.kling_prompt = ". ".join(text.rstrip(".") for text in details if text)

        return self.scene_sequence

    def _ask(self, prompt: str, temperature: float, system_message: str = "") -> str:
        """Send one request in a conversation of its own (each prompt already holds the context it needs).

        Args:
            prompt: The request.
            temperature: Sampling temperature.
            system_message: Optional system prompt.

        Returns:
            The reply.
        """
        self.chat_service.reset_conversation()
        if system_message:
            self.chat_service.set_system_message(system_message)
        return self.chat_service.chat(prompt, temperature=temperature)

    def _ask_json(self, prompt: str, temperature: float, accept: Callable[[Any], Any]) -> Any:
        """Ask for JSON, once more if the reply holds nothing usable.

        Args:
            prompt: The request.
            temperature: Sampling temperature.
            accept: See :meth:`_parse_json_response`.

        Returns:
            The accepted value, or an empty dict.
        """
        for _attempt in range(2):
            reply = self._ask(prompt, temperature)
            data = self._parse_json_response(reply, accept)
            if data:
                return data
            logger.warning("The LLM reply holds no usable JSON: %.300s", reply)
        return {}

    def _format_song_structure(self) -> str:
        """Format song structure from parsed sections."""
        if not self.sections:
            return "No sections detected in lyrics"

        structure = []
        for section in self.sections:
            preview = section["content"][:80].replace("\n", " ")
            structure.append(f"[{section['name'].upper()}] {preview}...")

        return "\n".join(structure)

    def _parse_json_response(self, response: str, accept: Callable[[Any], Any] = lambda value: value) -> Any:
        """Find the first usable JSON value in an LLM reply (inside prose, code fences or a wrapper object).

        Args:
            response: Raw response from LLM.
            accept: Returns what to use of a decoded value, or ``None`` to go on to the next one. By default the
                first object or array is taken.

        Returns:
            The value, or an empty dict when there is none.
        """
        decoder = json.JSONDecoder(strict=False)
        for bracket in re.finditer(r"[{\[]", response):
            try:
                value = accept(decoder.raw_decode(response, bracket.start())[0])
            except json.JSONDecodeError:
                continue
            if value is not None:
                return value
        return {}

    def get_full_plan(self) -> dict:
        """Get complete music video plan with all analysis and generation results.

        Returns:
            dict: Complete plan including analysis, concept, scenes, and prompts.
        """
        analysis = self.analyze_sentiment()
        concept = self.define_concept()
        scenes = self.create_video_generator_prompts()

        return {
            "metadata": {
                "duration": self.duration.total_seconds(),
                "language": self.language,
                "audio_file": self.audio_file,
                "clip_description": self.clip_description,
                "song_sections": len(self.sections),
            },
            "analysis": {
                "overall_sentiment": analysis.overall_sentiment,
                "emotional_arc": analysis.emotional_arc,
                "dominant_feelings": analysis.dominant_feelings,
                "key_themes": analysis.key_themes,
                "suggested_aesthetics": analysis.suggested_aesthetics,
                "color_palette": analysis.color_palette,
            },
            "concept": {
                "title": concept.concept_title,
                "description": concept.concept_description,
                "visual_style": concept.visual_style,
                "narrative_arc": concept.narrative_arc,
                "key_visual_metaphors": concept.key_visual_metaphors,
                "color_scheme": concept.color_scheme,
                "camera_style": concept.camera_style,
                "overall_mood": concept.overall_mood,
            },
            "scenes": [
                {
                    "sequence_number": scene.sequence_number,
                    "timing": {
                        "start": scene.start_time,
                        "end": scene.end_time,
                        "duration": scene.duration,
                    },
                    "section_type": scene.section_type,
                    "description": scene.description,
                    "visual_elements": scene.visual_elements,
                    "mood": scene.mood,
                    "camera_movement": scene.camera_movement,
                    "kling_prompt": scene.kling_prompt,
                }
                for scene in scenes
            ],
            "social": {
                "song_title": self.song_title,
                "artist_name": self.artist_name,
                "video_title": analysis.video_title,
                "video_description": analysis.video_description,
            },
        }

    def save(self, filename: str) -> str:
        """Save complete music video plan to a JSON file.

        Generates the full plan (with all analysis, concept, and scene prompts)
        and saves it to a JSON file at the specified path.

        Args:
            filename: Path where the JSON file will be saved.

        Returns:
            str: Absolute path to the saved JSON file.

        Raises:
            IOError: If the file cannot be written.
        """  # noqa: DOC502
        # Get the complete plan
        full_plan = self.get_full_plan()

        # Ensure directory exists
        output_file = Path(filename)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Write to JSON file with formatting
        with Path(output_file).open("w", encoding="utf-8") as f:
            json.dump(full_plan, f, indent=2, ensure_ascii=False)

        return str(output_file.absolute())


if __name__ == "__main__":
    help(__name__)

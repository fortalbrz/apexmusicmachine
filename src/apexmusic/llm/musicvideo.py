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
import re
import warnings
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from pathlib import Path

from apexmusic.llm.chat import AbstractChat

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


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
        self.duration: timedelta = timedelta(minutes=4)
        self.clip_description: str = ""
        self.music_analysis: MusicAnalysis | None = None
        self.video_concept: VideoConceptPlan | None = None
        self.scene_sequence: list[Scene] = []
        self.language: str = "portuguese"

    def run(self, clip_description: str, **kwargs) -> None:
        """Run the full music video creation process.

        Args:
            clip_description: General description or creative direction for the video.
            **kwargs: Additional keyword arguments including song_title, lyrics, duration, prompt.
        """
        song_title: str = kwargs.get("song_title", "untitled")
        logger.info("Starting music video director for '%s' by %s...", song_title, self.artist_name)

        self.clip_description = clip_description
        self.song_title = song_title
        self.lyrics = kwargs.get("lyrics", "")
        self.prompt = kwargs.get("prompt", "")
        self.language = kwargs.get("prompt", self.language)
        self.duration: timedelta = kwargs.get("duration", self.duration)
        self._parse_sections()

    def _parse_sections(self) -> None:
        """Parse song sections from annotated lyrics."""
        self.sections = []
        pattern = r"\[([^\]]+)\]"
        matches = list(re.finditer(pattern, self.lyrics))

        for i, match in enumerate(matches):
            section_name = match.group(1).lower()
            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(self.lyrics)
            section_content = self.lyrics[start_pos:end_pos].strip()

            self.sections.append(
                {"name": section_name, "content": section_content, "match_index": i}
            )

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
    "color_palette": ["List of 4-6 colors that capture the emotional essence"]
    "video_title": "A text description for social media using the structure: Genre and keywords related to song "humor" (e.g., "music for studying," "lofi hip hop," "motivational rock") - Song title - Artist name (Musical genre/Vibe) | Official Video.
    "video description": "Write a 2 lines compelling video description for YouTube (language for Generation Z on the internet, creative and engaging) that includes the song title, artist name, and a brief description of the video's concept and mood. Include relevant keywords for SEO optimization."
}}

Return ONLY valid JSON, no additional text."""  # noqa: E501

        response = self.chat_service.chat(analysis_prompt, temperature=0.7)
        analysis_data = self._parse_json_response(response)

        self.music_analysis = MusicAnalysis(
            overall_sentiment=analysis_data.get("overall_sentiment", ""),
            emotional_arc=analysis_data.get("emotional_arc", ""),
            dominant_feelings=analysis_data.get("dominant_feelings", []),
            key_themes=analysis_data.get("key_themes", []),
            suggested_aesthetics=analysis_data.get("suggested_aesthetics", []),
            color_palette=analysis_data.get("color_palette", []),
            video_title=analysis_data.get("video_title", f"{self.song_title} - {self.artist_name}"),
            video_description=analysis_data.get(
                "video_description", f"{self.song_title} - {self.artist_name}"
            ),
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

        # Ensure sentiment analysis is done first
        if self.music_analysis is None:
            self.analyze_sentiment()
        assert self.music_analysis is not None

        concept_prompt = f"""Create a compelling music video concept for the following song.

Song Duration: {self.duration.total_seconds()} seconds.
Lyrics with Sections:
{self.lyrics}

Initial Creative Direction:
{self.clip_description}

Analysis Results:
- Overall Sentiment: {self.music_analysis.overall_sentiment}
- Emotional Arc: {self.music_analysis.emotional_arc}
- Dominant Feelings: {", ".join(self.music_analysis.dominant_feelings)}
- Key Themes: {", ".join(self.music_analysis.key_themes)}
- Suggested Aesthetics: {", ".join(self.music_analysis.suggested_aesthetics)}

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

Return ONLY valid JSON, no additional text."""  # noqa: E501

        response = self.chat_service.chat(concept_prompt, temperature=0.8)
        concept_data = self._parse_json_response(response)

        self.video_concept = VideoConceptPlan(
            concept_title=concept_data.get("concept_title", "Untitled Video"),
            concept_description=concept_data.get("concept_description", ""),
            visual_style=concept_data.get("visual_style", ""),
            narrative_arc=concept_data.get("narrative_arc", ""),
            key_visual_metaphors=concept_data.get("key_visual_metaphors", []),
            color_scheme=concept_data.get("color_scheme", {}),
            camera_style=concept_data.get("camera_style", ""),
            overall_mood=concept_data.get("overall_mood", ""),
        )

        return self.video_concept

    def create_scene_sequence(self, max_scene_duration: float = 10.0) -> list[Scene]:
        """Create a sequence of video scenes matching song sections.

        Each scene is designed to be 5-10 seconds and corresponds to song sections.
        Scenes are timed to align with the music structure.

        Args:
            max_scene_duration: Maximum duration for each scene in seconds (default 10).

        Returns:
            List[Scene]: Sequence of scenes with timing and descriptions.
        """
        logger.info("Creating scene sequence for '%s'...", self.song_title)
        if self.scene_sequence:
            return self.scene_sequence

        # Ensure concept is defined
        if self.video_concept is None:
            self.define_concept()
        assert self.video_concept is not None

        scene_prompt = (
            f"Create a detailed scene sequence for a music video with total duration of"
            f" {self.duration} seconds.\n\n"
            f"Video Concept:\n"
            f"- Title: {self.video_concept.concept_title}\n"
            f"- Description: {self.video_concept.concept_description}\n"
            f"- Visual Style: {self.video_concept.visual_style}\n"
            f"- Narrative Arc: {self.video_concept.narrative_arc}\n"
            f"- Key Visual Metaphors: {', '.join(self.video_concept.key_visual_metaphors)}\n\n"
            f"Song Structure:\n"
            f"{self._format_song_structure()}\n\n"
            "Each scene should be 5-10 seconds maximum. Distribute scenes evenly across the song"
            " duration.\n"
            "Create scenes that align with song sections and follow the narrative arc.\n\n"
            "Return a JSON array of scenes:\n"
            "[\n"
            "  {{\n"
            '    "sequence_number": 1,\n'
            '    "section_type": "intro",\n'
            '    "description": "Detailed description of what happens in this scene",\n'
            '    "visual_elements": ["element1", "element2", "element3"],\n'
            '    "mood": "The emotional mood of the scene",\n'
            '    "camera_movement": "Specific camera technique (pan, dolly, static, etc.)"\n'
            "  }},\n"
            "  ...\n"
            "]\n\n"
            "Return ONLY valid JSON array, no additional text."
        )

        response = self.chat_service.chat(scene_prompt, temperature=0.75)
        scenes_data = self._parse_json_response(response)

        if not isinstance(scenes_data, list):
            scenes_data = [scenes_data]

        # Calculate timing for scenes
        scene_duration_calc = self.duration.total_seconds() / len(scenes_data) if scenes_data else 0
        current_time = 0.0

        for idx, scene_data in enumerate(scenes_data):
            start_time = current_time
            end_time = start_time + min(scene_duration_calc, max_scene_duration)
            actual_duration = end_time - start_time

            scene = Scene(
                sequence_number=scene_data.get("sequence_number", idx + 1),
                start_time=start_time,
                end_time=end_time,
                duration=actual_duration,
                section_type=scene_data.get("section_type", ""),
                description=scene_data.get("description", ""),
                visual_elements=scene_data.get("visual_elements", []),
                mood=scene_data.get("mood", ""),
                camera_movement=scene_data.get("camera_movement", ""),
            )

            self.scene_sequence.append(scene)
            current_time = end_time

        return self.scene_sequence

    def create_video_generator_prompts(self) -> list[Scene]:
        """Generate detailed Kling video generation prompts for each scene.

        Creates comprehensive prompts specifying all aspects of camera work,
        aesthetics, composition, lighting, and visual details for video generation.

        Returns:
            List[Scene]: Scenes with populated kling_prompt field.
        """
        logger.info("Generating video generator prompts for '%s'...", self.song_title)
        # Ensure scene sequence exists
        if not self.scene_sequence:
            self.create_scene_sequence()

        # Ensure concept is defined
        if self.video_concept is None:
            self.define_concept()
        assert self.video_concept is not None

        system_message = (
            "You are an expert at writing detailed, cinematic prompts for AI video generation"
            " tools like Kling.\n"
            "Your prompts should be highly specific, visual, and include all technical details"
            " needed for high-quality video generation."
        )

        self.chat_service.set_system_message(system_message)

        for scene in self.scene_sequence:
            primary_color = self.video_concept.color_scheme.get("primary", "varies")
            secondary_color = self.video_concept.color_scheme.get("secondary", "varies")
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
                f"- Overall Style: {self.video_concept.visual_style}\n"
                f"- Color Scheme: Primary: {primary_color}, Secondary: {secondary_color}\n"
                f"- Overall Mood: {self.video_concept.overall_mood}\n"
                f"- Camera Style: {self.video_concept.camera_style}\n\n"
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

            prompt_response = self.chat_service.chat(
                prompt_request, temperature=0.75, max_tokens=500
            )
            scene.kling_prompt = prompt_response.strip()

        return self.scene_sequence

    def _format_song_structure(self) -> str:
        """Format song structure from parsed sections."""
        if not self.sections:
            return "No sections detected in lyrics"

        structure = []
        for section in self.sections:
            preview = section["content"][:80].replace("\n", " ")
            structure.append(f"[{section['name'].upper()}] {preview}...")

        return "\n".join(structure)

    def _parse_json_response(self, response: str) -> dict:
        """Parse JSON from LLM response, handling various formats.

        Args:
            response: Raw response from LLM.

        Returns:
            dict: Parsed JSON data.
        """
        # Remove markdown code blocks if present
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]

        if response.endswith("```"):
            response = response[:-3]

        response = response.strip()

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            json_match = re.search(r"\{.*\}|\[.*\]", response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    return {}
            return {}

    def get_full_plan(self) -> dict:
        """Get complete music video plan with all analysis and generation results.

        Returns:
            dict: Complete plan including analysis, concept, scenes, and prompts.
        """
        # Ensure all steps are completed
        if not self.scene_sequence:
            self.create_scene_sequence()
        if not self.scene_sequence[0].kling_prompt:
            self.create_video_generator_prompts()
        assert self.music_analysis is not None
        assert self.video_concept is not None

        return {
            "metadata": {
                "duration": self.duration.total_seconds(),
                "clip_description": self.clip_description,
                "song_sections": len(self.sections),
            },
            "analysis": {
                "overall_sentiment": self.music_analysis.overall_sentiment,
                "emotional_arc": self.music_analysis.emotional_arc,
                "dominant_feelings": self.music_analysis.dominant_feelings,
                "key_themes": self.music_analysis.key_themes,
                "suggested_aesthetics": self.music_analysis.suggested_aesthetics,
                "color_palette": self.music_analysis.color_palette,
            },
            "concept": {
                "title": self.video_concept.concept_title,
                "description": self.video_concept.concept_description,
                "visual_style": self.video_concept.visual_style,
                "narrative_arc": self.video_concept.narrative_arc,
                "key_visual_metaphors": self.video_concept.key_visual_metaphors,
                "color_scheme": self.video_concept.color_scheme,
                "camera_style": self.video_concept.camera_style,
                "overall_mood": self.video_concept.overall_mood,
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
                for scene in self.scene_sequence
            ],
            "social": {
                "song_title": self.song_title,
                "artist_name": self.artist_name,
                "video_title": self.music_analysis.video_title,
                "video_description": self.music_analysis.video_description,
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

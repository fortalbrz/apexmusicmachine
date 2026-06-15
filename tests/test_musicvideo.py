#!/usr/bin/env python3
"""Unit tests for the music video module.

Tests for MusicVideoDirector classes.
"""

import json
import pathlib
from datetime import timedelta
from unittest.mock import Mock

import pytest

from apexmusic.llm.musicvideo import (
    MusicAnalysis,
    MusicSection,
    MusicVideoDirector,
    Scene,
    VideoConceptPlan,
)


@pytest.fixture
def mock_llm_service():
    """Create a mock LLM service."""
    mock = Mock()
    mock.chat = Mock(return_value='{"test": "response"}')
    mock.set_system_message = Mock()
    return mock


@pytest.fixture
def director(mock_llm_service):
    """Create a MusicVideoDirector instance with mock LLM service."""
    return MusicVideoDirector(mock_llm_service, artist_name="Test Artist")


class TestMusicVideoDirectorInit:
    def test_initialization(self, mock_llm_service):
        director = MusicVideoDirector(mock_llm_service, artist_name="Test Artist")
        assert director.artist_name == "Test Artist"
        assert not director.song_title
        assert not director.lyrics
        assert director.duration == timedelta(minutes=4)
        assert director.language == "portuguese"

    def test_default_artist_name(self, mock_llm_service):
        director = MusicVideoDirector(mock_llm_service)
        assert director.artist_name == "Apex Music Machine"


class TestParseJsonResponse:
    def test_parse_valid_json(self, director):
        response = '{"key": "value"}'
        result = director._parse_json_response(response)
        assert result == {"key": "value"}

    def test_parse_json_with_markdown_block(self, director):
        response = '```json\n{"key": "value"}\n```'
        result = director._parse_json_response(response)
        assert result == {"key": "value"}

    def test_parse_json_with_triple_backticks(self, director):
        response = '```\n{"key": "value"}\n```'
        result = director._parse_json_response(response)
        assert result == {"key": "value"}

    def test_parse_invalid_json(self, director):
        response = "not json"
        result = director._parse_json_response(response)
        assert result == {}

    def test_parse_json_array(self, director):
        response = '[{"id": 1}, {"id": 2}]'
        result = director._parse_json_response(response)
        assert isinstance(result, list)
        assert len(result) == 2


class TestParseSections:
    def test_parse_sections_with_content(self, director):
        director.lyrics = (
            "[intro] Intro lyrics here [verse] Verse lyrics here [chorus] Chorus lyrics"
        )
        director._parse_sections()
        assert len(director.sections) == 3
        assert director.sections[0]["name"] == "intro"
        assert director.sections[1]["name"] == "verse"
        assert director.sections[2]["name"] == "chorus"

    def test_parse_sections_empty_lyrics(self, director):
        director.lyrics = ""
        director._parse_sections()
        assert len(director.sections) == 0

    def test_parse_sections_no_markers(self, director):
        director.lyrics = "just some lyrics without markers"
        director._parse_sections()
        assert len(director.sections) == 0


class TestRun:
    def test_run_method(self, director):
        director.run(
            clip_description="A beautiful music video",
            song_title="Test Song",
            lyrics="[verse] test lyrics",
            duration=timedelta(minutes=3),
            prompt="uplifting melody",
        )
        assert director.song_title == "Test Song"
        assert director.clip_description == "A beautiful music video"
        assert director.lyrics == "[verse] test lyrics"
        assert director.duration == timedelta(minutes=3)

    def test_run_with_defaults(self, director):
        director.run(clip_description="Test description")
        assert director.song_title == "untitled"
        assert director.clip_description == "Test description"
        assert not director.lyrics


class TestAnalyzeSentiment:
    def test_analyze_sentiment_successful(self, director, mock_llm_service):
        analysis_json = json.dumps(
            {
                "overall_sentiment": "uplifting",
                "emotional_arc": "growing intensity",
                "dominant_feelings": ["joy", "energy"],
                "key_themes": ["freedom", "hope"],
                "suggested_aesthetics": ["vibrant", "modern"],
                "color_palette": ["yellow", "orange"],
                "video_title": "Test Video",
                "video_description": "A great video",
            }
        )
        mock_llm_service.chat.return_value = analysis_json

        director.song_title = "Test"
        director.lyrics = "[verse] test"
        director.language = "english"

        result = director.analyze_sentiment()

        assert result.overall_sentiment == "uplifting"
        assert result.video_title == "Test Video"
        assert "joy" in result.dominant_feelings
        mock_llm_service.chat.assert_called_once()

    def test_analyze_sentiment_caching(self, director, mock_llm_service):
        analysis_json = json.dumps(
            {
                "overall_sentiment": "melancholic",
                "emotional_arc": "descending",
                "dominant_feelings": ["sadness"],
                "key_themes": ["loss"],
                "suggested_aesthetics": ["dark"],
                "color_palette": ["blue"],
                "video_title": "Sad Song",
                "video_description": "A sad song",
            }
        )
        mock_llm_service.chat.return_value = analysis_json
        director.song_title = "Test"
        director.lyrics = "[verse] test"

        result1 = director.analyze_sentiment()
        result2 = director.analyze_sentiment()

        assert result1 is result2
        mock_llm_service.chat.assert_called_once()


class TestDefineConcept:
    def test_define_concept_successful(self, director, mock_llm_service):
        concept_json = json.dumps(
            {
                "concept_title": "Neon Dreams",
                "concept_description": "A cyberpunk-inspired video",
                "visual_style": "cinematic",
                "narrative_arc": "hero's journey",
                "key_visual_metaphors": ["neon", "urban"],
                "color_scheme": {"primary": "blue", "secondary": "pink"},
                "camera_style": "dynamic",
                "overall_mood": "energetic",
            }
        )
        mock_llm_service.chat.return_value = concept_json

        director.song_title = "Test"
        director.lyrics = "[verse] test"
        director.music_analysis = MusicAnalysis(
            overall_sentiment="energetic",
            emotional_arc="building",
            dominant_feelings=["energy"],
            key_themes=["power"],
            suggested_aesthetics=["neon"],
            color_palette=["blue"],
            video_title="Test",
            video_description="Test",
        )

        result = director.define_concept()

        assert result.concept_title == "Neon Dreams"
        assert result.visual_style == "cinematic"

    def test_define_concept_caching(self, director, mock_llm_service):
        concept_json = json.dumps(
            {
                "concept_title": "Test",
                "concept_description": "Test desc",
                "visual_style": "abstract",
                "narrative_arc": "arc",
                "key_visual_metaphors": ["test"],
                "color_scheme": {},
                "camera_style": "static",
                "overall_mood": "calm",
            }
        )
        mock_llm_service.chat.return_value = concept_json
        director.song_title = "Test"
        director.lyrics = "[verse] test"
        director.music_analysis = MusicAnalysis(
            overall_sentiment="calm",
            emotional_arc="stable",
            dominant_feelings=["peace"],
            key_themes=["zen"],
            suggested_aesthetics=["minimal"],
            color_palette=["white"],
            video_title="Test",
            video_description="Test",
        )

        result1 = director.define_concept()
        result2 = director.define_concept()

        assert result1 is result2


class TestCreateSceneSequence:
    def test_create_scene_sequence_successful(self, director, mock_llm_service):
        scenes_json = json.dumps(
            [
                {
                    "sequence_number": 1,
                    "section_type": "intro",
                    "description": "Opening scene",
                    "visual_elements": ["sunrise"],
                    "mood": "peaceful",
                    "camera_movement": "pan",
                },
                {
                    "sequence_number": 2,
                    "section_type": "verse",
                    "description": "Action scene",
                    "visual_elements": ["movement"],
                    "mood": "energetic",
                    "camera_movement": "dolly",
                },
            ]
        )
        mock_llm_service.chat.return_value = scenes_json

        director.duration = timedelta(seconds=20)
        director.video_concept = VideoConceptPlan(
            concept_title="Test",
            concept_description="Test",
            visual_style="cinematic",
            narrative_arc="linear",
            key_visual_metaphors=["test"],
            color_scheme={},
            camera_style="dynamic",
            overall_mood="dramatic",
        )
        director.sections = [
            {"name": "intro", "content": "intro lyrics", "match_index": 0},
            {"name": "verse", "content": "verse lyrics", "match_index": 1},
        ]

        result = director.create_scene_sequence()

        assert len(result) == 2
        assert result[0].sequence_number == 1
        assert result[0].section_type == "intro"
        assert result[1].section_type == "verse"


class TestCreateVideoGeneratorPrompts:
    def test_create_video_generator_prompts(self, director, mock_llm_service):
        prompt_response = "A detailed Kling prompt describing the scene..."
        mock_llm_service.chat.return_value = prompt_response

        scene = Scene(
            sequence_number=1,
            start_time=0.0,
            end_time=5.0,
            duration=5.0,
            section_type="intro",
            description="Opening scene",
            visual_elements=["sunrise"],
            mood="peaceful",
            camera_movement="pan",
        )
        director.scene_sequence = [scene]
        director.video_concept = VideoConceptPlan(
            concept_title="Test",
            concept_description="Test",
            visual_style="cinematic",
            narrative_arc="linear",
            key_visual_metaphors=["test"],
            color_scheme={"primary": "blue", "secondary": "white"},
            camera_style="dynamic",
            overall_mood="dramatic",
        )

        result = director.create_video_generator_prompts()

        assert len(result) == 1
        assert result[0].kling_prompt == prompt_response
        mock_llm_service.set_system_message.assert_called_once()


class TestFormatSongStructure:
    def test_format_song_structure_with_sections(self, director):
        director.sections = [
            {"name": "intro", "content": "intro content here", "match_index": 0},
            {"name": "verse", "content": "verse content with more text", "match_index": 1},
        ]

        result = director._format_song_structure()

        assert "[INTRO]" in result
        assert "[VERSE]" in result

    def test_format_song_structure_empty(self, director):
        director.sections = []
        result = director._format_song_structure()
        assert "No sections detected" in result


class TestGetFullPlan:
    def test_get_full_plan(self, director, mock_llm_service):
        mock_llm_service.chat.return_value = json.dumps({})

        director.song_title = "Test Song"
        director.artist_name = "Test Artist"
        director.duration = timedelta(seconds=10)
        director.clip_description = "Test description"
        director.sections = [{"name": "verse", "content": "lyrics", "match_index": 0}]

        scene = Scene(
            sequence_number=1,
            start_time=0.0,
            end_time=10.0,
            duration=10.0,
            section_type="verse",
            description="Test scene",
            visual_elements=["element"],
            mood="calm",
            camera_movement="static",
            kling_prompt="Test prompt",
        )
        director.scene_sequence = [scene]
        director.music_analysis = MusicAnalysis(
            overall_sentiment="calm",
            emotional_arc="stable",
            dominant_feelings=["peace"],
            key_themes=["zen"],
            suggested_aesthetics=["minimal"],
            color_palette=["white"],
            video_title="Test Video",
            video_description="Test Description",
        )
        director.video_concept = VideoConceptPlan(
            concept_title="Test Concept",
            concept_description="Test concept description",
            visual_style="abstract",
            narrative_arc="linear",
            key_visual_metaphors=["metaphor"],
            color_scheme={"primary": "white"},
            camera_style="static",
            overall_mood="calm",
        )

        result = director.get_full_plan()

        assert "metadata" in result
        assert "analysis" in result
        assert "concept" in result
        assert "scenes" in result
        assert "social" in result
        assert result["social"]["song_title"] == "Test Song"
        assert result["social"]["artist_name"] == "Test Artist"


class TestSave:
    def test_save_to_file(self, director, tmp_path):
        output_file = tmp_path / "video_plan.json"

        director.song_title = "Test Song"
        director.artist_name = "Test Artist"
        director.duration = timedelta(seconds=10)
        director.clip_description = "Test"
        director.sections = [{"name": "verse", "content": "lyrics", "match_index": 0}]

        scene = Scene(
            sequence_number=1,
            start_time=0.0,
            end_time=10.0,
            duration=10.0,
            section_type="verse",
            description="Test",
            visual_elements=["element"],
            mood="calm",
            camera_movement="static",
            kling_prompt="Test prompt",
        )
        director.scene_sequence = [scene]
        director.music_analysis = MusicAnalysis(
            overall_sentiment="calm",
            emotional_arc="stable",
            dominant_feelings=["peace"],
            key_themes=["zen"],
            suggested_aesthetics=["minimal"],
            color_palette=["white"],
            video_title="Test",
            video_description="Test",
        )
        director.video_concept = VideoConceptPlan(
            concept_title="Test",
            concept_description="Test",
            visual_style="abstract",
            narrative_arc="linear",
            key_visual_metaphors=["test"],
            color_scheme={},
            camera_style="static",
            overall_mood="calm",
        )

        director.save(str(output_file))

        assert output_file.exists()
        with pathlib.Path(output_file).open(encoding="utf-8") as f:
            data = json.load(f)
            assert data["social"]["song_title"] == "Test Song"


class TestSceneDataclass:
    def test_scene_creation(self):
        scene = Scene(
            sequence_number=1,
            start_time=0.0,
            end_time=5.0,
            duration=5.0,
            section_type="verse",
            description="Scene description",
            visual_elements=["element1", "element2"],
            mood="energetic",
            camera_movement="pan",
        )
        assert scene.sequence_number == 1
        assert abs(scene.duration - 5.0) < 1e-9
        assert scene.kling_prompt is None


class TestMusicAnalysisDataclass:
    def test_music_analysis_creation(self):
        analysis = MusicAnalysis(
            overall_sentiment="uplifting",
            emotional_arc="ascending",
            dominant_feelings=["joy", "hope"],
            key_themes=["freedom"],
            suggested_aesthetics=["vibrant"],
            color_palette=["yellow", "orange"],
            video_title="Test Video",
            video_description="Test Description",
        )
        assert analysis.overall_sentiment == "uplifting"
        assert len(analysis.dominant_feelings) == 2


class TestVideoConceptPlanDataclass:
    def test_video_concept_plan_creation(self):
        concept = VideoConceptPlan(
            concept_title="Test Concept",
            concept_description="A test concept",
            visual_style="cinematic",
            narrative_arc="hero's journey",
            key_visual_metaphors=["metaphor1"],
            color_scheme={"primary": "blue"},
            camera_style="dynamic",
            overall_mood="dramatic",
        )
        assert concept.concept_title == "Test Concept"
        assert concept.color_scheme["primary"] == "blue"


class TestMusicSectionEnum:
    def test_music_section_values(self):
        assert MusicSection.INTRO.value == "intro"
        assert MusicSection.VERSE.value == "verse"
        assert MusicSection.CHORUS.value == "chorus"
        assert MusicSection.BREAK.value == "break"
        assert MusicSection.OUTRO.value == "outro"

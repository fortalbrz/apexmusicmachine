#!/usr/bin/env python3
"""Unit tests for the music video module.

Tests for MusicVideoDirector classes.
"""

import json
import logging
import pathlib
import re
from datetime import timedelta
from itertools import pairwise
from unittest.mock import Mock

import pytest

from apexmusic.llm.chat import LLMError
from apexmusic.llm.musicvideo import MusicAnalysis, MusicSection, MusicVideoDirector, Scene, VideoConceptPlan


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
        director.lyrics = "[intro] Intro lyrics here [verse] Verse lyrics here [chorus] Chorus lyrics"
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
            language="english",
        )
        assert director.language == "english"
        assert director.prompt == "uplifting melody"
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


ANALYSIS = {
    "overall_sentiment": "hopeful",
    "emotional_arc": "rising",
    "dominant_feelings": ["joy"],
    "key_themes": ["sea"],
    "suggested_aesthetics": ["film grain"],
    "color_palette": ["teal"],
    "video_title": "A Title",
    "video_description": "A description",
}
CONCEPT = {
    "concept_title": "Waves",
    "concept_description": "People and the sea",
    "visual_style": "cinematic",
    "narrative_arc": "night to day",
    "key_visual_metaphors": ["tide"],
    "color_scheme": {"primary": "teal", "secondary": "sand"},
    "camera_style": "handheld",
    "overall_mood": "warm",
}


def _scenes(count: int) -> list[dict]:
    return [
        {
            "sequence_number": 1,
            "section_type": "verse",
            "description": f"Scene text {i}",
            "visual_elements": ["neon", "rain"],
            "mood": "calm",
            "camera_movement": "pan",
        }
        for i in range(count)
    ]


class FakeChat:
    """Answers each kind of request; a reply may be text, a JSON value, an exception, or a list of these in turn."""

    def __init__(self, *, analysis: object = ANALYSIS, concept: object = CONCEPT, scenes: object = None, video=None):
        self.replies = {
            "analysis": analysis,
            "concept": concept,
            "scenes": _scenes(3) if scenes is None else scenes,
            "video": video or "A KLING PROMPT",
        }
        self.requests: list[tuple[str, str]] = []
        self.options: list[dict] = []
        self.history: list[str] = []
        self.history_sizes: list[int] = []

    def reset_conversation(self) -> None:
        self.history = []

    def set_system_message(self, message: str) -> None:
        self.history.insert(0, message)

    def chat(self, prompt: str, **options) -> str:
        starts = {"Analyze": "analysis", "Create a compelling": "concept", "Create a detailed scene": "scenes"}
        kind = next((name for start, name in starts.items() if prompt.startswith(start)), "video")
        reply = self.replies[kind]
        if isinstance(reply, Turns):
            reply = reply[min(len(self.sent(kind)), len(reply) - 1)]
        self.requests.append((kind, prompt))
        self.options.append(options)
        self.history_sizes.append(len(self.history))
        self.history += [prompt, "reply"]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    def sent(self, kind: str) -> list[str]:
        return [prompt for name, prompt in self.requests if name == kind]


class Turns(list):
    """Successive replies to one kind of request (the last one repeats)."""


def _run(chat: FakeChat, seconds: float = 30, **kwargs) -> MusicVideoDirector:
    director = MusicVideoDirector(chat, artist_name="Band")  # type: ignore[arg-type]
    director.run("by the sea", song_title="Song", duration=timedelta(seconds=seconds), **kwargs)
    return director


class TestRunState:
    def test_second_song_does_not_reuse_the_first_plan(self):
        chat = FakeChat()
        director = _run(chat, language="english", audio_file="one.mp3")
        director.get_full_plan()
        chat.replies["concept"] = CONCEPT | {"concept_title": "Second"}
        director.run("other", song_title="Two")
        plan = director.get_full_plan()
        assert plan["concept"]["title"] == "Second"
        assert plan["metadata"]["duration"] == 240
        assert plan["metadata"]["language"] == "portuguese"
        assert plan["metadata"]["audio_file"] is None
        assert len(chat.sent("analysis")) == 2

    def test_metadata_has_language_and_audio_file(self):
        director = _run(FakeChat(), language="english", audio_file=pathlib.Path("song.mp3"))
        metadata = director.get_full_plan()["metadata"]
        assert metadata["language"] == "english"
        assert metadata["audio_file"] == "song.mp3"
        assert "Song Language: english" in director.chat_service.sent("analysis")[0]  # type: ignore[attr-defined]

    def test_null_values_use_the_defaults(self):
        director = MusicVideoDirector(FakeChat())  # type: ignore[arg-type]
        director.run("x", song_title=None, lyrics=None, prompt=None, language=None, duration=None, audio_file="")
        assert (director.song_title, director.lyrics, director.language) == ("untitled", "", "portuguese")
        assert director.duration == timedelta(minutes=4)
        assert director.audio_file is None

    @pytest.mark.parametrize("duration, seconds", [(95.5, 95.5), ("4:18", 258), (timedelta(seconds=7), 7)])
    def test_duration_forms(self, director, duration, seconds):
        director.run("x", duration=duration)
        assert director.duration == timedelta(seconds=seconds)

    @pytest.mark.parametrize("duration", [timedelta(0), 0, "soon"])
    def test_duration_must_be_positive(self, director, duration):
        with pytest.raises(ValueError, match="duration"):
            director.run("x", duration=duration)

    def test_plan_without_run(self):
        plan = MusicVideoDirector(FakeChat()).get_full_plan()  # type: ignore[arg-type]
        assert plan["metadata"]["song_sections"] == 0


class TestSections:
    def test_production_tags_are_not_sections(self):
        lyrics = (
            "[professional mastering]\n[high-fidelity]\n[##autotune]\n[Dolby Surround]\n[Verse 2]\na\n[pre-chorus]\nb\n"
            "[Drop Instrumental]\n[Guitar Solo]\n[Refrão]\nc\n[End]"
        )
        director = _run(FakeChat(), lyrics=lyrics)
        assert [s["name"] for s in director.sections] == [
            "verse 2",
            "pre-chorus",
            "drop instrumental",
            "guitar solo",
            "refrão",
        ]
        assert director.sections[-1]["content"] == "c"

    def test_unknown_tags_are_kept_when_nothing_else_matches(self):
        assert [s["name"] for s in _run(FakeChat(), lyrics="[part a] x [part b] y").sections] == ["part a", "part b"]


class TestSceneTiming:
    @pytest.mark.parametrize("seconds, count", [(230, 12), (230, 23), (230, 46), (258, 13), (4.5, 1), (95.3, 7)])
    def test_scenes_cover_the_whole_song(self, seconds, count):
        scenes = _run(FakeChat(scenes=_scenes(count)), seconds=seconds).create_scene_sequence()
        assert scenes[0].start_time == 0
        assert scenes[-1].end_time == pytest.approx(seconds, abs=1e-9)
        assert all(a.end_time == b.start_time for a, b in pairwise(scenes))
        assert max(s.duration for s in scenes) <= 10 + 1e-9
        assert [s.sequence_number for s in scenes] == list(range(1, len(scenes) + 1))
        assert len(scenes) % count == 0
        assert {s.description for s in scenes} == {f"Scene text {i}" for i in range(count)}

    def test_prompt_asks_for_the_needed_number_of_scenes(self):
        chat = FakeChat()
        _run(chat, seconds=230).create_scene_sequence()
        prompt = chat.sent("scenes")[0]
        assert "230 seconds" in prompt
        assert "exactly 23 scenes" in prompt
        assert "0:03:50" not in prompt


class TestUnexpectedReplies:
    @pytest.mark.parametrize(
        "replies",
        [
            {"analysis": [ANALYSIS]},
            {"analysis": {"analysis": ANALYSIS}},
            {"analysis": ANALYSIS | {"dominant_feelings": None, "key_themes": [{"theme": "sea"}, 3, None]}},
            {"analysis": ANALYSIS | {"overall_sentiment": ["a", "b"], "dominant_feelings": "joy"}},
            {"concept": CONCEPT | {"color_scheme": ["teal", "sand"], "key_visual_metaphors": {"a": "tide"}}},
            {"concept": CONCEPT | {"color_scheme": {"primary": None, "secondary": 3}}},
            {"scenes": ["a scene", *_scenes(3), None, {"mood": "no description"}]},
            {"scenes": {"scenes": _scenes(3)}},
            {"scenes": "Here are the [verse] scenes:\n```json\n" + json.dumps(_scenes(3)) + "\n```\nEnjoy [them]"},
            {"scenes": json.dumps(_scenes(3)).replace("Scene text 1", "Scene\ntext 1")},
        ],
    )
    def test_plan_is_complete(self, replies):
        plan = _run(FakeChat(**replies)).get_full_plan()
        assert len(plan["scenes"]) == 3
        assert all(s["kling_prompt"] == "A KLING PROMPT" for s in plan["scenes"])
        assert all(isinstance(text, str) for text in plan["analysis"]["key_themes"])
        assert plan["concept"]["title"] == "Waves"
        assert plan["social"]["video_title"] == "A Title"

    def test_text_instead_of_a_list_stays_whole(self):
        chat = FakeChat(scenes=[_scenes(1)[0] | {"visual_elements": "neon"}])
        director = _run(chat, seconds=5)
        director.get_full_plan()
        assert director.scene_sequence[0].visual_elements == ["neon"]
        assert "Visual Elements:\nneon\n" in chat.sent("video")[0]

    def test_single_scene_object_for_a_short_song(self):
        assert len(_run(FakeChat(scenes=_scenes(1)[0]), seconds=5).create_scene_sequence()) == 1

    @pytest.mark.parametrize("bad", ["sorry", "[]", json.dumps(_scenes(20))[:-300], '{"scenes": []}'])
    def test_scenes_are_requested_again_then_reported(self, bad, caplog):
        chat = FakeChat(scenes=Turns([bad, _scenes(3)]))
        with caplog.at_level(logging.WARNING):
            assert len(_run(chat).create_scene_sequence()) == 3
        assert bad[:40] in caplog.text

        chat = FakeChat(scenes=bad)
        with pytest.raises(LLMError, match="scene"):
            _run(chat).create_scene_sequence()
        assert len(chat.sent("scenes")) == 2

    def test_useless_analysis_and_concept_fall_back_with_a_warning(self, caplog):
        chat = FakeChat(analysis="sorry", concept="sorry")
        plan = _run(chat).get_full_plan()
        assert plan["social"]["video_title"] == "Song - Band"
        assert plan["concept"]["title"] == "Untitled Video"
        assert (len(chat.sent("analysis")), len(chat.sent("concept"))) == (2, 2)
        assert "sorry" in caplog.text

    def test_parse_skips_brackets_in_prose(self, director):
        assert director._parse_json_response('note [verse] {"a": "x\ny"}') == {"a": "x\ny"}


class TestPromptTemplates:
    def test_templates_are_valid_json_with_the_keys_that_are_read(self):
        chat = FakeChat()
        _run(chat).get_full_plan()
        for kind, expected in (("analysis", ANALYSIS), ("concept", CONCEPT)):
            template = re.search(r"^\{.*^\}", chat.sent(kind)[0], re.DOTALL | re.MULTILINE)
            assert template is not None
            assert set(json.loads(template.group())) == set(expected)
        assert "{{" not in chat.sent("scenes")[0]
        assert "}}" not in chat.sent("scenes")[0]


class TestScenePrompts:
    def test_each_request_starts_a_new_conversation(self):
        chat = FakeChat()
        _run(chat).get_full_plan()
        assert chat.history_sizes == [0, 0, 0, 1, 1, 1]

    def test_prompts_are_not_cut(self):
        chat = FakeChat()
        _run(chat).get_full_plan()
        assert all(options.get("max_tokens") is None for options in chat.options)

    @pytest.mark.parametrize("failure", [LLMError("returned an empty response"), "  "])
    def test_failed_scene_gets_a_prompt_from_its_fields(self, failure, caplog):
        chat = FakeChat(video=Turns(["ONE", failure, "THREE"]))
        director = _run(chat)
        plan = director.get_full_plan()
        prompts = [s["kling_prompt"] for s in plan["scenes"]]
        assert (prompts[0], prompts[2]) == ("ONE", "THREE")
        for text in ("Scene text 1", "neon, rain", "pan", "cinematic"):
            assert text in prompts[1]
        assert director.failed_prompts == [2]
        assert "scene 2" in caplog.text
        assert director.get_full_plan() == plan
        assert len(chat.sent("video")) == 3

    def test_only_missing_prompts_are_requested(self):
        chat = FakeChat()
        director = _run(chat)
        director.create_scene_sequence()
        director.scene_sequence[0].kling_prompt = "KEPT"
        plan = director.get_full_plan()
        assert [s["kling_prompt"] for s in plan["scenes"]] == ["KEPT", "A KLING PROMPT", "A KLING PROMPT"]
        assert len(chat.sent("video")) == 2

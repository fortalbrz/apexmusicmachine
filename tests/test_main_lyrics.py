"""Tests for the ``lyrics`` CLI handler (RAG generation + translation package)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from apexmusic.__main__ import _handle_new_lyrics_data, _safe_filename, app

PACKAGE = {
    "title": "Broken Glass Hearts",
    "lyrics": "[Verse]\nla la la",
    "analysis": "An analysis.",
    "brief": "A post.",
    "translations": [{"language": "es", "title": "Corazones de vidrio"}],
}


def _engine_mock(mock_cls: MagicMock) -> MagicMock:
    """Configure the autospecced engine class so indexing and generation succeed."""
    engine = mock_cls.return_value
    engine._collection = MagicMock()
    engine._collection.count.return_value = 3
    engine.index_lyrics.return_value = 0
    engine.generate.return_value = PACKAGE["lyrics"]
    return engine


class TestHandleNewLyricsData(unittest.TestCase):
    def _run(self, output_path: str, backend: str | None = "claude", model: str | None = None) -> int:
        # autospec makes the mocks enforce the real constructor signatures, so a
        # call with an argument the class does not accept fails like production.
        with (
            patch("apexmusic.processing.inference.LyricInferenceEngine", autospec=True) as engine_cls,
            patch("apexmusic.processing.translation.LyricsTranslationService", autospec=True) as service_cls,
        ):
            _engine_mock(engine_cls)
            service_cls.return_value.process.return_value = dict(PACKAGE)
            self.engine_cls = engine_cls
            self.service_cls = service_cls
            return _handle_new_lyrics_data(
                topic="romance desilusion",
                lyrics_dir="lyrics",
                db_path=".chromadb",
                model=model,
                reindex=False,
                output_path=output_path,
                backend=backend,
            )

    def test_translation_is_done_by_translation_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = self._run(tmp, backend="claude", model="some-model")
        self.assertEqual(code, 0)
        self.service_cls.assert_called_once_with(backend="claude", model="some-model")
        self.service_cls.return_value.process.assert_called_once_with(lyrics=PACKAGE["lyrics"])
        # The RAG engine is only built once (for indexing + generation), not for translation.
        self.engine_cls.assert_called_once_with(
            lyrics_dir="lyrics", db_path=".chromadb", embedding_provider=None, embedding_model=None
        )

    def test_package_is_written_as_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = self._run(tmp)
            written = list(Path(tmp).glob("*.json"))
            self.assertEqual(code, 0)
            self.assertEqual([p.name for p in written], ["Broken_Glass_Hearts.json"])
            self.assertEqual(json.loads(written[0].read_text(encoding="utf-8")), PACKAGE)

    def _written_names(self, title: str) -> list[str]:
        package = {**PACKAGE, "title": title}
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("apexmusic.processing.inference.LyricInferenceEngine", autospec=True) as engine_cls,
                patch("apexmusic.processing.translation.LyricsTranslationService", autospec=True) as service_cls,
            ):
                _engine_mock(engine_cls)
                service_cls.return_value.process.return_value = package
                code = _handle_new_lyrics_data(
                    topic="t", lyrics_dir="l", db_path="d", model=None, reindex=False, output_path=tmp, backend="claude"
                )
            self.assertEqual(code, 0)
            return sorted(p.name for p in Path(tmp).iterdir())

    def test_title_with_dot_is_not_truncated(self):
        self.assertEqual(self._written_names("Dear Mr. X"), ["Dear_Mr._X.json"])

    def test_title_with_windows_illegal_characters(self):
        self.assertEqual(self._written_names('Why? Who: "Me" <3 a/b'), ["Why_Who_Me_3_ab.json"])

    def test_empty_title_falls_back_to_the_topic(self):
        self.assertEqual(self._written_names(""), ["t.json"])

    def test_missing_output_directory_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "does" / "not" / "exist"
            code = self._run(str(out_dir))
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "Broken_Glass_Hearts.json").is_file())


class TestSafeFilename(unittest.TestCase):
    def test_cases(self):
        cases = {
            "Broken Glass Hearts": "Broken_Glass_Hearts",
            "  padded   spaces ": "padded_spaces",
            "trailing dots...": "trailing_dots",
            "CON": "_CON",
            "nul.txt": "_nul.txt",
            "???": "sample",
            "": "sample",
            "x" * 300: "x" * 100,
        }
        for title, expected in cases.items():
            with self.subTest(title=title[:20]):
                self.assertEqual(_safe_filename(title), expected)

    def test_none_title(self):
        self.assertEqual(_safe_filename(None), "sample")  # type: ignore[arg-type]


class TestCartoonCommand(unittest.TestCase):
    def test_optical_flow_is_forwarded_to_handler(self):
        with patch("apexmusic.__main__._handle_cartoonize", return_value=0) as handler:
            result = CliRunner().invoke(app, ["cartoon", "-i", "in.mp4", "-o", "out.mp4", "--optical_flow"])
        self.assertEqual(result.exit_code, 0, result.output)
        handler.assert_called_once_with(
            input_path="in.mp4", output_path="out.mp4", optical_flow=True, batch_size=8, codec="h264_nvenc"
        )


if __name__ == "__main__":
    unittest.main()

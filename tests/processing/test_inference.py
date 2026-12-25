"""Tests for the lyric index: what is embedded, replaced, migrated and removed (real ChromaDB, fake embedder)."""

from pathlib import Path
from typing import ClassVar

import chromadb
import pytest
from pyllmrouter import BaseEmbedder, LLMError, Provider, ProviderStatus

from apexmusic.llm.embeddings import collection_name
from apexmusic.processing.inference import LyricInferenceEngine


class FakeEmbedder(BaseEmbedder):
    """Embeds a text as its length, in vectors of ``size`` numbers."""

    provider: ClassVar[Provider] = Provider.LLAMACPP
    default_model: ClassVar[str] = "fake"

    def __init__(self, model: str | None = None, *, size: int = 2, fail: bool = False) -> None:
        super().__init__(model)
        self.size = size
        self.fail = fail

    @classmethod
    def check_available(cls, model=None):
        del model
        return ProviderStatus(cls.provider, True, "fake")

    def _embed_batch(self, texts):
        if self.fail:
            raise LLMError("embedding backend down")
        return [[float(len(text))] + [1.0] * (self.size - 1) for text in texts]


def _write(folder: Path, **songs: str) -> Path:
    folder.mkdir(exist_ok=True)
    for name, text in songs.items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
    return folder


def _engine(tmp_path: Path, folder: Path, embedder: FakeEmbedder | None = None) -> LyricInferenceEngine:
    return LyricInferenceEngine(str(folder), str(tmp_path / "db"), embedder=embedder or FakeEmbedder())


def _documents(engine: LyricInferenceEngine) -> list[str]:
    return sorted(engine._collection.get()["documents"] or [])


def _legacy_index(tmp_path: Path, **songs: str) -> None:
    """Write records as version 1.0.1 did: ids from the file name only, no path and no checksum."""
    embedder = FakeEmbedder()
    collection = chromadb.PersistentClient(path=str(tmp_path / "db")).get_or_create_collection(
        name=collection_name(embedder.signature), embedding_function=None, metadata={"hnsw:space": "cosine"}
    )
    for name, text in songs.items():
        collection.add(
            ids=[f"{name}_0"],
            documents=[text],
            embeddings=embedder.embed([text]),  # type: ignore[arg-type]
            metadatas=[{"source": f"{name}.md", "chunk": 0}],
        )


class TestIndexing:
    def test_equal_file_names_in_two_folders_coexist(self, tmp_path):
        first = _write(tmp_path / "a", Home="band A home")
        second = _write(tmp_path / "b", Home="band B home")
        assert _engine(tmp_path, first).index_lyrics() == 1
        engine = _engine(tmp_path, second)
        assert engine.index_lyrics() == 1
        assert _documents(engine) == ["band A home", "band B home"]
        engine.index_lyrics(force=True)
        assert _documents(engine) == ["band A home", "band B home"]

    def test_an_edited_file_is_embedded_again(self, tmp_path):
        folder = _write(tmp_path / "a", Zed="zed v1", Other="other")
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        _write(folder, Zed="zed v2")
        assert engine.index_lyrics() == 1
        assert _documents(engine) == ["other", "zed v2"]
        assert engine.index_lyrics() == 0

    def test_a_shorter_file_leaves_no_old_chunks(self, tmp_path):
        folder = _write(tmp_path / "a", Zed="\n".join(["x" * 700] * 4))
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        assert engine._collection.count() == 4
        _write(folder, Zed="short")
        engine.index_lyrics()
        assert _documents(engine) == ["short"]

    def test_a_file_edited_to_nothing_leaves_the_index(self, tmp_path):
        folder = _write(tmp_path / "a", Zed="junk", Keep="keep")
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        _write(folder, Zed="\n")
        assert engine.index_lyrics() == 0
        assert _documents(engine) == ["keep"]

    def test_deleted_files_leave_the_index_only_on_reindex(self, tmp_path):
        folder = _write(tmp_path / "a", Zed="zed", Keep="keep")
        _engine(tmp_path, _write(tmp_path / "b", Home="home")).index_lyrics()
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        (folder / "Zed.md").unlink()
        engine.index_lyrics()
        assert _documents(engine) == ["home", "keep", "zed"]
        engine.index_lyrics(force=True)
        assert _documents(engine) == ["home", "keep"]  # other folders are not touched

    def test_reindex_of_an_emptied_folder_removes_its_songs(self, tmp_path):
        folder = _write(tmp_path / "a", Zed="zed")
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        (folder / "Zed.md").unlink()
        engine.index_lyrics(force=True)
        assert _documents(engine) == []

    def test_reindex_with_a_missing_folder_removes_nothing(self, tmp_path):
        """An unplugged drive or a mistyped path must not empty the index."""
        folder = _write(tmp_path / "a", Zed="zed")
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        folder.rename(tmp_path / "elsewhere")
        assert engine.index_lyrics(force=True) == 0
        assert _documents(engine) == ["zed"]

    def test_a_moved_folder_is_not_indexed_twice(self, tmp_path):
        folder = _write(tmp_path / "a", Zed="zed", Home="home")
        _engine(tmp_path, folder).index_lyrics()
        engine = _engine(tmp_path, folder.rename(tmp_path / "b"))
        assert engine.index_lyrics() == 2
        assert _documents(engine) == ["home", "zed"]
        assert engine.index_lyrics() == 0
        engine.index_lyrics(force=True)
        assert _documents(engine) == ["home", "zed"]

    def test_only_the_same_song_with_a_missing_file_counts_as_moved(self, tmp_path):
        copied, edited = _write(tmp_path / "a", Zed="zed"), _write(tmp_path / "b", Zed="another zed")
        _engine(tmp_path, copied).index_lyrics()
        _engine(tmp_path, edited).index_lyrics()
        (edited / "Zed.md").unlink()
        engine = _engine(tmp_path, _write(tmp_path / "c", Zed="zed"))
        engine.index_lyrics()
        assert _documents(engine) == ["another zed", "zed", "zed"]

    def test_a_failing_embedder_does_not_lose_the_index(self, tmp_path):
        embedder = FakeEmbedder()
        engine = _engine(tmp_path, _write(tmp_path / "a", Zed="zed", Home="home"), embedder)
        engine.index_lyrics()
        embedder.fail = True
        with pytest.raises(LLMError):
            engine.index_lyrics(force=True)
        assert _documents(engine) == ["home", "zed"]

    def test_unusable_files_do_not_block_the_others(self, tmp_path, caplog):
        folder = _write(tmp_path / "a", Aempty="", Ablank="\n \n", New="new song")
        (folder / "Latin.md").write_bytes("canção".encode("latin-1"))
        engine = _engine(tmp_path, folder)
        assert engine.index_lyrics() == 1
        assert _documents(engine) == ["new song"]
        for name in ("Aempty.md", "Ablank.md", "Latin.md"):
            assert name in caplog.text

    def test_a_byte_order_mark_is_not_part_of_the_lyrics(self, tmp_path):
        folder = _write(tmp_path / "a", Song="\ufeffla la")
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        assert _documents(engine) == ["la la"]


class TestLegacyIndex:
    def test_old_records_are_replaced_once_not_duplicated(self, tmp_path):
        _legacy_index(tmp_path, Love="love v1", Love_Story="story", Elsewhere="from another folder")
        engine = _engine(tmp_path, _write(tmp_path / "a", Love="love v2", Love_Story="story"))
        assert engine._collection.count() == 3
        assert engine.index_lyrics() == 2
        assert _documents(engine) == ["from another folder", "love v2", "story"]
        assert engine.index_lyrics() == 0

    def test_a_song_of_another_artist_keeps_its_old_records(self, tmp_path, caplog):
        old, new = "# Intro\n\n**Artist:** Band A\n\nold", "# Intro\n\n**Artist:** Band B\n\nnew"
        _legacy_index(tmp_path, Intro=old)
        engine = _engine(tmp_path, _write(tmp_path / "b", Intro=new))
        assert engine.index_lyrics() == 1
        assert _documents(engine) == [old, new]
        assert engine.index_lyrics() == 0  # not embedded again on every run
        engine.index_lyrics(force=True)
        assert _documents(engine) == [old, new]
        assert "Intro.md" in caplog.text

    def test_the_replaced_text_is_reported_unless_it_is_the_same_song(self, tmp_path, caplog):
        songs = {"Same": "\ufeffline\nline 2", "Edited": "**Artist:** X\nv1", "Unknown": "v1"}
        _legacy_index(tmp_path, **songs)
        folder = _write(tmp_path / "a", Same="line\nline 2\n", Edited="**Artist:** x\nv2", Unknown="v2")
        engine = _engine(tmp_path, folder)
        assert engine.index_lyrics() == 3
        assert _documents(engine) == ["**Artist:** x\nv2", "line\nline 2", "v2"]
        assert len(caplog.records) == 1
        assert "Unknown.md" in caplog.text

    def test_reindex_reports_old_records_it_cannot_assign(self, tmp_path, caplog):
        _legacy_index(tmp_path, Gone="gone")
        engine = _engine(tmp_path, _write(tmp_path / "a", New="new"))
        engine.index_lyrics(force=True)
        assert _documents(engine) == ["gone", "new"]
        assert "Gone.md" in caplog.text

    def test_an_interrupted_replacement_is_finished_by_the_next_run(self, tmp_path, monkeypatch):
        _legacy_index(tmp_path, Old="old text")
        folder = _write(tmp_path / "a", Old="old text", Long="\n".join(["x" * 700] * 3))
        engine = _engine(tmp_path, folder)
        engine.index_lyrics()
        _legacy_index(tmp_path, Old="old text")
        _write(folder, Old="new text", Long="short")
        with monkeypatch.context() as patched:
            patched.setattr(type(engine._collection), "delete", lambda *_a, **_k: None)  # killed before the clean-up
            engine.index_lyrics()
        assert engine._collection.count() > 2
        engine.index_lyrics()
        assert _documents(engine) == ["new text", "short"]

    def test_a_failing_embedder_keeps_the_old_records(self, tmp_path):
        _legacy_index(tmp_path, Love="love")
        engine = _engine(tmp_path, _write(tmp_path / "a", Love="love"), FakeEmbedder(fail=True))
        with pytest.raises(LLMError):
            engine.index_lyrics()
        assert _documents(engine) == ["love"]

    def test_an_index_of_an_unnamed_llamacpp_model_is_announced_as_unused(self, tmp_path, caplog):
        folder = _write(tmp_path / "a", Song="song")
        _engine(tmp_path, folder, FakeEmbedder("default")).index_lyrics()
        assert not caplog.text
        engine = _engine(tmp_path, folder, FakeEmbedder("bge-m3"))
        assert "unknown llama.cpp model" in caplog.text
        assert engine.index_lyrics() == 1


class TestVectorStoreErrors:
    def test_vectors_of_another_size_are_a_clear_runtime_error(self, tmp_path):
        folder = _write(tmp_path / "a", Song="song")
        _engine(tmp_path, folder).index_lyrics()
        changed = _engine(tmp_path, folder, FakeEmbedder(size=3))
        with pytest.raises(RuntimeError, match=r"--embedding-model.*--db-path"):
            changed.index_lyrics(force=True)
        with pytest.raises(RuntimeError, match=r"--embedding-model.*--db-path"):
            changed.generate("rain")
        assert _documents(changed) == ["song"]


class TestChunk:
    @pytest.mark.parametrize(
        "text",
        [
            "short\n" * 3 + "word " * 600,
            "\n".join(["x" * 300] * 12),
            "y" * 3000,
            "\n".join(["z" * 799] * 3),
            "\n".join(["a"] * 2000),
        ],
    )
    def test_no_chunk_exceeds_the_limit(self, text):
        chunks = LyricInferenceEngine._chunk(text)
        assert max(len(chunk) for chunk in chunks) <= 800
        assert sum(len(chunk) for chunk in chunks) <= 1.4 * len(text)  # neighbours share little text

    def test_nothing_is_lost(self):
        lines = [f"line number {i} of the song" for i in range(100)]
        assert set("\n".join(LyricInferenceEngine._chunk("\n".join(lines))).splitlines()) == set(lines)

    def test_neighbouring_chunks_overlap_by_short_lines(self):
        lines = [f"line number {i} of the song" for i in range(100)]
        first, second, *_ = LyricInferenceEngine._chunk("\n".join(lines))
        assert second.splitlines()[:3] == first.splitlines()[-3:]

    @pytest.mark.parametrize("text", ["", "\n", " \n \n"])
    def test_blank_text_has_no_chunks(self, text):
        assert LyricInferenceEngine._chunk(text) == []

    def test_a_leading_blank_line_is_not_a_chunk(self):
        assert all(chunk.strip() for chunk in LyricInferenceEngine._chunk("\n" + "x" * 900))

"""RAG-based lyric inference using ChromaDB + ``pyllmrouter`` for both the embeddings and the LLM.

Index the downloaded markdown lyrics once, then call ``generate()`` to
produce new lyrics about any theme in the same style. Every model call goes through
``pyllmrouter``: embeddings via :func:`apexmusic.llm.embeddings.create_app_embedder`, text generation via
:func:`apexmusic.llm.chat.create_llm`.
"""

import hashlib
import logging
import re
import textwrap
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

_MAX_CHUNK = 800
_OVERLAP_LINES = 3
_ARTIST = re.compile(r"^\*\*Artist:\*\*[ \t]*(.+)$", re.MULTILINE)  # written by the lyrics scraper


class LyricInferenceEngine:
    """Generate new lyrics via retrieval-augmented generation.

    Indexes ``.md`` lyric files into a persistent ChromaDB collection,
    retrieves the most relevant chunks for a given topic, and asks an LLM
    (any ``pyllmrouter`` provider) to write new lyrics in the same style.

    The vectors are computed by an ``pyllmrouter`` embedder (``gemini``, ``ollama`` or ``llamacpp``) and handed to
    ChromaDB explicitly. Each embedding space (provider + model) gets its **own collection**, so switching the
    embedding provider/model never mixes incompatible vectors: the new space is simply indexed on first use.

    Songs are identified by the full path of their file, so several lyric folders can share one database.

    Args:
        lyrics_dir: Folder containing ``.md`` lyric files.
        db_path: Filesystem path for the ChromaDB storage.
        embedding_provider: Embedding provider (``"ollama"``, ``"gemini"``, ``"llamacpp"``); blank = auto-detect
            (see :func:`apexmusic.llm.embeddings.create_app_embedder`).
        embedding_model: Embedding model of that provider; blank = default.
        embedder: A ready embedder (overrides the two arguments above; used by tests).
    """

    def __init__(
        self,
        lyrics_dir: str = "lyrics",
        db_path: str = ".chromadb",
        *,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        embedder=None,
    ) -> None:
        from apexmusic.llm.embeddings import create_app_embedder

        self.lyrics_dir = Path(lyrics_dir)
        self._db_path = db_path
        self.embedder = embedder or create_app_embedder(embedding_provider, embedding_model)
        self._collection = self._make_collection()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_lyrics(self, force: bool = False) -> int:
        """Bring the index up to date with the ``.md`` files in *lyrics_dir*.

        New and edited files are embedded, unchanged ones are skipped. Files that cannot be read or have no text are
        logged and skipped; a failing embedder ends the run without losing what was indexed before. Records written
        by earlier versions (which did not store the path) are replaced when a file of the same name is indexed, unless
        both name an artist and these differ. A song whose file was moved is replaced by its copy in *lyrics_dir*.

        Args:
            force: Embed every file again, and remove the songs whose file was deleted from *lyrics_dir*.

        Returns:
            Number of songs embedded.

        Raises ``RuntimeError`` when the embedder (``LLMError``) or ChromaDB fails.
        """
        with self._store_errors():
            records = self._collection.get(include=["metadatas"])
        by_path: dict[str, set[str]] = defaultdict(set)
        legacy: dict[str, set[str]] = defaultdict(set)  # by file name
        checksums: dict[str, set[object]] = defaultdict(set)
        copies: dict[tuple[str, str], set[str]] = defaultdict(set)  # paths by file name and checksum
        for record_id, meta in zip(records["ids"], records["metadatas"] or [], strict=True):
            if meta and "path" in meta:
                by_path[str(meta["path"])].add(record_id)
                checksums[str(meta["path"])].add(meta.get("sha1"))
                copies[str(meta.get("source")), str(meta.get("sha1"))].add(str(meta["path"]))
            else:
                legacy[str((meta or {}).get("source", record_id))].add(record_id)

        if force:
            self._remove_deleted_songs(by_path)

        md_files = sorted(self.lyrics_dir.glob("*.md"))
        if not md_files:
            logger.warning("No .md files found in %s", self.lyrics_dir)
            return 0

        indexed = 0
        for path in md_files:
            try:
                text = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning("Skipping unreadable lyrics file %s: %s", path, exc)
                continue
            key = str(path.resolve())
            checksum = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()
            replaced = self._take_legacy(path, text, legacy)
            if not force and checksums[key] == {checksum} and not replaced:
                continue
            chunks = self._chunk(text)
            if chunks:
                moved = [by_path[other] for other in copies[path.name, checksum] if not Path(other).exists()]
                self._replace_song(path, chunks, checksum, by_path[key].union(replaced, *moved))
                indexed += 1
            else:
                logger.warning("Skipping lyrics file without text: %s", path)
                self._delete(by_path[key])

        if indexed:
            logger.info("Indexed %d songs (%d total chunks)", indexed, self._collection.count())
        if force and legacy:
            logger.warning(
                "%d songs indexed by an earlier version have no file in %s and were kept. Index their folder too, or "
                "delete %s to start over: %s",
                len(legacy),
                self.lyrics_dir,
                self._db_path,
                ", ".join(sorted(legacy)[:10]),
            )
        return indexed

    def generate(
        self,
        topic: str,
        model: str | None = None,
        n_results: int = 5,
        backend: str | None = None,
    ) -> str:
        """Generate new song lyrics about *topic* using RAG.

        Retrieves the most relevant lyric chunks from ChromaDB, builds a
        minimal prompt, and streams the response from the selected LLM backend.

        Args:
            topic: Theme or description for the new song.
            model: Model name override for the selected provider. Falls back to the
                provider's env var (``OLLAMA_MODEL``, ``CLAUDE_MODEL``, ``GEMINI_MODEL``, ...), then
                to the application default.
            n_results: Number of context chunks to retrieve.
            backend: LLM provider (``"claude"``, ``"gemini"``, ``"ollama"``, ``"llamacpp"``, ...; see
                ``pyllmrouter``). Falls back to ``LLM_BACKEND`` / ``LLMROUTER_PROVIDER``, then to
                auto-detection of the first available provider.

        Returns:
            Generated lyrics as a plain string.

        Raises:
            RuntimeError: If the index is empty or ChromaDB fails; as ``LLMError`` when a model call fails.
        """
        count = self._collection.count()
        if count == 0:
            raise RuntimeError("ChromaDB collection is empty — run index_lyrics() first.")

        vector = self.embedder.embed_one(topic)
        with self._store_errors():
            results = self._collection.query(
                query_embeddings=[vector],  # type: ignore[arg-type]
                n_results=min(n_results, count),
            )
        docs = results["documents"]
        context = "\n\n---\n\n".join(docs[0] if docs else [])

        start = """
[professional mastering]
[high-fidelity]
[high-definition audio]
[perfect mixdown]
[perfect master]
[meticulous transient shaping]
[##autotune]
[Dolby Surround]

"""

        rules = (
            "Use SUNO 5.5 section tags (always break a line after using this tags): "
            "[Intro], [Verse], [Pre-Chorus], [Chorus], [Post-Chorus], "
            "[Bridge], [Hook], [Break], [Outro]; "
            "instrumentals tags: [Instrumental Intro], [Instrumental Break], [Guitar Solo], [Drop]; "
            "optional production notes: add a parenthetical on the line after the section tag, "
            "e.g. '(soft, breathy vocals, slow build)' or '(full band, driving beat)'; "
            "background vocals: annotate inline as (background: ooh, aah); "
            "structure: Intro - Verse - Pre-Chorus - Chorus - Verse - Chorus - Bridge - Outro; "
            "repeat [Chorus] at least twice; aim for 3-4 verses under 1500 total characters; "
            "ALWAYS put any instructions in parentheses (everything that is not tags or lyrics "
            "be in parentheses, and break a line after);"
        )

        prompt = (
            f"Study these lyric examples:\n\n{context}\n\n---\n\n"
            f"Write NEW original song lyrics about: {topic}\n"
            f"RULES: match the style; "
            f"{rules}"
            f"output lyrics and specified markups ONLY."
        )

        from apexmusic.llm.chat import create_llm

        chat = create_llm(backend, model)

        tokens: list[str] = []
        for token in chat.chat_stream(prompt):
            tokens.append(token)
        result = "".join(tokens).strip()

        result = start + result + "\n\n[End]"

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _take_legacy(self, path: Path, text: str, legacy: dict[str, set[str]]) -> set[str]:
        """Take the records of an earlier version that a file replaces out of *legacy*.

        These records do not tell their folder, so they may belong to another song of the same name.

        Args:
            path: Lyrics file.
            text: Its content.
            legacy: Ids of the old records by file name.

        Returns:
            The ids to replace; none when they are the song of another artist or the file has no text.
        """
        if path.name not in legacy or not text.strip():
            return set()
        ids = legacy[path.name]
        with self._store_errors():
            stored = self._collection.get(ids=sorted(ids), include=["documents"])["documents"] or []
        new = _ARTIST.search(text)
        old = next(filter(None, map(_ARTIST.search, stored)), None)
        if new and old and new[1].strip().casefold() != old[1].strip().casefold():
            return set()
        lines = "\n".join(text.splitlines())
        if not (new and old) and any(chunk.removeprefix("\ufeff") not in lines for chunk in stored):
            logger.warning(
                "Replacing the indexed text of %s with the different text of %s. If it was another song of the same "
                "name, index its folder again",
                path.name,
                path,
            )
        return legacy.pop(path.name)

    def _replace_song(self, path: Path, chunks: list[str], checksum: str, old_ids: set[str]) -> None:
        """Embed one song and store it in place of its earlier records.

        Args:
            path: Lyrics file.
            chunks: Its text, split.
            checksum: Checksum of the text.
            old_ids: Ids of the records to replace.
        """
        vectors = self.embedder.embed(chunks)
        key = str(path.resolve())
        prefix = hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]
        ids = [f"{prefix}_{path.stem}_{i}" for i in range(len(chunks))]
        meta = [{"source": path.name, "path": key, "sha1": checksum, "chunk": i} for i in range(len(chunks))]
        # new records first: whatever fails, the song never disappears from the index
        with self._store_errors():
            self._collection.upsert(
                documents=chunks,
                embeddings=vectors,  # type: ignore[arg-type]
                ids=ids,
                metadatas=meta,  # type: ignore[arg-type]
            )
        self._delete(old_ids - set(ids))

    def _delete(self, ids: set[str]) -> None:
        """Delete records (ChromaDB itself rejects an empty list).

        Args:
            ids: Record ids, possibly none.
        """
        if ids:
            with self._store_errors():
                self._collection.delete(ids=sorted(ids))

    def _remove_deleted_songs(self, by_path: dict[str, set[str]]) -> None:
        """Remove the songs of *lyrics_dir* whose file no longer exists.

        Nothing is removed when the folder itself is missing (unplugged drive, mistyped path).

        Args:
            by_path: Record ids by the full path of their file.
        """
        if not self.lyrics_dir.is_dir():
            return
        folder = self.lyrics_dir.resolve()
        gone = [key for key in by_path if Path(key).parent == folder and not Path(key).exists()]
        if gone:
            self._delete(set().union(*(by_path[key] for key in gone)))
            logger.info("Removed %d songs whose file was deleted", len(gone))

    @contextmanager
    def _store_errors(self) -> Iterator[None]:
        """Turn ChromaDB errors into a ``RuntimeError`` that tells what to do.

        Yields:
            Nothing.

        Raises:
            RuntimeError: If ChromaDB fails inside the block.
        """
        from chromadb.errors import ChromaError

        try:
            yield
        except ChromaError as exc:
            raise RuntimeError(
                f"ChromaDB failed for embeddings {self.embedder.signature}: {exc}. If the model behind that name has "
                f"changed, name it with --embedding-model or use another --db-path (now {self._db_path})."
            ) from exc

    def _make_collection(self):  # type: ignore[return]
        """Create or open the ChromaDB collection of this embedder's vector space.

        ChromaDB gets no embedding function: vectors are always supplied explicitly (computed by ``pyllmrouter``),
        so a collection can never be queried with vectors from another model.
        """
        import chromadb

        from apexmusic.llm.embeddings import UNNAMED_LLAMACPP_SIGNATURE, collection_name

        name = collection_name(self.embedder.signature)
        logger.info("Using ChromaDB collection '%s' for embeddings %s", name, self.embedder.signature)
        with self._store_errors():
            client = chromadb.PersistentClient(path=self._db_path)
            collection = client.get_or_create_collection(
                name=name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
            unnamed = collection_name(UNNAMED_LLAMACPP_SIGNATURE)
            if (
                self.embedder.signature.startswith("llamacpp:")
                and collection.count() == 0
                and unnamed in {existing.name for existing in client.list_collections()} - {name}
            ):
                logger.warning(
                    "The existing index was made with an unknown llama.cpp model and is not used with %s: "
                    "every lyrics folder has to be indexed once more",
                    self.embedder.signature,
                )
        return collection

    @staticmethod
    def _chunk(text: str, max_chars: int = _MAX_CHUNK) -> list[str]:
        """Split *text* into chunks that fit the embedding limit.

        Neighbouring chunks share up to three lines, as long as these are short.

        Args:
            text: Content of a lyrics file.
            max_chars: Maximum length of a chunk; longer lines are wrapped.

        Returns:
            The chunks that contain text; empty for a blank file.
        """
        lines: list[str] = []
        for line in text.splitlines():
            lines += textwrap.wrap(line, max_chars) if len(line) > max_chars else [line]

        chunks: list[str] = []
        current: list[str] = []
        size = 0  # of the current chunk, line ends included
        for line in lines:
            if current and size + len(line) > max_chars:
                chunks.append("\n".join(current))
                room = min(max_chars // 4, max_chars - len(line))
                previous, current, size = current[-_OVERLAP_LINES:], [], 0
                while previous and size + len(previous[-1]) + 1 <= room:
                    current.insert(0, previous.pop())
                    size += len(current[0]) + 1
            current.append(line)
            size += len(line) + 1
        chunks.append("\n".join(current))
        return [chunk for chunk in chunks if chunk.strip()]

"""RAG-based lyric inference using ChromaDB + ``pyllmrouter`` for both the embeddings and the LLM.

Index the downloaded markdown lyrics once, then call ``generate()`` to
produce new lyrics about any theme in the same style. Every model call goes through
``pyllmrouter``: embeddings via :func:`apexmusic.llm.embeddings.create_app_embedder`, text generation via
:func:`apexmusic.llm.chat.create_llm`.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_MAX_CHUNK = 800
_OVERLAP_LINES = 3


class LyricInferenceEngine:
    """Generate new lyrics via retrieval-augmented generation.

    Indexes ``.md`` lyric files into a persistent ChromaDB collection,
    retrieves the most relevant chunks for a given topic, and asks an LLM
    (any ``pyllmrouter`` provider) to write new lyrics in the same style.

    The vectors are computed by an ``pyllmrouter`` embedder (``gemini``, ``ollama`` or ``llamacpp``) and handed to
    ChromaDB explicitly. Each embedding space (provider + model) gets its **own collection**, so switching the
    embedding provider/model never mixes incompatible vectors: the new space is simply indexed on first use.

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
        """Index all ``.md`` files in *lyrics_dir* into ChromaDB.

        Args:
            force: Delete and re-embed documents that already exist.

        Returns:
            Number of songs newly indexed.
        """
        md_files = sorted(self.lyrics_dir.glob("*.md"))
        if not md_files:
            logger.warning("No .md files found in %s", self.lyrics_dir)
            return 0

        existing_ids: set[str] = set(self._collection.get()["ids"])
        indexed = 0

        for path in md_files:
            doc_id = path.stem
            chunks = self._chunk(path.read_text(encoding="utf-8"))
            ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
            meta = [{"source": path.name, "chunk": i} for i in range(len(chunks))]

            if any(i in existing_ids for i in ids):
                if not force:
                    continue
                stale = [i for i in existing_ids if i.startswith(f"{doc_id}_")]
                if stale:
                    self._collection.delete(ids=stale)

            self._collection.add(
                documents=chunks,
                embeddings=self.embedder.embed(chunks),  # type: ignore[arg-type]
                ids=ids,
                metadatas=meta,  # type: ignore[arg-type]
            )
            indexed += 1

        if indexed:
            logger.info("Indexed %d songs (%d total chunks)", indexed, self._collection.count())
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
        """
        count = self._collection.count()
        if count == 0:
            raise RuntimeError("ChromaDB collection is empty — run index_lyrics() first.")

        results = self._collection.query(
            query_embeddings=[self.embedder.embed_one(topic)],  # type: ignore[arg-type]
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

    def _make_collection(self):  # type: ignore[return]
        """Create or open the ChromaDB collection of this embedder's vector space.

        ChromaDB gets no embedding function: vectors are always supplied explicitly (computed by ``pyllmrouter``),
        so a collection can never be queried with vectors from another model.
        """
        import chromadb

        from apexmusic.llm.embeddings import collection_name

        client = chromadb.PersistentClient(path=self._db_path)
        name = collection_name(self.embedder.signature)
        logger.info("Using ChromaDB collection '%s' for embeddings %s", name, self.embedder.signature)
        return client.get_or_create_collection(
            name=name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _chunk(text: str, max_chars: int = _MAX_CHUNK) -> list[str]:
        """Split *text* into overlapping chunks that fit the embedding limit."""
        lines = text.splitlines()
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for line in lines:
            if current_len + len(line) > max_chars and current:
                chunks.append("\n".join(current))
                current = current[-_OVERLAP_LINES:]
                current_len = sum(len(ln) for ln in current)
            current.append(line)
            current_len += len(line)

        if current:
            chunks.append("\n".join(current))
        return chunks or [text[:max_chars]]

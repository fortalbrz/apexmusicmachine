"""RAG-based lyric inference using ChromaDB + local Ollama.

Index the downloaded markdown lyrics once, then call ``generate()`` to
produce new lyrics about any theme in the same style.
"""

import logging
import os
from pathlib import Path

from apexmusic.constants import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_OLLAMA_EMBEDDING,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_SERVER,
)

logger = logging.getLogger(__name__)

_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", DEFAULT_OLLAMA_EMBEDDING)
_OLLAMA_SERVER = os.environ.get("OLLAMA_SERVER", DEFAULT_OLLAMA_SERVER)
_COLLECTION = "lyrics"
_MAX_CHUNK = 800
_OVERLAP_LINES = 3


class LyricInferenceEngine:
    """Generate new lyrics via retrieval-augmented generation.

    Indexes ``.md`` lyric files into a persistent ChromaDB collection,
    retrieves the most relevant chunks for a given topic, and asks a
    local Ollama model to write new lyrics in the same style.

    Args:
        lyrics_dir: Folder containing ``.md`` lyric files.
        db_path: Filesystem path for the ChromaDB storage.
    """

    def __init__(self, lyrics_dir: str = "lyrics", db_path: str = ".chromadb") -> None:
        self.lyrics_dir = Path(lyrics_dir)
        self._db_path = db_path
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

            self._collection.add(documents=chunks, ids=ids, metadatas=meta)  # type: ignore[arg-type]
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
            model: Model name override. For Ollama, falls back to ``OLLAMA_MODEL``
                env; for Claude, falls back to ``CLAUDE_MODEL`` env.
            n_results: Number of context chunks to retrieve.
            backend: LLM backend to use — ``"ollama"`` (default) or ``"claude"``.
                Falls back to ``LLM_BACKEND`` env var, then ``"ollama"``.

        Returns:
            Generated lyrics as a plain string.
        """
        selected_backend = backend or os.environ.get("LLM_BACKEND", "ollama")
        count = self._collection.count()
        if count == 0:
            raise RuntimeError("ChromaDB collection is empty — run index_lyrics() first.")

        results = self._collection.query(
            query_texts=[topic],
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

        if selected_backend == "claude":
            from apexmusic.llm.chat import ClaudeChat

            claude_model = model or os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
            chat = ClaudeChat(model=claude_model)
        else:
            from apexmusic.llm.chat import OllamaChat

            llm_model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
            chat = OllamaChat(model=llm_model)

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
        """Create or open the ChromaDB collection with Ollama embeddings."""
        import chromadb
        from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

        client = chromadb.PersistentClient(path=self._db_path)
        embed_fn = OllamaEmbeddingFunction(
            url=f"{_OLLAMA_SERVER}/api/embeddings",
            model_name=_EMBED_MODEL,
        )
        return client.get_or_create_collection(
            name=_COLLECTION,
            embedding_function=embed_fn,  # type: ignore[arg-type]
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

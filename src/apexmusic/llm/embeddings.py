"""Text embeddings for Apex Music Machine — a thin layer over the ``pyllmrouter`` package.

Embeddings follow the same rules as chat (see :mod:`apexmusic.llm.chat`): provider precedence is the
explicit ``--embedding-provider`` → ``EMBEDDING_BACKEND`` → ``LLMROUTER_EMBEDDING_PROVIDER`` →
**auto-detection** over the providers that can embed text (``gemini``, ``ollama``, ``llamacpp`` in
that order), which only runs when nothing is set. Anthropic, Codex, Antigravity and the Claude Agent
SDK have no embeddings API and are never used for embeddings.

Vectors of different providers/models live in different spaces, so every embedding space gets its
own ChromaDB collection (see :func:`collection_name`).
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from pyllmrouter import BaseEmbedder, Provider, create_embedder

from apexmusic.constants import DEFAULT_OLLAMA_EMBEDDING

__all__ = [
    "APEX_DEFAULT_EMBEDDING_MODELS",
    "LEGACY_COLLECTION",
    "LEGACY_SIGNATURE",
    "collection_name",
    "create_app_embedder",
]

#: Per-provider embedding model defaults of this application (below ``OLLAMA_EMBED_MODEL`` etc.).
APEX_DEFAULT_EMBEDDING_MODELS: dict[Provider, str] = {Provider.OLLAMA: DEFAULT_OLLAMA_EMBEDDING}

#: Collection used before embeddings went through pyllmrouter: always Ollama ``qwen3-embedding:4b``.
LEGACY_COLLECTION = "lyrics"
LEGACY_SIGNATURE = f"{Provider.OLLAMA.value}:{DEFAULT_OLLAMA_EMBEDDING}"

_MAX_NAME = 63  # ChromaDB limit for collection names


def create_app_embedder(provider: str | None = None, model: str | None = None, **kwargs: Any) -> BaseEmbedder:
    """Create the embedder for the given (or auto-detected) provider.

    Provider precedence: explicit ``provider`` → ``EMBEDDING_BACKEND`` → ``LLMROUTER_EMBEDDING_PROVIDER`` →
    auto-detection (only when nothing is set). Model precedence: explicit ``model`` → the provider's
    ``*_EMBED_MODEL`` variable (``OLLAMA_EMBED_MODEL``, ``GEMINI_EMBED_MODEL``, …) →
    :data:`APEX_DEFAULT_EMBEDDING_MODELS` → the provider's own default.

    Failures (unknown provider, a provider without embeddings, nothing detected) raise ``LLMError`` subclasses.

    Args:
        provider: Provider name or alias; blank = not set.
        model: Embedding model for the selected provider; blank = default.
        **kwargs: Provider-specific options (e.g. ``base_url``, ``batch_size``).

    Returns:
        A ready embedder (``BaseEmbedder``).
    """
    name = (provider or "").strip() or os.environ.get("EMBEDDING_BACKEND", "").strip() or None
    return create_embedder(name, (model or "").strip() or None, default_models=APEX_DEFAULT_EMBEDDING_MODELS, **kwargs)


def collection_name(signature: str) -> str:
    """Name the ChromaDB collection that holds vectors of one embedding space.

    The previous default space (Ollama ``qwen3-embedding:4b``) keeps the legacy name ``lyrics`` so existing
    indexes are reused; every other space gets ``lyrics__<slug>-<hash>`` (valid ChromaDB name, collision-free).

    Args:
        signature: ``BaseEmbedder.signature`` (``"ollama:qwen3-embedding:4b"``).

    Returns:
        The collection name.
    """
    if signature == LEGACY_SIGNATURE:
        return LEGACY_COLLECTION
    slug = re.sub(r"[^A-Za-z0-9]+", "-", signature).strip("-")
    digest = hashlib.sha1(signature.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    prefix = "lyrics__"
    room = _MAX_NAME - len(prefix) - len(digest) - 1
    return f"{prefix}{slug[:room].rstrip('-')}-{digest}"

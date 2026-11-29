#!/usr/bin/env python3
"""Chat interface for language models — a thin layer over the ``llmrouter`` package.

_ __ ____  _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package

All provider logic lives in `llmrouter <https://github.com/fortalbrz/llmrouter>`_, which offers
eight interchangeable backends (priority order used for auto-detection):

1. ``claude-agent-token`` — Claude Agent SDK with ``CLAUDE_CODE_OAUTH_TOKEN``
2. ``claude-agent-login`` — Claude Agent SDK with the interactive ``claude`` CLI login
3. ``anthropic`` — Claude API with ``ANTHROPIC_API_KEY`` (alias ``claude``)
4. ``gemini`` — Gemini API with ``GEMINI_API_KEY`` (``google-genai``)
5. ``antigravity`` — Antigravity CLI (``agy``) signed in with a Google account (subprocess)
6. ``codex`` — OpenAI Codex (official Python SDK / CLI) on a ChatGPT plan
7. ``ollama`` — local Ollama server
8. ``llamacpp`` — local llama.cpp ``llama-server`` (``--jinja``)

This module only adds the application defaults and the ``LLM_BACKEND`` legacy variable.
Call :func:`create_llm` everywhere instead of instantiating a provider class.

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

from __future__ import annotations

import os
from typing import Any

from llmrouter import BaseChat as AbstractChat, LLMError, OllamaChat, Provider, create_chat

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL

__all__ = ["APEX_DEFAULT_MODELS", "AbstractChat", "LLMError", "OllamaChat", "create_llm"]

#: Per-provider model defaults of this application. They rank **below** the ``CLAUDE_MODEL`` /
#: ``OLLAMA_MODEL`` environment variables and below an explicit ``--model``.
#: Providers that are not listed (Agent SDK, Gemini, llama.cpp) use their own defaults.
APEX_DEFAULT_MODELS: dict[Provider, str] = {
    Provider.ANTHROPIC: DEFAULT_CLAUDE_MODEL,
    Provider.OLLAMA: DEFAULT_OLLAMA_MODEL,
}


def create_llm(provider: str | None = None, model: str | None = None, **kwargs: Any) -> AbstractChat:
    """Create the chat backend for the given (or auto-detected) provider.

    Provider precedence: explicit ``provider`` (``--provider`` / ``--backend``) →
    ``LLM_BACKEND`` → ``LLMROUTER_PROVIDER`` → **auto-detection** over all providers in
    priority order. Auto-detection runs only when no provider is set anywhere.

    Model precedence: explicit ``model`` → provider env var (``CLAUDE_MODEL``, ``OLLAMA_MODEL``,
    ``GEMINI_MODEL``, …) → :data:`APEX_DEFAULT_MODELS` → the provider's own default.

    Args:
        provider: Provider name or alias (``"claude"`` means the Anthropic API); blank = not set.
        model: Model identifier for the selected provider; blank = default.
        **kwargs: Provider-specific options (e.g. ``base_url`` for Ollama).

    Returns:
        A ready chat instance (``AbstractChat``).

    Failures (unknown or unusable provider, nothing detected) raise ``LLMError`` subclasses.
    """
    name = (provider or "").strip() or os.environ.get("LLM_BACKEND", "").strip() or None
    return create_chat(name, (model or "").strip() or None, default_models=APEX_DEFAULT_MODELS, **kwargs)

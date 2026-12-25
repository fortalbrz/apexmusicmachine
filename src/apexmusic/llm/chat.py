#!/usr/bin/env python3
"""Chat interface for language models — a thin layer over the ``pyllmrouter`` package.

_ __ ____  _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

Apex Music Machine package

All provider logic lives in `pyllmrouter <https://github.com/fortalbrz/pyllmrouter>`_, which offers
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

The user's own router configuration (``~/.llmrouter/config.toml``, ``LLMROUTER_*`` variables) stays in force:

* ``[router] failover`` / ``switch_on_quota`` (``LLMROUTER_SWITCH_ON_QUOTA``) make :func:`create_llm` return a
  ``RouterChat``, whose ``model`` is ``""``. With ``switch_on_quota`` a conversation started on a local model moves to
  another, possibly cloud, provider when a token limit is hit: leave it off to keep the text on this machine.
* Web search is the exception: it is off here whatever the configuration says (see :func:`create_llm`).

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

from __future__ import annotations

import os
from typing import Any

from pyllmrouter import (
    BaseChat as AbstractChat,
    LLMError,
    Provider,
    RouterChat,
    create_chat,
    get_chat_class,
    load_config,
)

from apexmusic.constants import DEFAULT_CLAUDE_MODEL, DEFAULT_OLLAMA_MODEL

__all__ = ["APEX_DEFAULT_MODELS", "AbstractChat", "LLMError", "create_llm"]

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

    Web search is off unless the caller asks for it: the prompts of this application (lyrics, JSON plans) must not be
    sent to a search engine nor answered from its results. ``web_search=None`` applies the user's own setting
    (``LLMROUTER_WEB_SEARCH`` or the configuration file), which suits an interactive chat.

    Args:
        provider: Provider name or alias (``"claude"`` means the Anthropic API); blank = not set.
        model: Model identifier for the selected provider; blank = default.
        **kwargs: ``web_search`` (``True``, ``False`` or ``None``, default ``False``) and provider-specific options
            (e.g. ``base_url`` for Ollama).

    Returns:
        A ready chat instance (``AbstractChat``).

    Raises:
        LLMError: For an unknown or unusable provider, when nothing is detected (all as subclasses), or when a model
            is given without a provider while failover is enabled.
    """
    name = (provider or "").strip() or os.environ.get("LLM_BACKEND", "").strip() or None
    model = (model or "").strip() or None
    web_search = kwargs.pop("web_search", False)

    # The routers of pyllmrouter 0.4.7 have three gaps, closed here: they rank default_models above the provider's
    # model variable and configuration, drop `model` in failover mode, and do not pass web_search to the first provider.
    config = load_config()
    defaults = {
        p: default
        for p, default in APEX_DEFAULT_MODELS.items()
        if not config.settings_for(p).model
        and not any(os.environ.get(v, "").strip() for v in get_chat_class(p).model_env)
    }
    chat = create_chat(name, model, default_models=defaults, web_search=web_search, **kwargs)
    if isinstance(chat, RouterChat):
        if model and not chat.quota_only:
            raise LLMError(
                f"Model '{model}' needs a provider (--provider) because failover between providers is enabled"
            )
        if web_search is not None:
            for candidate in chat._instances.values():
                candidate.web_search = web_search
    return chat

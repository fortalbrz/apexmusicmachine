"""Shared pytest fixtures."""

import pytest

# Variables that change LLM backend/model/credential resolution. Tests must never
# depend on (or leak, via assertion output) whatever the developer has exported.
_LLM_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_TOKEN",
    "CLAUDE_MODEL",
    "OLLAMA_MODEL",
    "LLM_BACKEND",
    "LLMROUTER_PROVIDER",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "OLLAMA_SERVER",
    "OLLAMA_HOST",
    "LLAMACPP_SERVER",
    "LLAMACPP_MODEL",
    "AGY_CLI_PATH",
    "AGY_CLI_MODEL",
    "CODEX_CLI_PATH",
    "CODEX_MODEL",
    "CODEX_HOME",
)


@pytest.fixture
def _isolated_llm_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove LLM-related environment variables for the duration of each test.

    Applied to every test through ``usefixtures`` in ``pyproject.toml``.
    """
    for name in _LLM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

"""Shared pytest fixtures."""

import os

# Must be set before apexmusic / pyllmrouter are imported: both load .env files at import time.
os.environ["LLMROUTER_LOAD_ENV"] = "0"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
# A developer's apexmusic.toml must not change the tests (or send them to a remote GPU).
os.environ["APEXMUSIC_CONFIG"] = "off"

from pathlib import Path

import pytest

# Variables that change LLM backend/model/credential resolution. Tests must never
# depend on (or leak, via assertion output) whatever the developer has exported.
_LLM_ENV_PREFIXES = (
    "LLMROUTER_",
    "CLAUDE_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "AGY_",
    "CODEX_",
    "OLLAMA_",
    "LLAMACPP_",
    "OPENAI_",
    "DIFFUSERS_",
    "APEXMUSIC_",
    "SUNO_",
    "YOUTUBE_",
    "GENIUS_",
)
_LLM_ENV_VARS = ("LLM_BACKEND", "EMBEDDING_BACKEND", "AI_GATEWAY_API_KEY", "BOTS_FILE")


@pytest.fixture
def _isolated_llm_environment(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Remove LLM-related environment variables and the user's router configuration for the duration of each test.

    Applied to every test through ``usefixtures`` in ``pyproject.toml``. Tests marked ``live`` keep the real
    environment.
    """
    if request.node.get_closest_marker("live"):
        return
    for name in list(os.environ):
        if name.upper().startswith(_LLM_ENV_PREFIXES) or name.upper() in _LLM_ENV_VARS:
            monkeypatch.delenv(name)
    monkeypatch.setenv("APEXMUSIC_CONFIG", "off")
    home: Path = tmp_path_factory.mktemp("llmrouter")
    monkeypatch.setenv("LLMROUTER_HOME", str(home))
    monkeypatch.setenv("LLMROUTER_CONFIG", str(home / "config.toml"))

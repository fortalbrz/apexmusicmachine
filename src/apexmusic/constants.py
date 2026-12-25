"""Default configuration constants for Apex Music Machine."""

import os
from pathlib import Path

DEFAULT_OLLAMA_MODEL = "qwen3.5:9b-q4_K_M"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"

DEFAULT_OLLAMA_EMBEDDING = "qwen3-embedding:4b"

#: Image backend used when nothing else selects one (``--provider``, ``LLMROUTER_IMAGE_PROVIDER``, router config file).
DEFAULT_IMAGE_PROVIDER = "diffusers"

_LEGACY_HOME = Path("d:/dev/bots/apex")


def _home() -> Path:
    """Folder of the default lyrics, index and output folders.

    Returns:
        ``APEXMUSIC_HOME``, else the original data folder when this machine has it, else the working directory.
    """
    configured = os.environ.get("APEXMUSIC_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    return _LEGACY_HOME if _LEGACY_HOME.is_dir() else Path()


DEFAULT_SAMPLE_LYRICS_DIR = str(_home() / "lyrics")
DEFAULT_VECTORDB_DIR = str(_home() / ".chromadb")

DEFAULT_OUTPUT_DIR = str(_home() / "output")
DEFAULT_OUTPUT_LYRICS_DIR = str(Path(DEFAULT_OUTPUT_DIR) / "lyrics")

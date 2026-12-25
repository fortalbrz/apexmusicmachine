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


def _folder(variable: str, name: str) -> str:
    """Choose a default folder.

    Args:
        variable: Environment variable that names it.
        name: Its name inside the home folder otherwise.

    Returns:
        The path.
    """
    configured = os.environ.get(variable, "").strip()
    return str(Path(configured).expanduser() if configured else _home() / name)


DEFAULT_SAMPLE_LYRICS_DIR = _folder("APEXMUSIC_LYRICS_DIR", "lyrics")
DEFAULT_VECTORDB_DIR = _folder("APEXMUSIC_INDEX_DIR", ".chromadb")

DEFAULT_OUTPUT_DIR = _folder("APEXMUSIC_OUTPUT_DIR", "output")
DEFAULT_OUTPUT_LYRICS_DIR = str(Path(DEFAULT_OUTPUT_DIR) / "lyrics")

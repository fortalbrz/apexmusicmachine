"""Small helpers shared by the command line and the processing modules."""

import re

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


def safe_filename(title: str | None, default: str = "sample", max_length: int = 100) -> str:
    """Turn an arbitrary (LLM-generated) title into a safe file name stem.

    Removes characters that are illegal on Windows, collapses whitespace to underscores, strips trailing
    dots/underscores, caps the length, and avoids reserved device names (``CON``, ``NUL``, ...).

    Args:
        title: Raw title; may be empty or ``None`` when generation failed.
        default: Name used when nothing usable remains.
        max_length: Maximum length of the returned stem.

    Returns:
        A non-empty file name stem without an extension added.
    """
    cleaned = _INVALID_FILENAME_CHARS.sub("", title or "")
    cleaned = re.sub(r"\s+", "_", cleaned.strip())[:max_length].rstrip("._")
    if not cleaned:
        return default
    if cleaned.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES:
        return f"_{cleaned}"
    return cleaned


def parse_duration(value: object) -> float:
    """Parse a song duration into seconds.

    Args:
        value: A number of seconds, or text as ``"ss"``, ``"mm:ss"`` or ``"hh:mm:ss"``.

    Returns:
        The duration in seconds.

    Raises:
        ValueError: If the value is not a positive duration.
    """
    match = re.fullmatch(r"(?:(?:(\d+):)?(\d+):)?(\d+(?:\.\d+)?)", str(value).strip())
    seconds = 0.0
    if match is not None:
        hours, minutes, rest = (float(part or 0) for part in match.groups())
        seconds = hours * 3600 + minutes * 60 + rest
    if seconds <= 0:
        raise ValueError(f"invalid duration {value!r}: use seconds, mm:ss or hh:mm:ss")
    return seconds


def parse_size(size: str) -> tuple[int, int]:
    """Parse ``"WIDTHxHEIGHT"``.

    Args:
        size: Text such as ``"832x480"``.

    Returns:
        ``(width, height)``.

    Raises:
        ValueError: If the text is not two positive integers joined by ``x``.
    """
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", size)
    if match is None or 0 in {int(match[1]), int(match[2])}:
        raise ValueError(f"invalid size {size!r}: use WIDTHxHEIGHT, e.g. 832x480")
    return int(match[1]), int(match[2])

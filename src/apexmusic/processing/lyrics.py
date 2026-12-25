"""Lyrics scraper — downloads band lyrics as markdown files.

Uses the Genius API when ``GENIUS_API_KEY`` is set, otherwise (or when Genius rejects the request) AZLyrics,
and lyrics.ovh when AZLyrics cannot be read.
"""

import logging
import os
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}
_GENIUS_API = "https://api.genius.com"
_MAX_RETRIES = 5
_BACKOFF_FACTOR = 3  # waits 3, 6, 12, 24, 48 s between retries
_MAX_FAILURES = 3  # lyrics.ovh: failed requests in a row before giving up
_MAX_STEM = 100
_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class _BlockedError(Exception):
    """AZLyrics answered with its access check instead of the requested page."""


def _strip_accents(text: str) -> str:
    """Remove the combining marks (``"Motörhead"`` -> ``"Motorhead"``).

    Args:
        text: Any text.

    Returns:
        The decomposed text without combining marks.
    """
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _norm(name: str) -> str:
    """Reduce an artist name to what matters when two spellings are compared.

    Args:
        name: Artist name.

    Returns:
        Letters and digits only, without accents and case; symbol-only names (``"!!!"``) are kept as they are.
    """
    return "".join(c for c in _strip_accents(name).casefold() if c.isalnum()) or name.strip()


def _same_artist(left: str, right: str) -> bool:
    """Compare two artist names, with or without their leading article (``"Beatles"``, ``"The Beatles"``).

    Args:
        left: Artist name.
        right: Artist name.

    Returns:
        ``True`` when both name the same artist.
    """
    left, right = (re.sub(r"^the\s+(?=\S)", "", name.strip(), flags=re.IGNORECASE) for name in (left, right))
    return _norm(left) == _norm(right)


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(_HEADERS)
    retry = Retry(
        total=_MAX_RETRIES,
        connect=_MAX_RETRIES,
        read=_MAX_RETRIES,
        backoff_factor=_BACKOFF_FACTOR,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class LyricsScraper:
    """Downloads all lyrics for a band and saves them as markdown files.

    Args:
        output_dir: Directory where ``.md`` files are written.
        delay: Polite delay in seconds between HTTP requests.
    """

    def __init__(self, output_dir: str = "lyrics", delay: float = 1.5) -> None:
        self.output_dir = Path(output_dir)
        self.delay = delay
        self._token = os.environ.get("GENIUS_API_KEY", "")
        self._session = _make_session()
        self._saved_stems: set[str] = set()  # file names written in this run

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def download_band_lyrics(self, band_name: str) -> list[Path]:
        """Download every song's lyrics for *band_name* and save as markdown.

        Args:
            band_name: Artist or band name to search for.

        Returns:
            List of paths to saved markdown files (empty on total failure).
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._saved_stems.clear()
        if self._token:
            logger.info("Using Genius API for '%s'", band_name)
            return self._download_genius(band_name)
        logger.info("No GENIUS_API_KEY — falling back to AZLyrics for '%s'", band_name)
        return self._download_azlyrics(band_name)

    # ------------------------------------------------------------------
    # Genius API path
    # ------------------------------------------------------------------

    def _download_genius(self, band_name: str) -> list[Path]:
        headers = {"Authorization": f"Bearer {self._token}"}
        try:
            artist_id = self._genius_artist_id(band_name, headers)
        except requests.RequestException as exc:
            logger.warning("Genius search failed (%s) — falling back to AZLyrics", exc)
            return self._download_azlyrics(band_name)
        if artist_id is None:
            logger.error("Artist '%s' not found on Genius", band_name)
            return []

        saved: list[Path] = []
        page: int | None = 1
        while page is not None:
            try:
                resp = self._session.get(
                    f"{_GENIUS_API}/artists/{artist_id}/songs",
                    headers=headers,
                    params={"page": page, "per_page": 20, "sort": "popularity"},
                    timeout=15,
                )
                resp.raise_for_status()
                data = resp.json().get("response", {})
            except requests.RequestException as exc:
                logger.warning("Genius song list stopped at page %d: %s", page, exc)
                break
            for song in data.get("songs", []):
                url = song.get("url", "")
                title = song.get("title", "untitled")
                if url:
                    path = self._scrape_genius_page(title, url, band_name)
                    if path:
                        saved.append(path)
                time.sleep(self.delay)
            page = data.get("next_page")

        return saved

    def _genius_artist_id(self, band_name: str, headers: dict) -> int | None:
        """Return Genius artist ID for *band_name*, or ``None`` if not found."""
        resp = self._session.get(
            f"{_GENIUS_API}/search",
            headers=headers,
            params={"q": band_name},
            timeout=15,
        )
        resp.raise_for_status()
        hits = resp.json().get("response", {}).get("hits", [])
        artists = [hit.get("result", {}).get("primary_artist", {}) for hit in hits]
        wanted = _norm(band_name)
        for artist in artists:
            if _norm(artist.get("name", "")) == wanted:
                return artist["id"]
        for artist in artists:
            if wanted and wanted in _norm(artist.get("name", "")):
                logger.warning("No exact match for '%s' on Genius — using '%s'", band_name, artist["name"])
                return artist["id"]
        return None

    def _scrape_genius_page(self, title: str, url: str, artist: str) -> Path | None:
        """Scrape lyrics from a Genius song page and return the saved path."""
        try:
            resp = self._session.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("HTTP error scraping '%s': %s", title, exc)
            return None

        soup = BeautifulSoup(resp.text, "html.parser")
        containers = soup.find_all("div", attrs={"data-lyrics-container": "true"})
        if not containers:
            logger.debug("No lyrics container found for '%s'", title)
            return None

        parts: list[str] = []
        for container in containers:
            for tag in container.find_all(None, {"data-exclude-from-selection": "true"}):
                tag.decompose()  # contributors, translations menu and song description
            for br in container.find_all("br"):
                br.replace_with("\n")
            parts.append(container.get_text())

        lyrics = "\n".join(parts).strip()
        if not lyrics:
            logger.debug("The Genius page of '%s' has no lyrics", title)
            return None
        return self._write_markdown(title, artist, lyrics)

    # ------------------------------------------------------------------
    # AZLyrics fallback
    # ------------------------------------------------------------------

    def _download_azlyrics(self, band_name: str) -> list[Path]:
        slug = re.sub(r"[^a-z0-9]", "", _strip_accents(band_name).lower())
        if not slug:
            logger.info("'%s' has no AZLyrics address — using lyrics.ovh", band_name)
            return self._download_lyricsovh(band_name)
        url = f"https://www.azlyrics.com/{slug[0]}/{slug}.html"
        try:
            resp = self._session.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException:
            logger.exception("Failed to fetch AZLyrics page for '%s'", band_name)
            return self._download_lyricsovh(band_name)

        if self._is_azlyrics_block(resp):
            logger.warning("AZLyrics is blocking requests — falling back to lyrics.ovh")
            return self._download_lyricsovh(band_name)

        soup = BeautifulSoup(resp.text, "html.parser")
        links = [a for a in soup.find_all("a", href=True) if "/lyrics/" in a["href"]]

        if not links:
            logger.warning("No song links found on AZLyrics — falling back to lyrics.ovh")
            return self._download_lyricsovh(band_name)

        saved: list[Path] = []
        for anchor in links:
            title = anchor.get_text(strip=True)
            href: str = str(anchor["href"])
            song_url = f"https://www.azlyrics.com{href}" if href.startswith("/") else href
            try:
                path = self._scrape_azlyrics_page(title, song_url, band_name)
            except _BlockedError:
                logger.warning("AZLyrics is blocking requests — using lyrics.ovh for the remaining songs")
                return saved + self._download_lyricsovh(band_name)
            if path:
                saved.append(path)
            time.sleep(self.delay)

        return saved

    @staticmethod
    def _is_azlyrics_block(resp: requests.Response) -> bool:
        """Tell whether AZLyrics returned its access check (HTTP 200) instead of the page.

        Args:
            resp: Response of an AZLyrics request.

        Returns:
            ``True`` for the access check.
        """
        text = resp.text.lower()
        return (
            urlparse(resp.url).hostname == "b.azlyrics.com"
            or "unusual activity from your ip" in text
            or "request for access" in text
        )

    def _scrape_azlyrics_page(self, title: str, url: str, artist: str) -> Path | None:
        """Scrape a single AZLyrics song page.

        Args:
            title: Song title.
            url: Song page.
            artist: Band name written to the file.

        Returns:
            The saved path, or ``None`` when the page has no lyrics.

        Raises:
            _BlockedError: If AZLyrics refuses to serve the page.
        """
        try:
            resp = self._session.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("HTTP error scraping AZLyrics '%s': %s", title, exc)
            return None

        if self._is_azlyrics_block(resp):
            raise _BlockedError(url)

        soup = BeautifulSoup(resp.text, "html.parser")
        # AZLyrics places lyrics in a class-less, id-less div after the notice div
        for div in soup.find_all("div", class_=False, id=False):
            text = div.get_text("\n").strip()
            if len(text) > 200 and "ringtone" not in text.lower():
                return self._write_markdown(title, artist, text)
        logger.debug("Lyrics not found on AZLyrics for '%s'", title)
        return None

    # ------------------------------------------------------------------
    # lyrics.ovh fallback (free, no key required)
    # ------------------------------------------------------------------

    def _download_lyricsovh(self, band_name: str) -> list[Path]:
        """Fetch lyrics via the free lyrics.ovh suggest + lyrics API."""
        saved: list[Path] = []
        failures = 0  # in a row
        found = False
        others: dict[str, None] = {}  # artists whose songs were skipped, in order
        next_url: str | None = f"https://api.lyrics.ovh/suggest/{quote(band_name, safe='')}"

        while next_url:
            try:
                resp = self._session.get(next_url, timeout=15)
                resp.raise_for_status()
                data = resp.json()
            except requests.RequestException as exc:
                logger.warning("Failed to fetch lyrics.ovh suggestions for '%s': %s", band_name, exc)
                break

            for song in data.get("data") or []:
                title = song.get("title") or ""
                artist = (song.get("artist") or {}).get("name") or band_name
                # the suggestions are a free-text search: they also list covers and songs of other artists
                if not title:
                    continue
                if not _same_artist(artist, band_name):
                    others[artist] = None
                    continue
                found = True
                try:
                    path = self._fetch_lyricsovh(title, artist, band_name)
                    failures = 0
                except requests.RequestException as exc:
                    path = None
                    failures += 1
                    logger.warning("Failed to fetch lyrics for '%s': %s", title, exc)
                    if failures >= _MAX_FAILURES:
                        logger.warning("lyrics.ovh is not answering — stopping after %d failures", failures)
                        return saved
                if path:
                    saved.append(path)
                time.sleep(self.delay)

            next_url = data.get("next")

        if others and not found:
            logger.warning(
                "lyrics.ovh lists no songs by '%s', only by other artists: %s", band_name, ", ".join(list(others)[:5])
            )
        return saved

    def _fetch_lyricsovh(self, title: str, artist: str, band_name: str) -> Path | None:
        """Fetch a single song's lyrics from lyrics.ovh and save as markdown.

        Request failures (after the retries of the session) raise ``requests.RequestException``.

        Args:
            title: Song title.
            artist: Artist name as lyrics.ovh spells it.
            band_name: Band name written to the file.

        Returns:
            The saved path, or ``None`` when lyrics.ovh does not have the song.
        """
        url = f"https://api.lyrics.ovh/v1/{quote(artist, safe='')}/{quote(title, safe='')}"
        resp = self._session.get(url, timeout=15)
        if resp.status_code == 404:
            logger.debug("Lyrics not found on lyrics.ovh for '%s'", title)
            return None
        resp.raise_for_status()
        lyrics = (resp.json().get("lyrics") or "").strip()
        return self._write_markdown(title, band_name, lyrics) if lyrics else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _write_markdown(self, title: str, artist: str, lyrics: str) -> Path | None:
        """Persist *lyrics* as a markdown file.

        Args:
            title: Song title; also names the file. Spaces are kept, so files of earlier runs are replaced
                instead of getting a renamed copy that would be indexed twice.
            artist: Band name.
            lyrics: Text of the song.

        Returns:
            The path written, or ``None`` when this run already saved that file or it cannot be written.
        """
        stem = _INVALID_FILENAME_CHARS.sub("_", title)[:_MAX_STEM]
        if stem.casefold() in self._saved_stems:
            logger.debug("Skipping '%s': '%s.md' was already saved", title, stem)
            return None
        path = self.output_dir / f"{stem}.md"
        try:
            path.write_text(f"# {title}\n\n**Artist:** {artist}\n\n---\n\n{lyrics}\n", encoding="utf-8")
        except OSError as exc:
            logger.warning("Cannot save '%s': %s", title, exc)
            return None
        self._saved_stems.add(stem.casefold())
        logger.info("Saved: %s", path)
        return path

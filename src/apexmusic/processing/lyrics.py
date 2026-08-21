"""Lyrics scraper — downloads band lyrics as markdown files.

Uses the Genius API when ``GENIUS_API_KEY`` is set, otherwise falls back
to scraping AZLyrics.
"""

import logging
import os
import re
import time
from pathlib import Path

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
        artist_id = self._genius_artist_id(band_name, headers)
        if artist_id is None:
            logger.error("Artist '%s' not found on Genius", band_name)
            return []

        saved: list[Path] = []
        page: int | None = 1
        while page is not None:
            resp = self._session.get(
                f"{_GENIUS_API}/artists/{artist_id}/songs",
                headers=headers,
                params={"page": page, "per_page": 20, "sort": "popularity"},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json().get("response", {})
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
        for hit in resp.json().get("response", {}).get("hits", []):
            artist = hit.get("result", {}).get("primary_artist", {})
            if band_name.lower() in artist.get("name", "").lower():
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
            for br in container.find_all("br"):
                br.replace_with("\n")
            parts.append(container.get_text())

        return self._write_markdown(title, artist, "\n".join(parts).strip())

    # ------------------------------------------------------------------
    # AZLyrics fallback
    # ------------------------------------------------------------------

    def _download_azlyrics(self, band_name: str) -> list[Path]:
        slug = re.sub(r"[^a-z0-9]", "", band_name.lower())
        url = f"https://www.azlyrics.com/{slug[0]}/{slug}.html"
        try:
            resp = self._session.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException:
            logger.exception("Failed to fetch AZLyrics page for '%s'", band_name)
            return self._download_lyricsovh(band_name)

        if "request for access" in resp.text.lower():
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
            path = self._scrape_azlyrics_page(title, song_url, band_name)
            if path:
                saved.append(path)
            time.sleep(self.delay)

        return saved

    def _scrape_azlyrics_page(self, title: str, url: str, artist: str) -> Path | None:
        """Scrape a single AZLyrics song page and return the saved path."""
        try:
            resp = self._session.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("HTTP error scraping AZLyrics '%s': %s", title, exc)
            return None

        soup = BeautifulSoup(resp.text, "html.parser")
        # AZLyrics places lyrics in a class-less, id-less div after the notice div
        for div in soup.find_all("div"):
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
        from urllib.parse import quote

        suggest_url = f"https://api.lyrics.ovh/suggest/{quote(band_name)}"
        saved: list[Path] = []
        next_url: str | None = suggest_url

        while next_url:
            try:
                resp = self._session.get(next_url, timeout=15)
                resp.raise_for_status()
            except requests.RequestException:
                logger.exception("Failed to fetch lyrics.ovh suggestions for '%s'", band_name)
                break

            data = resp.json()
            for song in data.get("data", []):
                title = song.get("title", "")
                artist = song.get("artist", {}).get("name", band_name)
                if not title:
                    continue
                path = self._fetch_lyricsovh(title, artist, band_name)
                if path:
                    saved.append(path)
                time.sleep(self.delay)

            next_url = data.get("next")

        return saved

    def _fetch_lyricsovh(self, title: str, artist: str, band_name: str) -> Path | None:
        """Fetch a single song's lyrics from lyrics.ovh and save as markdown."""
        from urllib.parse import quote

        url = f"https://api.lyrics.ovh/v1/{quote(artist)}/{quote(title)}"
        for attempt in range(_MAX_RETRIES + 1):
            try:
                resp = self._session.get(url, timeout=15)
                if resp.status_code == 404:
                    logger.debug("Lyrics not found on lyrics.ovh for '%s'", title)
                    return None
                resp.raise_for_status()
                break
            except requests.exceptions.ConnectionError as exc:
                if attempt == _MAX_RETRIES:
                    logger.warning("Connection error fetching '%s' after %d retries: %s", title, _MAX_RETRIES, exc)
                    return None
                wait = _BACKOFF_FACTOR * (2**attempt)
                logger.warning(
                    "Connection reset for '%s', retrying in %ds (attempt %d/%d)…",
                    title,
                    wait,
                    attempt + 1,
                    _MAX_RETRIES,
                )
                time.sleep(wait)
                self._session = _make_session()  # fresh connection pool after a reset
            except requests.RequestException as exc:
                logger.warning("HTTP error fetching lyrics for '%s': %s", title, exc)
                return None
        else:
            return None

        lyrics = resp.json().get("lyrics", "").strip()
        if not lyrics:
            return None
        return self._write_markdown(title, band_name, lyrics)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _write_markdown(self, title: str, artist: str, lyrics: str) -> Path:
        """Persist *lyrics* as a markdown file and return its path."""
        safe = re.sub(r'[\\/:*?"<>|]', "_", title)
        path = self.output_dir / f"{safe}.md"
        path.write_text(
            f"# {title}\n\n**Artist:** {artist}\n\n---\n\n{lyrics}\n",
            encoding="utf-8",
        )
        logger.info("Saved: %s", path)
        return path

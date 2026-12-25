"""Suno AI music generation via Docker gateway.

``SunoGateway`` manages the Docker container (gcui-art/suno-api).
``SunoClient`` is a thin REST client that calls the running gateway.

Environment variables:
    SUNO_COOKIE: Cookie string from an authenticated Suno session (required to start the gateway).
    SUNO_API_URL: Gateway base URL used by ``SunoClient`` (default: http://localhost:3000).
    SUNO_DOCKER_IMAGE: Image started by ``SunoGateway`` (default: gcui/suno-api:latest). The project publishes
        no image: build it once from https://github.com/gcui-art/suno-api.
"""

import logging
import os
import re
import subprocess  # noqa: S404
import time
from pathlib import Path

import requests

from apexmusic import config
from apexmusic.common import safe_filename

logger = logging.getLogger(__name__)

_DOCKER_IMAGE = "gcui/suno-api:latest"
_IMAGE_SOURCE = "https://github.com/gcui-art/suno-api"
_DEFAULT_PORT = 3000
_CONTAINER_NAME = "suno-api"
_DEFAULT_TITLE = "Generated Song"
_SUBMIT_TIMEOUT = (10, 300)  # connect, read: the gateway may take minutes to accept a job
_POLL_INTERVAL = 15  # seconds between status checks
_CHUNK = 8192


def _mentions(text: str, words: str) -> bool:
    """Tell whether *text* contains *words* as whole words (``"rap"`` is not part of ``"therapist"``).

    Args:
        text: Text to search.
        words: Non-empty text to look for.

    Returns:
        ``True`` when it occurs.
    """
    return re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text) is not None


class SunoGateway:
    """Manages a Docker container running the open-source suno-api service.

    The gateway proxies authenticated requests to Suno so the rest of the
    pipeline can use a simple local REST API.

    Args:
        port: Host port to bind (container always exposes 3000).
        cookie: Suno session cookie.  Defaults to ``SUNO_COOKIE`` env var.
        api_url: Base URL for readiness checks; ``None`` means the local container on ``port``.
    """

    def __init__(self, port: int = _DEFAULT_PORT, cookie: str = "", api_url: str | None = None) -> None:
        self.port = port
        self.cookie = cookie or os.environ.get("SUNO_COOKIE", "")
        self.api_url = (api_url or f"http://localhost:{port}").rstrip("/")
        self.image = os.environ.get("SUNO_DOCKER_IMAGE", "").strip() or _DOCKER_IMAGE

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Start the Suno API Docker container and wait until it answers.

        A gateway that already answers is left alone and keeps its cookie; stop it first to use another one. A
        container that no longer answers on this port is replaced.

        Returns:
            ``True`` if the gateway is ready to accept requests.
        """
        if not self.cookie:
            logger.error("SUNO_COOKIE env var is required to start the gateway.")
            return False

        if self._is_ready():
            logger.warning(
                "Suno gateway already running at %s: it keeps the cookie it was started with. To use another one run: "
                "apexmusic suno-gateway stop, then start",
                self.api_url,
            )
            return True

        if not self._run_container():
            return False

        for attempt in range(30):
            if self._is_ready():
                logger.info("Suno gateway ready at %s", self.api_url)
                if self.port != _DEFAULT_PORT:
                    logger.warning(
                        "To use this gateway pass --api-url %s to generate-music, or set SUNO_API_URL", self.api_url
                    )
                return True
            logger.debug("Waiting for gateway… attempt %d/30", attempt + 1)
            time.sleep(2)

        logger.error("Suno gateway did not become ready in 60 s.")
        return False

    def stop(self) -> bool:
        """Stop and remove the Suno Docker container.

        Returns:
            ``True`` when the container no longer exists, ``False`` when Docker failed.
        """
        result = self._docker("rm", "-f", _CONTAINER_NAME)
        if result is None:
            return False
        if result.returncode != 0 and "no such container" not in result.stderr.lower():
            logger.error("Cannot remove the Suno gateway: %s", result.stderr.strip())
            return False
        logger.info("Suno gateway stopped.")
        return True

    def _run_container(self) -> bool:
        """Create and start the container, replacing an old one of the same name.

        Returns:
            ``True`` when Docker started it.
        """
        # "-e SUNO_COOKIE" without a value copies it from the environment: it never shows up in the command line.
        run = ["run", "-d", "--name", _CONTAINER_NAME, "-p", f"{self.port}:3000", "-e", "SUNO_COOKIE"]
        run += ["--restart", "unless-stopped", self.image]

        result = self._docker(*run)
        if result is not None and "is already in use by container" in result.stderr:
            logger.info("Replacing the old container '%s'.", _CONTAINER_NAME)
            self._docker("rm", "-f", _CONTAINER_NAME)
            result = self._docker(*run)
        if result is None:
            return False
        if result.returncode == 0:
            logger.info("Container started: %s", result.stdout.strip()[:12])
            return True

        logger.error("Docker run failed: %s", result.stderr.strip())
        if "Unable to find image" in result.stderr and "Downloaded newer image" not in result.stderr:
            logger.error(
                "Build the image first: git clone %s && docker build -t %s suno-api (or set SUNO_DOCKER_IMAGE)",
                _IMAGE_SOURCE,
                self.image,
            )
        return False

    def _docker(self, *args: str) -> subprocess.CompletedProcess[str] | None:
        """Run a docker command.

        Args:
            *args: Arguments after ``docker``.

        Returns:
            The finished process (any exit code), or ``None`` when Docker cannot be started.
        """
        env = {**os.environ, "SUNO_COOKIE": self.cookie}
        try:
            return subprocess.run(  # noqa: S603
                ["docker", *args],  # noqa: S607
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                env=env,
            )
        except OSError as exc:
            logger.warning("Docker is not installed or not on PATH: %s", exc)
            return None

    def _is_ready(self) -> bool:
        """Return ``True`` if the gateway is accepting requests."""
        try:
            r = requests.get(f"{self.api_url}/api/get_limit", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False


class SunoClient:
    """REST client for the Suno API gateway.

    Args:
        api_url: Base URL of the running gateway.  Defaults to ``SUNO_API_URL``, then http://localhost:3000.
    """

    def __init__(self, api_url: str | None = None) -> None:
        url = api_url or os.environ.get("SUNO_API_URL", "").strip() or f"http://localhost:{config.value('suno.port')}"
        self.api_url = url.rstrip("/")
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        lyrics: str | None = None,
        title: str = _DEFAULT_TITLE,
        style: str = "",
        output_dir: str = "output/music",
        timeout: int = 600,
    ) -> list[Path]:
        """Generate a music track and download the result.

        When *lyrics* are provided the gateway uses Suno's custom-mode
        (explicit lyrics).  Otherwise a description-only generation is used, where Suno chooses the title.
        Gateway failures are logged, not raised.

        Args:
            prompt: Music style / description used as the top-level prompt.
            lyrics: Optional full lyrics (activates custom generation mode).
            title: Song title shown in Suno (only used together with *lyrics*).
            style: Comma-separated style tags (e.g. ``"dark metal, aggressive"``), added to *prompt*.
            output_dir: Directory where MP3 files are saved.
            timeout: Maximum seconds to wait for generation to complete.

        Returns:
            List of paths to downloaded MP3 files (empty on failure).
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if not style or _mentions(prompt, style):
            description = prompt
        elif not prompt or _mentions(style, prompt):
            description = style
        else:
            description = f"{style}, {prompt}"

        payload: dict[str, object] = {"make_instrumental": False, "wait_audio": False}
        if lyrics:
            endpoint = "custom_generate"
            payload |= {"prompt": lyrics, "tags": description, "title": title}
        else:
            endpoint = "generate"
            payload |= {"prompt": description}
            if title != _DEFAULT_TITLE:
                logger.warning("Suno chooses the title when no lyrics are given: '%s' is not used", title)

        logger.info("Requesting Suno generation for '%s'…", title)
        song_ids = self._submit(f"{self.api_url}/api/{endpoint}", payload)
        return self._poll_and_download(song_ids, out, timeout) if song_ids else []

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _submit(self, endpoint: str, payload: dict[str, object]) -> list[str]:
        """Send one generation request (never repeated: every accepted request costs credits).

        Args:
            endpoint: Full URL of the gateway endpoint.
            payload: JSON body.

        Returns:
            The ids of the submitted songs, empty on failure.
        """
        resp: requests.Response | None = None
        try:
            resp = self._session.post(endpoint, json=payload, timeout=_SUBMIT_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            detail = exc if resp is None else f"HTTP {resp.status_code}: {resp.text[:300]}"
            logger.warning(
                "Suno request failed (%s). Is the gateway running? Start it with: apexmusic suno-gateway start", detail
            )
            return []

        songs = data if isinstance(data, list) else [data]
        song_ids = [str(song["id"]) for song in songs if isinstance(song, dict) and song.get("id")]
        if not song_ids:
            logger.error("The Suno gateway returned no song ids: %s", resp.text[:300])
        else:
            logger.info("Generation job IDs: %s", song_ids)
        return song_ids

    def _poll_and_download(self, song_ids: list[str], out: Path, timeout: int) -> list[Path]:
        """Poll until every song is finished or failed, downloading each MP3 as soon as it is complete.

        Args:
            song_ids: Ids of the submitted songs.
            out: Download folder.
            timeout: Maximum seconds to wait.

        Returns:
            The downloaded files.
        """
        deadline = time.monotonic() + timeout
        completed: dict[str, Path] = {}
        pending = set(song_ids)

        while pending and time.monotonic() < deadline:
            for song in self._fetch_songs(song_ids):
                sid = str(song.get("id", ""))
                if sid not in pending:  # finished before, or not one of ours
                    continue
                if song.get("status") == "error":
                    logger.warning("Suno could not generate song %s: %s", sid, song.get("error_message") or "no reason")
                    pending.discard(sid)
                elif song.get("status") == "complete" and song.get("audio_url"):
                    path = self._download_mp3(song, out)
                    if path:
                        completed[sid] = path
                        pending.discard(sid)
            if pending:
                logger.info("Waiting for Suno… %d/%d done", len(completed), len(song_ids))
                time.sleep(_POLL_INTERVAL)

        if pending:
            logger.warning("Suno did not deliver these songs within %d s: %s", timeout, sorted(pending))
        return list(completed.values())

    def _fetch_songs(self, song_ids: list[str]) -> list[dict]:
        """Ask the gateway for the state of the songs.

        Args:
            song_ids: Ids of the submitted songs.

        Returns:
            The song records, empty when the request failed (the caller polls again).
        """
        try:
            resp = self._session.get(f"{self.api_url}/api/get", params={"ids": ",".join(song_ids)}, timeout=15)
            resp.raise_for_status()
            songs = resp.json()
        except requests.RequestException as exc:
            logger.warning("Poll error: %s — retrying…", exc)
            return []
        if not isinstance(songs, list):
            logger.warning("Unexpected poll answer: %s — retrying…", resp.text[:300])
            return []
        return [song for song in songs if isinstance(song, dict)]

    def _download_mp3(self, song: dict, out: Path) -> Path | None:
        """Download the MP3 of one finished song.

        Args:
            song: Song record of the gateway.
            out: Download folder.

        Returns:
            The path written, or ``None`` on failure.
        """
        title = song.get("title") or "song"
        filepath = out / f"{safe_filename(title, default='song')}_{str(song.get('id', ''))[:8]}.mp3"
        partial = filepath.with_suffix(".part")  # an interrupted download must not look like a finished song

        try:
            r = self._session.get(song["audio_url"], stream=True, timeout=120)
            r.raise_for_status()
            with partial.open("wb") as fp:
                for chunk in r.iter_content(chunk_size=_CHUNK):
                    fp.write(chunk)
            partial.replace(filepath)
        except OSError as exc:  # includes requests.RequestException
            logger.warning("Failed to download audio for '%s': %s", title, exc)
            return None
        logger.info("Downloaded: %s", filepath)
        return filepath

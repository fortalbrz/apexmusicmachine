"""Suno AI music generation via Docker gateway.

``SunoGateway`` manages the Docker container (gcui-art/suno-api).
``SunoClient`` is a thin REST client that calls the running gateway.

Required environment variables:
    SUNO_COOKIE: Cookie string from an authenticated Suno session.
    SUNO_API_URL: Gateway base URL (default: http://localhost:3000).
"""

import logging
import os
import re
import subprocess  # noqa: S404
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

_DOCKER_IMAGE = "gcui/suno-api:latest"
_DEFAULT_API_URL = os.environ.get("SUNO_API_URL", "http://localhost:3000")
_DEFAULT_COOKIE = os.environ.get("SUNO_COOKIE", "")
_CONTAINER_NAME = "suno-api"
_POLL_INTERVAL = 15  # seconds between status checks
_CHUNK = 8192


class SunoGateway:
    """Manages a Docker container running the open-source suno-api service.

    The gateway proxies authenticated requests to Suno so the rest of the
    pipeline can use a simple local REST API.

    Args:
        port: Host port to bind (container always exposes 3000).
        cookie: Suno session cookie.  Defaults to ``SUNO_COOKIE`` env var.
        api_url: Base URL for readiness checks.
    """

    def __init__(
        self,
        port: int = 3000,
        cookie: str = _DEFAULT_COOKIE,
        api_url: str = _DEFAULT_API_URL,
    ) -> None:
        self.port = port
        self.cookie = cookie or os.environ.get("SUNO_COOKIE", "")
        self.api_url = api_url

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Pull and start the Suno API Docker container.

        Returns:
            ``True`` if the gateway is ready to accept requests.
        """
        if not self.cookie:
            logger.error("SUNO_COOKIE env var is required to start the gateway.")
            return False

        if self._is_ready():
            logger.info("Suno gateway already running at %s", self.api_url)
            return True

        try:
            run_cmd = [
                "docker",
                "run",
                "-d",
                "--name",
                _CONTAINER_NAME,
                "-p",
                f"{self.port}:3000",
                "-e",
                f"SUNO_COOKIE={self.cookie}",
                "--restart",
                "unless-stopped",
                _DOCKER_IMAGE,
            ]
            result = subprocess.run(run_cmd, capture_output=True, text=True, check=True)  # noqa: S603
            logger.info("Container started: %s", result.stdout.strip()[:12])
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr or ""
            if "already in use" in stderr:
                logger.info("Container '%s' already exists — starting it.", _CONTAINER_NAME)
                start_cmd = ["docker", "start", _CONTAINER_NAME]
                subprocess.run(start_cmd, capture_output=True, check=False)  # noqa: S603
            else:
                logger.exception("Docker run failed: %s", stderr.strip())
                return False

        for attempt in range(30):
            if self._is_ready():
                logger.info("Suno gateway ready at %s", self.api_url)
                return True
            logger.debug("Waiting for gateway… attempt %d/30", attempt + 1)
            time.sleep(2)

        logger.error("Suno gateway did not become ready in 60 s.")
        return False

    def stop(self) -> None:
        """Stop and remove the Suno Docker container."""
        for cmd in (
            ["docker", "stop", _CONTAINER_NAME],
            ["docker", "rm", _CONTAINER_NAME],
        ):
            subprocess.run(cmd, capture_output=True, check=False)  # noqa: S603
        logger.info("Suno gateway stopped.")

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
        api_url: Base URL of the running gateway.
    """

    def __init__(self, api_url: str = _DEFAULT_API_URL) -> None:
        self.api_url = api_url.rstrip("/")
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        lyrics: str | None = None,
        title: str = "Generated Song",
        style: str = "",
        output_dir: str = "output/music",
        timeout: int = 600,
    ) -> list[Path]:
        """Generate a music track and download the result.

        When *lyrics* are provided the gateway uses Suno's custom-mode
        (explicit lyrics).  Otherwise a description-only generation is used.

        Args:
            prompt: Music style / description used as the top-level prompt.
            lyrics: Optional full lyrics (activates custom generation mode).
            title: Song title shown in Suno.
            style: Comma-separated style tags (e.g. ``"dark metal, aggressive"``).
            output_dir: Directory where MP3 files are saved.
            timeout: Maximum seconds to wait for generation to complete.

        Returns:
            List of paths to downloaded MP3 files.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if lyrics:
            payload = {
                "prompt": lyrics,
                "tags": style or prompt,
                "title": title,
                "make_instrumental": False,
                "wait_audio": False,
            }
            endpoint = f"{self.api_url}/api/custom_generate"
        else:
            payload = {
                "prompt": f"{style} {prompt}".strip() if style else prompt,
                "make_instrumental": False,
                "wait_audio": False,
            }
            endpoint = f"{self.api_url}/api/generate"

        logger.info("Requesting Suno generation for '%s'…", title)
        resp = self._session.post(endpoint, json=payload, timeout=30)
        resp.raise_for_status()

        data = resp.json()
        songs = data if isinstance(data, list) else [data]
        song_ids = [s["id"] for s in songs if s.get("id")]
        logger.info("Generation job IDs: %s", song_ids)

        return self._poll_and_download(song_ids, out, timeout)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _poll_and_download(
        self,
        song_ids: list[str],
        out: Path,
        timeout: int,
    ) -> list[Path]:
        """Poll until all songs are complete, then download each MP3."""
        deadline = time.monotonic() + timeout
        completed: dict[str, Path] = {}

        while time.monotonic() < deadline:
            ids_param = ",".join(song_ids)
            try:
                resp = self._session.get(
                    f"{self.api_url}/api/get",
                    params={"ids": ids_param},
                    timeout=15,
                )
                resp.raise_for_status()
            except requests.RequestException as exc:
                logger.warning("Poll error: %s — retrying…", exc)
                time.sleep(_POLL_INTERVAL)
                continue

            for song in resp.json():
                sid = song.get("id", "")
                if (
                    song.get("status") == "complete"
                    and song.get("audio_url")
                    and sid not in completed
                ):
                    path = self._download_mp3(song, out)
                    if path:
                        completed[sid] = path

            if len(completed) >= len(song_ids):
                break

            logger.info("Waiting for Suno… %d/%d done", len(completed), len(song_ids))
            time.sleep(_POLL_INTERVAL)

        return list(completed.values())

    def _download_mp3(self, song: dict, out: Path) -> Path | None:
        """Download a single MP3 from *song* metadata into *out*."""
        url: str = song.get("audio_url", "")
        raw_title = song.get("title", "song")
        safe_title = re.sub(r'[\\/:*?"<>|]', "_", raw_title)
        sid = str(song.get("id", ""))[:8]
        filepath = out / f"{safe_title}_{sid}.mp3"

        try:
            r = self._session.get(url, stream=True, timeout=120)
            r.raise_for_status()
            with filepath.open("wb") as fp:
                for chunk in r.iter_content(chunk_size=_CHUNK):
                    fp.write(chunk)
            logger.info("Downloaded: %s", filepath)
            return filepath
        except requests.RequestException:
            logger.exception("Failed to download audio for '%s'", raw_title)
            return None

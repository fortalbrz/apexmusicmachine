"""YouTube Data API v3 video uploader.

Handles OAuth 2.0 authentication with cached tokens and resumable uploads.

Required files / env vars:
    YOUTUBE_CLIENT_SECRET: Path to OAuth client secret JSON
                           (default: ``client_secret.json``).
"""

import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_CLIENT_SECRET = os.environ.get("YOUTUBE_CLIENT_SECRET", "client_secret.json")
_TOKEN_FILE = ".youtube_token.json"
_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
_UPLOAD_CHUNK = 8 * 1024 * 1024  # 8 MiB; must be a multiple of 256 KiB
_CHUNK_RETRIES = 5


class YouTubeUploader:
    """Upload videos to a YouTube channel via the Data API v3.

    Authentication uses the OAuth 2.0 installed-app flow.  On the first
    run the user's browser opens for consent; the token is cached for
    subsequent calls.

    Args:
        client_secret_file: Path to the ``client_secret.json`` downloaded
            from Google Cloud Console.
        token_file: Where the cached OAuth token is stored.
    """

    def __init__(
        self,
        client_secret_file: str = _CLIENT_SECRET,
        token_file: str = _TOKEN_FILE,
    ) -> None:
        self.client_secret_file = client_secret_file
        self.token_file = token_file
        self._youtube = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upload(
        self,
        video_path: str,
        title: str,
        description: str = "",
        tags: list[str] | None = None,
        category_id: str = "10",
        privacy: str = "public",
    ) -> str | None:
        """Upload *video_path* to YouTube.

        ``<`` and ``>`` are removed from the title and the description: YouTube does not allow them.

        Args:
            video_path: Local path to the video file.
            title: Video title (max 100 chars).
            description: Video description.
            tags: Keyword tags.
            category_id: YouTube category ID.  ``"10"`` = Music.
            privacy: ``"public"``, ``"unlisted"``, or ``"private"``.

        Returns:
            YouTube video ID on success, ``None`` on failure (the reason is logged).
        """
        if not Path(video_path).is_file():
            logger.error("Video file not found: %s", video_path)
            return None
        if not self._youtube and not self._authenticate():
            return None

        body = {
            "snippet": {
                "title": re.sub(r"[<>]", "", title)[:100],
                "description": re.sub(r"[<>]", "", description),
                "tags": tags or [],
                "categoryId": category_id,
            },
            "status": {"privacyStatus": privacy},
        }

        import httplib2
        from google.auth.exceptions import GoogleAuthError
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        media = MediaFileUpload(
            video_path,
            mimetype="video/*",
            resumable=True,
            chunksize=_UPLOAD_CHUNK,
        )

        if not self._youtube:
            logger.warning("Youtube not defined")
            return None

        request = self._youtube.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        logger.info("Uploading '%s' to YouTube…", title)
        response = None
        try:
            while response is None:
                status, response = request.next_chunk(num_retries=_CHUNK_RETRIES)
                if status:
                    logger.info("Upload progress: %d%%", int(status.progress() * 100))
        except HttpError as exc:  # its own text contains the private address of the upload session
            logger.warning("YouTube rejected the upload (HTTP %s): %s", exc.status_code, exc.reason)
            return None
        except (OSError, httplib2.HttpLib2Error, GoogleAuthError) as exc:
            logger.warning("Upload interrupted: %s", exc)
            return None

        video_id: str = response.get("id", "")
        if video_id:
            logger.info("Upload complete — https://youtu.be/%s", video_id)
        else:
            logger.error("Upload returned no video ID: %s", response)
        return video_id or None

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def _authenticate(self) -> bool:
        """Build the YouTube API client from the cached token, or from a new browser login.

        Returns:
            ``False`` when no login is possible (the reason is logged).
        """
        from google.auth.exceptions import RefreshError, TransportError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds: Credentials | None = None
        token_path = Path(self.token_file)

        if token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)
            except (ValueError, AttributeError) as exc:  # empty, damaged or not a token
                logger.warning("Ignoring the unreadable OAuth token %s: %s", token_path, exc)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except RefreshError as exc:
                    logger.warning("The saved YouTube login is no longer valid, please log in again: %s", exc)
                    creds = None
                except TransportError as exc:
                    logger.warning("Cannot reach Google to renew the YouTube login: %s", exc)
                    return False

            if not creds or not creds.valid:
                secret = Path(self.client_secret_file)
                if not secret.exists():
                    logger.error(
                        "client_secret.json not found at '%s'. Download it from Google Cloud Console.",
                        self.client_secret_file,
                    )
                    return False
                flow = InstalledAppFlow.from_client_secrets_file(str(secret), _SCOPES)
                creds = flow.run_local_server(port=0)  # type: ignore[assignment]

            if creds:
                token_path.write_text(creds.to_json(), encoding="utf-8")
                logger.info("OAuth token cached at %s", token_path)
            else:
                logger.warning("Empty OAuth token cached")

        self._youtube = build("youtube", "v3", credentials=creds)
        return True

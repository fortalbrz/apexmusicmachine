"""YouTube Data API v3 video uploader.

Handles OAuth 2.0 authentication with cached tokens and resumable uploads.

Required files / env vars:
    YOUTUBE_CLIENT_SECRET: Path to OAuth client secret JSON
                           (default: ``client_secret.json``).
"""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_CLIENT_SECRET = os.environ.get("YOUTUBE_CLIENT_SECRET", "client_secret.json")
_TOKEN_FILE = ".youtube_token.json"
_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
_UPLOAD_CHUNK = 256 * 1024  # 256 KB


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

        Args:
            video_path: Local path to the video file.
            title: Video title (max 100 chars).
            description: Video description.
            tags: Keyword tags.
            category_id: YouTube category ID.  ``"10"`` = Music.
            privacy: ``"public"``, ``"unlisted"``, or ``"private"``.

        Returns:
            YouTube video ID on success, ``None`` on failure.
        """
        if not self._youtube and not self._authenticate():
            return None

        body = {
            "snippet": {
                "title": title[:100],
                "description": description,
                "tags": tags or [],
                "categoryId": category_id,
            },
            "status": {"privacyStatus": privacy},
        }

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
        while response is None:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                logger.info("Upload progress: %d%%", pct)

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
        """Run OAuth 2.0 flow and build the YouTube API client."""
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds: Credentials | None = None
        token_path = Path(self.token_file)

        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                secret = Path(self.client_secret_file)
                if not secret.exists():
                    logger.error(
                        "client_secret.json not found at '%s'. "
                        "Download it from Google Cloud Console.",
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

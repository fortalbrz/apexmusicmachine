#!/usr/bin/env python3
"""Apex Music Machine - Music Video Generator Service.

_ __ ___   _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""

import logging
import warnings
from pathlib import Path

from apexmusic import constants
from apexmusic.common import safe_filename
from apexmusic.llm.chat import AbstractChat, LLMError
from apexmusic.llm.musicvideo import MusicVideoDirector

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class MusicVideoGenerator:
    """MusicVideoGenerator creates music videos based on a given music file and optional lyrics.

    It uses an LLM service to analyze the music and generate creative concepts for the video,
    including visual themes, aesthetics, and a storyline. The result is a JSON plan, which
    :class:`apexmusic.processing.render.MusicVideoRenderer` turns into a video.
    """

    def __init__(self, llm_service: AbstractChat, **kwargs) -> None:
        """Initialize the MusicVideoGenerator.

        Args:
            llm_service: LLM service instance for generating video concepts.
            **kwargs: Additional keyword arguments including artist_name, model, base_url.
        """
        if not llm_service:
            from apexmusic.llm.chat import create_llm

            model = kwargs.get("model", "")
            base_url = kwargs.get("base_url", "")
            if base_url:  # a custom server URL is only meaningful for Ollama
                llm_service = create_llm("ollama", model, base_url=base_url)
            else:
                llm_service = create_llm(kwargs.get("provider"), model)

        self.artist_name: str = kwargs.get("artist_name", "Apex Music Machine")
        self.llm_service: AbstractChat = llm_service
        self.director = MusicVideoDirector(self.llm_service, artist_name=self.artist_name)

    def run(self, clip_description: str, *, output_dir: str | Path | None = None, **kwargs) -> Path:
        """Plan the music video of a song and save the plan as ``<song_title>_music_video_plan.json``.

        Args:
            clip_description: General description or creative direction for the video.
            output_dir: Folder of the plan, created when missing (default: ``constants.DEFAULT_OUTPUT_DIR``).
            **kwargs: Additional keyword arguments including song_title, lyrics, duration, prompt,
                language, audio_file.

        Returns:
            The path of the saved plan.

        Raises:
            LLMError: If the LLM returned no scenes, or failed on the prompt of every scene; in the second case the
                plan, with prompts made from the scene descriptions, has been saved.
        """
        folder = Path(output_dir or constants.DEFAULT_OUTPUT_DIR)
        folder.mkdir(parents=True, exist_ok=True)  # before the LLM calls: a bad folder must not waste them
        song_title: str = kwargs.get("song_title") or "untitled"

        logger.info("Generating music video plan for '%s' by %s...", song_title, self.artist_name)
        self.director.run(clip_description, **kwargs)
        path = Path(self.director.save(str(folder / f"{safe_filename(song_title)}_music_video_plan.json")))
        failed, total = len(self.director.failed_prompts), len(self.director.scene_sequence)
        logger.info("Music video plan saved to %s", path)
        if failed == total:
            raise LLMError(f"the LLM failed on the prompt of every scene (plan saved to {path})")
        if failed:
            logger.warning("%d of %d scene prompts failed and were made from the scene description", failed, total)
        return path


if __name__ == "__main__":
    help(__name__)

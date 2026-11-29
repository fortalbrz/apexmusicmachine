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
from datetime import timedelta

from apexmusic.llm.chat import AbstractChat
from apexmusic.llm.musicvideo import MusicVideoDirector

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


class MusicVideoGenerator:
    """MusicVideoGenerator creates music videos based on a given music file and optional lyrics.

    It uses an LLM service to analyze the music and generate creative concepts for the video,
    including visual themes, aesthetics, and a storyline. The generated concepts can then be used
    to create a music video that complements the song's mood and message.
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

    def run(self, clip_description: str, **kwargs) -> None:
        """Run the music video generation process.

        Args:
            clip_description: General description or creative direction for the video.
            **kwargs: Additional keyword arguments including song_title, lyrics, duration, prompt,
                language.
        """
        song_title: str = kwargs.get("song_title", "unknown")
        lyrics: str = kwargs.get("lyrics", "")
        duration: timedelta = kwargs.get("duration", timedelta(minutes=4))
        prompt: str = kwargs.get("prompt", "")
        language: str = kwargs.get("language", "portuguese")

        logger.info("Generating music video for '%s' by %s...", song_title, self.artist_name)
        self.director.run(
            clip_description,
            song_title=song_title,
            lyrics=lyrics,
            duration=duration,
            prompt=prompt,
            language=language,
        )
        self.director.save(f"c:\\temp\\{song_title}_music_video_plan.json")
        logger.info("Full plan: %s", self.director.get_full_plan())


if __name__ == "__main__":
    help(__name__)

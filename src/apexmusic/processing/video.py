#!/usr/bin/env python3
"""
 _ __ ___   _   _ ___ _  ___ 
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__ 
|_| |_| |_||___,_|___/_| ___|


Apex Music Machine - Music Video Generator Service

@author: Jorge Albuquerque 
@email: sonoriabr@gmail.com
"""
import logging 
import warnings
warnings.filterwarnings("ignore")
from datetime import timedelta
from apexmusic.llm.chat import AbstractChat
from apexmusic.llm.musicvideo import MusicVideoDirector


logger = logging.getLogger(__name__)


class MusicVideoGenerator:
    """
    MusicVideoGenerator is responsible for creating music videos based on a given music file and optional lyrics.
    
    It uses an LLM service to analyze the music and generate creative concepts for the video, including visual themes, aesthetics, and a storyline. The generated concepts can then be used to create a music video that complements the song's mood and message.
    
    """

    def __init__(self, llm_service: AbstractChat, **kwargs) -> None:
                
        if not llm_service:
            from apexmusic.llm.chat import OllamaChat
            model = kwargs.get("model", "")
            base_url=kwargs.get("base_url", "")
            llm_service = OllamaChat(model=model, base_url=base_url)
        
        self.artist_name: str = kwargs.get("artist_name", "Apex Music Machine")
        self.llm_service: AbstractChat = llm_service
        self.director = MusicVideoDirector(self.llm_service, artist_name=self.artist_name)
                
    def run(self, clip_description: str, **kwargs) -> None:
        """
        Run the music video generation process.
        
        Args:
            clip_description (str): General description or creative direction for the video.        
        
        **Keyword Args:
            song_title (str): Title of the song.
            lyrics (str): Full lyrics of the song.
            duration (timedelta): Total song duration.
            
        """
        song_title: str = kwargs.get('song_title', 'unknown')
        lyrics: str = kwargs.get('lyrics', '') 
        duration: timedelta = kwargs.get('duration', timedelta(minutes=4)) 
        prompt: str = kwargs.get('prompt', '')
        language: str = kwargs.get('language', 'portuguese')

        logger.info(f"Generating music video for '{song_title}' by {self.artist_name}...")
        self.director.run(clip_description, song_title=song_title, lyrics=lyrics, duration=duration, prompt=prompt, language=language)
        self.director.save(f"c:\\temp\\{song_title}_music_video_plan.json")
        print(self.director.get_full_plan())


if __name__ == "__main__":
    import sys
    help(__name__)
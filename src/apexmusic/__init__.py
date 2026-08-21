#!/usr/bin/env python3
"""Apex Music Machine package.

_ __ ___   _   _ ___ _  ___
| '_ ` _  || | | / __| |/ __|
| | | | | || |_| |__ | | (__
|_| |_| |_||___,_|___/_| ___|

@author: Jorge Albuquerque
@email: sonoriabr@gmail.com
"""
import importlib.metadata

from dotenv import load_dotenv

__version__ = importlib.metadata.version("apexmusic")
__author__ = "Jorge Albuquerque"
__email__ = "sonoriabr@gmail.com"

load_dotenv()  # noqa: RUF067

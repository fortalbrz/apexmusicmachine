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

from dotenv import find_dotenv, load_dotenv

from apexmusic import config

try:  # noqa: RUF067
    __version__ = importlib.metadata.version("apexmusic")
except importlib.metadata.PackageNotFoundError:  # run from a source tree (PYTHONPATH=src)
    __version__ = "0.0.0+source"
__author__ = "Jorge Albuquerque"
__email__ = "sonoriabr@gmail.com"

# Variables that are already set always win. The first call finds the .env of a source checkout, the second one the .env
# of the folder the command runs in.
load_dotenv()  # noqa: RUF067
load_dotenv(find_dotenv(usecwd=True))  # noqa: RUF067

# Importing the router loads its own .env files. That must happen before apexmusic.toml fills the variables still unset.
import pyllmrouter  # noqa: E402

config.load()  # noqa: RUF067

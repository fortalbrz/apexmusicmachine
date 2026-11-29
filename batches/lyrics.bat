@echo off
set PYTHONPATH=src;%PYTHONPATH%
python -m apexmusic  --verbose lyrics %1 --backend claude

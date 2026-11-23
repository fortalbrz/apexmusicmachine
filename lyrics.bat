@echo off
set PYTHONPATH=src;%PYTHONPATH%
python -m apexmusic  --verbose lyrics "romance desilusion, bullying and depression" --output "d:\dev\lyrics" --backend claude

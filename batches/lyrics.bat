@echo off
REM Usage: lyrics.bat "topic" [options of "apexmusic lyrics"]
uv run --project "%~dp0.." apexmusic --verbose lyrics --backend claude %*

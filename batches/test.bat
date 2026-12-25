@echo off
setlocal
REM Plans a video with the configured LLM. Usage: test.bat [song_info.json]
set "info=%~1"
if not defined info set "info=%~dp0..\docs\sample_song_info.json"
uv run --project "%~dp0.." apexmusic --verbose video --info "%info%"

@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
REM --project instead of cd: relative file names and .env stay those of the folder you call this from
uv run --project "%~dp0." python --version
uv run --project "%~dp0." apexmusic ver
uv run --project "%~dp0." apexmusic --verbose %*

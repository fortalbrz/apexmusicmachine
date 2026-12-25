@echo off
REM Usage: sample.bat input.mp4 output.mp4
if "%~2"=="" (
    echo Usage: %~nx0 input.mp4 output.mp4
    exit /b 1
)
uv run --project "%~dp0.." apexmusic --verbose cartoon --input "%~1" --output "%~2"

@echo off
setlocal
cls
cd /d "%~dp0.."
del /q "build\*.*" 2>nul
del /q "dist\*.*" 2>nul

uv build || exit /b 1
rmdir /s /q "src\apexmusic.egg-info" 2>nul

REM Generate beautiful HTML from README.md using pandoc
pandoc README.md -f markdown -t html5 --standalone --css=https://cdn.jsdelivr.net/npm/water.css@2/out/dark.css -o docs\index.html || echo WARNING: pandoc failed, docs\index.html was not updated

uv sync || exit /b 1
uv run apexmusic --version
uv run apexmusic --verbose test

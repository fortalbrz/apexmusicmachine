@echo off
setlocal
cd /d "%~dp0.."
REM Every check runs; the exit code is 1 when any of them failed
set failed=0
uv run ruff format . || set failed=1
uv run ruff check . --fix || set failed=1
uv run pyrefly check || set failed=1
uv run pytest -x || set failed=1
exit /b %failed%

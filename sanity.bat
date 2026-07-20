@echo off
.venv\Scripts\activate
uv run ruff format .
uv run ruff check . --fix
uv run pyrefly check
uv run pytest -x
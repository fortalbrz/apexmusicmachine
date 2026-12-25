.PHONY: help install install-dev build dist clean test lint format type-check publish all

help:
	@echo "Apex Music Machine - Makefile targets"
	@echo "======================================"
	@echo ""
	@echo "Development:"
	@echo "  make install       Install the package without the development tools"
	@echo "  make install-dev   Install the package with pytest, ruff and pyrefly"
	@echo "  make test          Run unit tests"
	@echo "  make lint          Run code linting (ruff)"
	@echo "  make format        Format code with ruff"
	@echo "  make type-check    Run type checking with pyrefly"
	@echo ""
	@echo "Build & Distribution:"
	@echo "  make build         Build source and wheel distributions"
	@echo "  make dist          Create distribution packages (alias for build)"
	@echo "  make clean         Remove build artifacts and cache"
	@echo "  make publish       Publish to PyPI"
	@echo ""
	@echo "Convenience:"
	@echo "  make all           Run format, lint, type-check, test, and build"
	@echo "  make help          Show this help message"
	@echo ""

install:
	uv sync --no-dev

install-dev:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

type-check:
	uv run pyrefly check

build: clean
	uv build

dist: build

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf src/*.egg-info
	rm -rf .pytest_cache/
	rm -rf .ruff_cache/
	rm -rf .coverage
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -not -path './.venv/*' -delete
	find . -type f -name "*.pyo" -not -path './.venv/*' -delete

publish: build ## Publish to PyPI using the UV_PUBLISH_TOKEN environment variable
	uv publish

all: format lint type-check test build
	@echo ""
	@echo "✓ All checks and build completed successfully!"

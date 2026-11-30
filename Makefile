.PHONY: help install install-dev build dist clean test lint format type-check all

help:
	@echo "Apex Music Machine - Makefile targets"
	@echo "======================================"
	@echo ""
	@echo "Development:"
	@echo "  make install       Install the package in development mode"
	@echo "  make install-dev   Install package with development dependencies"
	@echo "  make test          Run unit tests"
	@echo "  make lint          Run code linting (flake8)"
	@echo "  make format        Format code with black"
	@echo "  make type-check    Run type checking with mypy"
	@echo ""
	@echo "Build & Distribution:"
	@echo "  make build         Build source and wheel distributions"
	@echo "  make dist          Create distribution packages (alias for build)"
	@echo "  make clean         Remove build artifacts and cache"
	@echo "  publish            Publish to PyPI"
	@echo ""
	@echo "Convenience:"
	@echo "  make all           Run format, lint, type-check, test, and build"
	@echo "  make help          Show this help message"
	@echo ""

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	pytest

lint:
	flake8 src/apexmusic tests

format:
	black src/apexmusic tests

type-check:
	mypy src/apexmusic

build: clean
	python -m build

dist: build

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf src/*.egg-info
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

publish: build ## Publish to PyPI using the UV_PUBLISH_TOKEN environment variable
	uv publish

all: format lint type-check test build
	@echo ""
	@echo "✓ All checks and build completed successfully!"

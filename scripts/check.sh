#!/usr/bin/env bash
set -e

echo "🎨 Auto-formatting and linting code..."
uv run ruff format src/ tests/
uv run ruff check --fix src/ tests/

echo "🧪 Running test suite..."
uv run pytest tests/ -v

echo "🧹 Cleaning up temporary cache directories..."
rm -rf .pytest_cache .ruff_cache

echo "✅ All checks, formatting, and tests completed successfully!"

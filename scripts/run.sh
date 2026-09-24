#!/usr/bin/env bash
set -e

# Ensure execution from project root
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Auto-silence tqdm progress bar spam when stdout is redirected to a file
if [ ! -t 1 ]; then
    export TQDM_DISABLE=1
fi

COMMAND="${1:-all}"

case "${COMMAND}" in
    all|server|app)
        echo "🚀 Starting Voice-Engine Unified Server (Gradio Web UI + REST API on port 8000)..."
        shift 2>/dev/null || true
        exec uv run voice-engine serve "$@"
        ;;
    api|headless)
        echo "🚀 Starting Voice-Engine Headless REST API (No Web UI)..."
        shift 2>/dev/null || true
        exec uv run voice-engine serve --no-ui "$@"
        ;;
    ui|demo|web)
        echo "🚀 Starting Voice-Engine Standalone Web UI (Gradio on port 7860)..."
        shift 2>/dev/null || true
        exec uv run voice-engine demo "$@"
        ;;
    info)
        shift 2>/dev/null || true
        exec uv run voice-engine info "$@"
        ;;
    *)
        exec uv run voice-engine "$@"
        ;;
esac

---
name: pre-commit-check
description: Run lint, tests, and a secrets-leak check before committing changes to a Python project.
---

# /pre-commit-check

Use this workflow right before committing changes, or when the user asks "is this ready to commit" / "check before I commit."

## Steps

1. **Lint and format.** Run the tools configured in `pyproject.toml` through `uv run`: `uv run ruff format src/ tests/ eval/` and `uv run ruff check src/ tests/ eval/` (`scripts/check.sh` does format, lint and tests in one go, but it rewrites files). Fix any issues found rather than just reporting them, unless the user asked for a read-only check; then use `ruff format --check` instead.
2. **Run tests.** Run `uv run pytest`, excluding integration-marked tests by default (`-m "not integration"`) unless the user asks for the full suite. Tests must never load the real model; if one does, treat it as a failure to fix. Report failures clearly: which test, what assertion failed, likely cause.
3. **Check for leaked secrets.** Scan the staged diff (`git diff --cached`, or the changed files if nothing is staged yet) for patterns that look like hard-coded credentials: API keys, tokens, passwords, connection strings with embedded credentials, private key blocks (`BEGIN...PRIVATE KEY`). If a plausible secret is found, flag it and do not suggest committing until it's resolved (moved to `.env`/config or confirmed to be a placeholder).
4. **Check what would be committed.** Confirm that `.env` files, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, virtualenvs, model weights (`models/`), audio files (`*.wav`, `*.pcm`, `eval/voices/`) and eval outputs (`eval/runs/`) are ignored and not staged.
5. **Summarize the result**: lint status, test pass/fail count, whether any secrets were flagged, and whether it's safe to commit. This workflow never runs `git add` or `git commit` itself unless the user explicitly asks — it reports readiness and lets the user do the commit.

---
trigger: model_decision
description: Coding style and lint standard for Python files — type hints, docstrings, formatting, module-level state, explicit code.
---

# Coding Style & Lint

## Formatting & lint

- Follow the formatter and linter configured in `pyproject.toml`. This project uses `ruff format` and `ruff check` with `line-length = 110`; don't introduce `black` or a different line length. Run them through `uv run` (see `scripts/check.sh`).
- Keep code `ruff`-clean: no unused imports or variables, no bare `except:`. A `# noqa: <CODE>` is acceptable only with a short reason after it.
- In a project without a formatter config, default to `ruff format` behavior with line length 88.

## Type hints & docstrings

- Every function and method signature has type hints for parameters and return value, tests included (`-> None`). Use `collections.abc` / `typing` types; use `Any` only for genuinely dynamic values (e.g. untrusted JSON payloads before validation).
- Every public module, class, and function has a short docstring (1-3 lines) saying what it does, not how. Private helpers (`_name`) may skip it when the name is self-explanatory.
- Test functions may skip the docstring when the test name already states the scenario and expected outcome (see the `testing-strategy` skill); add one when the setup or the reason for the test is not obvious from the name.

## Module-level state

- Don't keep state that changes at runtime at module scope: caches, status flags, counters, connections, loaded models. This applies to every type, including a `bool` reassigned through `global`. Put such state on an object and pass the object explicitly.
- Allowed at module scope: constants (prefer immutable types for collections: `tuple`, `frozenset`, `types.MappingProxyType`), loggers, a memoized settings accessor (e.g. `@lru_cache def get_settings()`), and at most one root object per process entrypoint (a serverless handler module, an ASGI app factory result) that creates the long-lived objects and hands them down.

## Explicit over implicit

- No `import *`.
- No unexplained magic numbers: give a value a named constant when its meaning is not obvious from the line it sits on.
- No conditionals nested more than 3 levels deep; extract a helper instead.

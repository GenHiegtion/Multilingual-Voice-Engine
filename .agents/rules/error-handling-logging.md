---
trigger: model_decision
description: Error handling and logging standard for Python files — use logging instead of print, never swallow exceptions silently, log messages must carry context.
---

# Error Handling & Logging

## Logging

- Use the standard `logging` module (`logging.getLogger(__name__)`) instead of `print()` for anything beyond a throwaway one-off script. CLI output meant for the user (e.g. `rich` console panels) is not logging and is fine.
- Configure log level/format in one central place (this project: `voice_engine.core.logging.setup_logging`, called from entrypoints), never per module.
- Use log levels deliberately: `debug` for internal diagnostic detail, `info` for normal operational events, `warning` for recoverable or unexpected situations, `error` for failures that need attention, `critical` for failures that stop the whole process.
- Every logged failure says what operation was attempted and with which identifiers (e.g. `log.error("Failed to load voice %s", voice_id, exc_info=True)`), not just the raw exception message.

## Catching exceptions

- Never write a bare `except:` or `except Exception: pass`. Catch the specific exception type you expect.
- Ignoring an exception needs a reason. Best-effort cleanup (deleting a temp file, closing a handle on shutdown) may use `contextlib.suppress(<SpecificError>)` without logging when the context makes the intent obvious; anything else that is ignored gets a log line or a comment explaining why it is safe.
- Catch broad `Exception` only at a boundary: a request handler, a worker loop, a thread's top-level function. There, log the full traceback (`log.exception(...)`) and convert the failure into the boundary's error type; don't let it disappear.
- Don't catch an exception only to re-raise it unchanged. Let it propagate, or wrap it in a more specific domain exception (`raise DomainError(...) from err`) that adds meaning.
- Don't log a failure and then carry on as if nothing happened when it should stop execution or reach the caller. Decide explicitly: recover, retry, or propagate.

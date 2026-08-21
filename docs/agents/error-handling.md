# §4 Error Handling (non-stop batch)

## 4.1 Two-tier policy

| Tier | When | Action |
|---|---|---|
| **Fatal (raise)** | Config / contract violation detected **before** the batch (Pydantic validation, missing config, impossible parameters). | Raise immediately. Keep this set **small**. |
| **Recoverable (log + sentinel)** | Anything that can legitimately happen on one item: bad quote, singular matrix, non-convergence, domain violation. | Log with full context, return `NaN`/status, increment failure counter, **continue**. |

The default for pricing/calibration/risk routines is **recoverable**.

## 4.2 The `@resilient` decorator

```python
import functools, logging
from collections.abc import Callable
from typing import ParamSpec, TypeVar

logger = logging.getLogger(__name__)
P, R = ParamSpec("P"), TypeVar("R")

def resilient(sentinel: R, *, level: int = logging.ERROR):
    r"""Wrap a routine so recoverable failures log and return ``sentinel``."""
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            except Exception:
                logger.log(
                    level, "%s failed; returning sentinel.",
                    func.__qualname__, exc_info=True,
                )
                return sentinel
        return wrapper
    return decorator
```

`except Exception` already lets `KeyboardInterrupt` / `SystemExit` propagate.
Never write a bare `except:` (ruff `BLE001` enforces this).

## 4.3 Batch accounting

Every batch entry point returns results **and** an immutable report:

```python
from pydantic import BaseModel, ConfigDict

class BatchReport(BaseModel):
    model_config = ConfigDict(frozen=True)  # immutable → shareable across threads
    n_total: int
    n_success: int
    n_failed: int
    failures: tuple[tuple[str, str], ...]  # (item_id, reason)
```

Always emit a one-line summary on completion:

```python
logger.info(
    "Batch complete: %d ok, %d failed (%.2f%%).",
    report.n_success, report.n_failed,
    100.0 * report.n_failed / max(report.n_total, 1),
)
```

## 4.4 Logging

- One logger per module: `logger = logging.getLogger(__name__)`. Never the root logger.
- Never call `logging.basicConfig` inside libraries — only at the app entry point.
- Levels: `DEBUG` (iteration traces), `INFO` (lifecycle + summary), `WARNING` (clamp / regularisation triggered), `ERROR` (item failed → sentinel), `CRITICAL` (run cannot continue).
- Prefer JSON/structured logs (`structlog`) for batch jobs; include `%(threadName)s` / `%(processName)s` in the formatter.
- For multiprocessing, route worker logs through a `QueueHandler` → `QueueListener`.

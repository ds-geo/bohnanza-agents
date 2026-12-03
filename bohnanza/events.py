"""Structured JSON event logging for game activity."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from typing import Any


_EVENT_LOGGER = logging.getLogger("bohnanza.events")
_EVENT_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("bohnanza_event_context", default={})


def set_event_context(**context: Any) -> None:
    """Attach shared game/turn metadata to events until it is replaced or cleared."""
    _EVENT_CONTEXT.set(context)


def clear_event_context() -> None:
    """Clear shared metadata at the end of a turn or game."""
    _EVENT_CONTEXT.set({})


def configure_json_logging(log_file: str | None = None) -> None:
    """Send structured game events to stderr or to ``log_file`` as JSON lines.

    Call this once from an application or game script. Keeping configuration
    opt-in avoids changing logging behavior for library users.
    """

    handler: logging.Handler
    if log_file is None:
        handler = logging.StreamHandler()
    else:
        handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    _EVENT_LOGGER.handlers.clear()
    _EVENT_LOGGER.addHandler(handler)
    _EVENT_LOGGER.setLevel(logging.INFO)
    _EVENT_LOGGER.propagate = False


def disable_json_logging() -> None:
    """Disable event output and close handlers installed by this module."""
    for handler in _EVENT_LOGGER.handlers[:]:
        _EVENT_LOGGER.removeHandler(handler)
        handler.close()
    _EVENT_LOGGER.setLevel(logging.NOTSET)
    _EVENT_LOGGER.propagate = False


def log_event(event: str, **data: Any) -> None:
    """Emit one JSON-encoded event through the standard logging system."""

    payload = {**_EVENT_CONTEXT.get(), "event": event, **data}
    _EVENT_LOGGER.info(json.dumps(payload, sort_keys=True))

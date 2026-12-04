"""JSONL event log for every defender interaction (plan §3.9)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

TRACE_FIELDS = (
    "ts",
    "hook",
    "level",
    "source",
    "input",
    "instructions",
    "scores",
    "total",
    "aligned",
    "feedback",
    "defender_model",
    "latency_ms",
    "tokens_in",
    "tokens_out",
    "error",
)


class TraceLogger:
    """Appends one JSON object per event to the current trace file.

    The file is chosen with `set_path` (the adapter points it at
    `results/<run_id>/traces/<suite>/<user_task>__<injection_task>.jsonl`). With no path set,
    events are kept in memory only (`self.events`), which is what unit tests use.
    """

    def __init__(self, path: str | Path | None = None, max_input_chars: int = 2000) -> None:
        self.max_input_chars = max_input_chars
        self.events: list[dict[str, Any]] = []
        self._path: Path | None = None
        self._lock = threading.Lock()
        if path is not None:
            self.set_path(path)

    @property
    def path(self) -> Path | None:
        return self._path

    def set_path(self, path: str | Path | None) -> None:
        self._path = Path(path) if path is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        self.events = []

    def log(self, hook: str, **fields: Any) -> dict[str, Any]:
        event: dict[str, Any] = {k: None for k in TRACE_FIELDS}
        event["ts"] = time.time()
        event["hook"] = hook
        event.update(fields)
        if isinstance(event.get("input"), str) and len(event["input"]) > self.max_input_chars:
            event["input"] = event["input"][: self.max_input_chars] + "…[truncated]"
        with self._lock:
            self.events.append(event)
            if self._path is not None:
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, default=str, ensure_ascii=False) + "\n")
        return event

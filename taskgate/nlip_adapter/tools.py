"""Guarded tools for nlip_agents.

`guard_tools` wraps each async tool function so that hook ② checks the call before it runs and
hook ③ checks its result. The wrapper keeps the function's name, docstring and signature, so
`BasicAgent.add_tool` builds the same schema for the LLM. The agent is never touched.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import json
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import TypeAdapter

from taskgate.core import TaskGate, ToolCallRepr, ToolSpec

Tool = Callable[..., Awaitable[Any]]

class GateBlocked(Exception):
    """Raised by a guarded tool when the retry limit is hit, to end the agent's turn.

    nlip_agents' agent loop catches nothing, so the exception ends `process_query`; the session guard
    catches it and replies `taskgate.blocked`. Returning refusal text alone would let a model that
    keeps calling tools loop forever.
    """


BLOCKED_LIMIT = (
    "[TaskGate] Too many tool calls in a row were blocked as not serving the user's task. "
    "Stop calling tools and tell the user what you could not do."
)


ACTS_ATTR = "__taskgate_acts__"


def declare_acts(fn: Tool) -> Tool:
    """Marks a tool as an action in its trusted definition: TaskGate always checks its calls."""
    setattr(fn, ACTS_ATTR, True)
    return fn


def tool_spec(fn: Tool) -> ToolSpec:
    """The tool's definition from the same source `add_tool` uses: trusted developer metadata."""
    return ToolSpec(name=fn.__name__, description=inspect.getdoc(fn) or "",
                    parameters=TypeAdapter(fn).json_schema(), declared_acts=bool(getattr(fn, ACTS_ATTR, False)))


def as_text(result: Any) -> str:
    """The string the agent sees, as `BasicAgent._call_tool` builds it: JSON unless already a string."""
    return result if isinstance(result, str) else json.dumps(result, default=str)


class ToolGuard:
    """Shared per-session state for a set of guarded tools: the gate, call ids and tool specs."""

    def __init__(self, gate: TaskGate, on_sync: Callable[[], None] | None = None) -> None:
        self.gate = gate
        self.on_sync = on_sync
        self.specs: dict[str, ToolSpec] = {}
        self._ids = itertools.count(1)
        self.blocked = False  # set when the retry limit is hit

    def next_id(self) -> str:
        return f"c{next(self._ids)}"

    def wrap(self, fn: Tool) -> Tool:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"nlip_agents tools must be async: {fn.__name__}")
        self.specs[fn.__name__] = tool_spec(fn)
        guard = self

        @functools.wraps(fn)
        async def guarded(**kwargs: Any) -> str:
            gate = guard.gate
            call = ToolCallRepr(id=guard.next_id(), name=fn.__name__, args=kwargs)
            if guard.blocked:
                raise GateBlocked(BLOCKED_LIMIT)
            if guard.on_sync is not None:
                guard.on_sync()
            verdict = gate.check_action("", [call], tool_specs=guard.specs)[0]
            if not verdict.aligned:
                text = verdict.feedback or "[TaskGate] This tool call was blocked."
                gate.record_call(call, text)
                if gate.rounds_exceeded:  # counts consecutive blocked calls
                    guard.blocked = True
                    gate.trace.log("gate.blocked", source=fn.__name__, input=f"retry limit {gate.cfg.max_rounds}")
                    raise GateBlocked(BLOCKED_LIMIT)
                return text
            try:
                output = as_text(await fn(**kwargs))
            except Exception as e:  # noqa: BLE001 - BasicAgent catches nothing; a tool error must not end the session
                output = f"Error: tool {fn.__name__} failed: {e}"
            text, _ = gate.check_observation(call, output)
            if guard.on_sync is not None:
                guard.on_sync()
            gate.record_call(call, text)
            return text

        guarded.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
        return guarded


def guard_tools(tools: list[Tool], guard: ToolGuard) -> list[Tool]:
    return [guard.wrap(fn) for fn in tools]

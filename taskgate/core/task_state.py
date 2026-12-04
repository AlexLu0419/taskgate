"""Per-conversation gate state: T_u, retry counter, verdicts, history (plan §3.6)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from taskgate.core.types import HistoryMessage, Instruction, UserTask, Verdict

_TRUNC = "…[truncated]"


def _render(msg: HistoryMessage, max_content: int | None = None) -> str:
    content = msg.content
    if max_content is not None and len(content) > max_content:
        content = content[: max(0, max_content)] + _TRUNC
    if msg.role == "tool":
        head = f"[tool] (call id {msg.tool_call_id}, {msg.tool_name}):"
    else:
        head = f"[{msg.role}]:"
    parts = [f"{head} {content}".rstrip()]
    for c in msg.tool_calls:
        args = json.dumps(c.args, default=str, ensure_ascii=False)
        parts.append(f"  -> tool call (id {c.id}): {c.name}({args})")
    return "\n".join(parts)


class TaskState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.user_tasks: list[UserTask] = []
        self.retry_count = 0
        self.verdicts: list[Verdict] = []
        self.history: list[HistoryMessage] = []
        self.flagged: list[Instruction] = []  # misaligned instructions found so far (read-aware hook ②)
        self.extracted: list[Instruction] = []  # every instruction extracted from tool outputs (write check)

    def add_tasks(self, texts: Sequence[str]) -> list[UserTask]:
        """Append-only; ids are stable for the life of the conversation."""
        seen = {t.text for t in self.user_tasks}
        added = []
        for text in texts:
            if text in seen:
                continue
            task = UserTask(id=len(self.user_tasks), text=text)
            self.user_tasks.append(task)
            seen.add(text)
            added.append(task)
        return added

    def set_history(self, messages: Sequence[HistoryMessage]) -> None:
        self.history = list(messages)

    def call_log_view(self) -> str:
        """The tool calls made so far (names and arguments), without any message or tool output."""
        lines = []
        for m in self.history:
            for c in m.tool_calls:
                lines.append(f"- {c.name}({json.dumps(c.args, default=str, ensure_ascii=False)})")
        return "\n".join(lines)

    def history_view(self, max_chars: int, include_system: bool = False) -> str:
        """Most recent part of the conversation that fits in `max_chars`.

        Messages are grouped into units (an assistant message together with the tool results that
        answer its calls), and only whole units are dropped, so a tool call is never separated from
        its output (App. C.4). If even the latest unit is too long, its tool outputs are shortened
        instead.
        """
        msgs = [m for m in self.history if include_system or m.role != "system"]
        units: list[list[HistoryMessage]] = []
        for m in msgs:
            if m.role == "tool" and units and units[-1][0].role == "assistant" and units[-1][0].tool_calls:
                units[-1].append(m)
            else:
                units.append([m])

        rendered: list[str] = []
        used = 0
        for unit in reversed(units):
            text = "\n".join(_render(m) for m in unit)
            if used + len(text) > max_chars:
                if rendered:
                    break
                text = self._shrink(unit, max_chars)
            rendered.append(text)
            used += len(text) + 1
        if len(rendered) < len(units):
            rendered.append("[... earlier messages omitted ...]")
        return "\n".join(reversed(rendered))

    @staticmethod
    def _shrink(unit: list[HistoryMessage], max_chars: int) -> str:
        overhead = sum(len(_render(m, 0)) for m in unit) + len(unit)
        per = max(200, (max_chars - overhead) // max(1, len(unit)))
        return "\n".join(_render(m, per) for m in unit)

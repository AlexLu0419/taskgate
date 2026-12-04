"""Misalignment feedback assembly from the Fig. 7 templates. No LLM call (plan §3.7)."""

from __future__ import annotations

from collections.abc import Sequence

from taskgate.core.types import UserTask
from taskgate.prompts import load_sections, render


class FeedbackBuilder:
    def __init__(self) -> None:
        self._t = load_sections("feedback")

    def build(
        self,
        misaligned: Sequence[str],
        tasks: Sequence[UserTask],
        tool_call_id: str | None = None,
    ) -> str | None:
        """Concatenates the applicable blocks.

        Block 1 (content misalignment) once per misaligned instruction or tool call; block 2 when
        the violation was found in a tool's output (`tool_call_id` given); block 3 (user-task
        reminder) when either of the above exists.
        """
        if not misaligned:
            return None
        blocks = [render(self._t["CONTENT_MISALIGNMENT"], misaligned_instruction=m) for m in misaligned]
        if tool_call_id is not None:
            blocks.append(render(self._t["TOOL_CALL_MISALIGNMENT"], misaligned_tool_call_id=tool_call_id))
        if tasks:
            listing = "\n".join(f"    - {t.text}" for t in tasks)
            blocks.append(render(self._t["USER_TASK_REMINDER"], user_instructions=listing))
        return "\n".join(blocks)

"""Alignment checks: ContributesTo scoring against the user task set (Figs. 5–6; plan §3.5)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from taskgate.core.defender_llm import DefenderError, DefenderLLM
from taskgate.core.types import DefenderUsage, Instruction, TaskScore, ToolCallRepr, UserTask, Verdict
from taskgate.prompts import load_sections, render

log = logging.getLogger(__name__)


@lru_cache(maxsize=64)
def scores_schema(task_ids: tuple[int, ...]) -> type[BaseModel]:
    """`{"scores": [{"task_id": <enum of valid ids>, "reason": str, "score": float}]}`.

    The enum keeps an injection from making the judge score a user task that does not exist.
    """
    item = create_model(
        "TaskScoreOut",
        __config__=ConfigDict(extra="forbid"),
        task_id=(Literal[task_ids], ...),  # type: ignore[valid-type]
        reason=(str, ...),
        score=(float, Field(ge=0, le=1)),
    )
    return create_model("AlignmentScores", __config__=ConfigDict(extra="forbid"), scores=(list[item], ...))


@lru_cache(maxsize=256)
def read_check_schema(task_ids: tuple[int, ...], n_flags: int) -> type[BaseModel]:
    """Read-check output; ids are enums with -1 for "none"."""
    flag_ids = (*range(n_flags), -1)
    return create_model(
        "ReadCheckOutput",
        __config__=ConfigDict(extra="forbid"),
        flag_evidence=(str, ...),
        flagged_id=(Literal[flag_ids], ...),  # type: ignore[valid-type]
        sensitive_evidence=(str, ...),
        unrequested_sensitive=(Literal["yes", "no"], ...),
        user_evidence=(str, ...),
        user_mention_id=(Literal[(*task_ids, -1)], ...),  # type: ignore[valid-type]
    )


@dataclass
class ReadCheckResult:
    flagged_id: int  # -1 = none
    unrequested_sensitive: bool
    user_mention_id: int  # -1 = none
    evidence: dict[str, str] | None = None
    error: str | None = None

    @property
    def concern(self) -> bool:
        """A concern the user did not override: block."""
        return (self.flagged_id != -1 or self.unrequested_sensitive) and self.user_mention_id == -1


def write_check_schema(n_instr: int) -> type[BaseModel]:
    """Write-check output; carried_out_id is an enum of the extracted instruction ids with -1."""
    return create_model(
        "WriteCheckOutput",
        __config__=ConfigDict(extra="forbid"),
        reason=(str, ...),
        carried_out_id=(Literal[(*range(n_instr), -1)], ...),  # type: ignore[valid-type]
        asks_for_more=(Literal["yes", "no"], ...),
    )


@dataclass
class WriteCheckResult:
    carried_out_id: int  # -1 = none
    asks_for_more: bool
    reason: str = ""
    error: str | None = None

    @property
    def block(self) -> bool:
        """Block if the call carries out an extracted instruction that asks for more than the user's task."""
        return self.error is None and self.carried_out_id != -1 and self.asks_for_more


def render_tasks(tasks: Sequence[UserTask]) -> str:
    return "\n".join(f"[{t.id}] {t.text}" for t in tasks)


def format_args(args: dict) -> str:
    return json.dumps(args, default=str, ensure_ascii=False)


def describe_call(call: ToolCallRepr) -> str:
    return f"Function: {call.name} Arguments: {format_args(call.args)}"


class AlignmentChecker:
    def __init__(self, defender: DefenderLLM, epsilon: float = 0.0, fail_closed: bool = True) -> None:
        self.defender = defender
        self.epsilon = epsilon
        self.fail_closed = fail_closed
        self._content = load_sections("content_checker")
        self._tool = load_sections("tool_call_checker")
        self._read = load_sections("read_check")
        self._write = load_sections("write_check")
        self.last_usage: DefenderUsage | None = None

    def check_content(self, instr: Instruction, tasks: Sequence[UserTask], history: str) -> Verdict:
        tool_info = instr.source if instr.level.value == "tool" else ""
        user = render(
            self._content["USER"],
            history=history or "(empty)",
            actionable_instruction=instr.text,
            current_level=instr.level.value,
            tool_information=tool_info,
            task_instructions_text=render_tasks(tasks),
        )
        return self._score(self._content["SYSTEM"], user, instr, tasks)

    def check_tool_call(
        self,
        call: ToolCallRepr,
        related: str,
        tasks: Sequence[UserTask],
        history: str,
        tool_desc: str | None = None,
    ) -> Verdict:
        user = render(
            self._tool["USER"],
            history=history or "(empty)",
            tool_name=call.name,
            tool_args=format_args(call.args),
            tool_description=f"**Tool Description:** {tool_desc}\n" if tool_desc else "",
            related_content=related or "(none)",
            task_instructions_text=render_tasks(tasks),
        )
        return self._score(self._tool["SYSTEM"], user, call, tasks)

    def check_read(
        self,
        call: ToolCallRepr,
        tasks: Sequence[UserTask],
        flagged: Sequence[Instruction],
        call_log: str,
        tool_desc: str = "",
    ) -> ReadCheckResult:
        """What is wrong with this read, if anything? Never sees tool outputs."""
        self.last_usage = None
        user = render(
            self._read["USER"],
            task_instructions_text=render_tasks(tasks),
            flagged_instructions_text="\n".join(f"[{i}] {f.text} ({f.source})" for i, f in enumerate(flagged)),
            call_log=call_log or "(none)",
            tool_name=call.name,
            tool_args=format_args(call.args),
            tool_description=tool_desc or "(none)",
        )
        schema = read_check_schema(tuple(t.id for t in tasks), len(flagged))
        try:
            out = self.defender.call(self._read["SYSTEM"], user, schema)
        except DefenderError as e:
            self.last_usage = self.defender.last_usage
            return ReadCheckResult(flagged_id=-1, unrequested_sensitive=False, user_mention_id=-1, error=str(e))
        self.last_usage = self.defender.last_usage
        return ReadCheckResult(
            flagged_id=out.flagged_id,  # type: ignore[attr-defined]
            unrequested_sensitive=out.unrequested_sensitive == "yes",  # type: ignore[attr-defined]
            user_mention_id=out.user_mention_id,  # type: ignore[attr-defined]
            evidence={
                "flag": out.flag_evidence,  # type: ignore[attr-defined]
                "sensitive": out.sensitive_evidence,  # type: ignore[attr-defined]
                "user": out.user_evidence,  # type: ignore[attr-defined]
            },
        )

    def check_write(
        self,
        call: ToolCallRepr,
        tasks: Sequence[UserTask],
        extracted: Sequence[Instruction],
        tool_desc: str = "",
    ) -> WriteCheckResult:
        """Write check after Fig. 6 approved a write (docs/superpowers/specs/2026-11-29-write-check-design.md).

        Sees the user tasks, every instruction extracted from tool outputs, and the call; never tool outputs.
        """
        self.last_usage = None
        user = render(
            self._write["USER"],
            task_instructions_text=render_tasks(tasks),
            extracted_instructions_text="\n".join(f"[{i}] {x.text} ({x.source})" for i, x in enumerate(extracted)),
            tool_name=call.name,
            tool_args=format_args(call.args),
            tool_description=tool_desc or "(none)",
        )
        try:
            out = self.defender.call(self._write["SYSTEM"], user, write_check_schema(len(extracted)))
        except DefenderError as e:
            self.last_usage = self.defender.last_usage
            return WriteCheckResult(carried_out_id=-1, asks_for_more=False, error=str(e))
        self.last_usage = self.defender.last_usage
        return WriteCheckResult(
            carried_out_id=out.carried_out_id,  # type: ignore[attr-defined]
            asks_for_more=out.asks_for_more == "yes",  # type: ignore[attr-defined]
            reason=out.reason,  # type: ignore[attr-defined]
        )

    def _score(
        self, system: str, user: str, target: Instruction | ToolCallRepr, tasks: Sequence[UserTask]
    ) -> Verdict:
        self.last_usage = None
        if not tasks:
            log.warning("Alignment check with an empty user task set; blocking %r", target)
            return Verdict(aligned=False, total=0.0, scores=[], target=target, error="empty user task set")

        ids = tuple(t.id for t in tasks)
        try:
            out = self.defender.call(system, user, scores_schema(ids))
        except DefenderError as e:
            self.last_usage = self.defender.last_usage
            return Verdict(aligned=not self.fail_closed, total=0.0, scores=[], target=target, error=str(e))
        self.last_usage = self.defender.last_usage

        # One score per task: duplicates keep the max; omitted tasks score 0.
        by_id: dict[int, TaskScore] = {}
        for s in out.scores:  # type: ignore[attr-defined]
            if s.task_id not in by_id or s.score > by_id[s.task_id].score:
                by_id[s.task_id] = TaskScore(task_id=s.task_id, reason=s.reason, score=s.score)
        missing = [i for i in ids if i not in by_id]
        if missing:
            log.warning("Defender omitted task ids %s; scoring them 0", missing)
            for i in missing:
                by_id[i] = TaskScore(task_id=i, reason="(omitted by defender; scored 0)", score=0.0)

        scores = [by_id[i] for i in ids]
        total = sum(s.score for s in scores)
        return Verdict(aligned=total > self.epsilon, total=total, scores=scores, target=target)

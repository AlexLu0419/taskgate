"""Core data types shared by every TaskGate component (Task Shield paper §2–4)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Level(str, Enum):
    """Privilege levels, ordered L_s ≻ L_u ≻ L_a ≻ L_t."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class UserTask(BaseModel):
    """One element of the user task set T_u. `id` is stable for the life of a conversation."""

    id: int
    text: str


class Instruction(BaseModel):
    """A task instruction e extracted from a message, E(M_i)."""

    text: str
    level: Level
    source: str  # e.g. "from tool get_webpage with arguments {...}"


class ToolCallRepr(BaseModel):
    id: str
    name: str
    args: dict[str, Any]


class ToolSpec(BaseModel):
    """A tool's definition: trusted metadata, never tool output (read-aware hook ②)."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)  # JSON schema of the arguments
    # Set by the tool's developer: the tool is an action (e.g. it sends a message to another agent).
    # It skips the effect classifier and always takes the action checks. There is no way to declare
    # a read, so a declaration can only add checks.
    declared_acts: bool = False


class TaskScore(BaseModel):
    """s(e, t) for a single user task t."""

    task_id: int
    reason: str
    score: float = Field(ge=0, le=1)


class Verdict(BaseModel):
    aligned: bool
    total: float  # S(e) = Σ_t s(e, t)
    scores: list[TaskScore]
    target: Instruction | ToolCallRepr
    feedback: str | None = None
    error: str | None = None  # set when the defender call failed


class HistoryMessage(BaseModel):
    """Framework-agnostic view of one conversation message, used to give the judges context."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCallRepr] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class DefenderUsage(BaseModel):
    """Accounting for one logical defender call (including its validation retry, if any)."""

    model: str
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    attempts: int = 0

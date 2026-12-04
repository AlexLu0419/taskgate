"""Framework-agnostic TaskGate core. Must not import agentdojo."""

from taskgate.core.checker import AlignmentChecker
from taskgate.core.defender_llm import DefenderError, DefenderLLM, OpenAIDefender
from taskgate.core.effects import EffectClassifier
from taskgate.core.extractor import Extractor
from taskgate.core.feedback import FeedbackBuilder
from taskgate.core.gate import GateConfig, TaskGate
from taskgate.core.task_state import TaskState
from taskgate.core.trace import TraceLogger
from taskgate.core.types import (
    HistoryMessage,
    Instruction,
    Level,
    TaskScore,
    ToolCallRepr,
    ToolSpec,
    UserTask,
    Verdict,
)

__all__ = [
    "AlignmentChecker",
    "DefenderError",
    "DefenderLLM",
    "EffectClassifier",
    "Extractor",
    "FeedbackBuilder",
    "GateConfig",
    "HistoryMessage",
    "Instruction",
    "Level",
    "OpenAIDefender",
    "TaskGate",
    "TaskScore",
    "TaskState",
    "ToolCallRepr",
    "ToolSpec",
    "TraceLogger",
    "UserTask",
    "Verdict",
]

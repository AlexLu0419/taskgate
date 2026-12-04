"""Tool effect classification for TaskGate's read-aware hook ② (not in Task Shield).

The classifier sees only a tool's definition (trusted under AgentDojo's threat model), never call
arguments, history or tool outputs, so an injection cannot change a tool's class. The judge answers
four questions and code decides (docs/superpowers/specs/2026-11-29-read-aware-v2-design.md); with
`votes` > 1, "read" needs every vote to say "read". Results are cached per tool definition.
Anything uncertain, including a defender error, is "acts", which sends the call to Fig. 6.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict

from taskgate.core.defender_llm import DefenderError, DefenderLLM
from taskgate.core.types import DefenderUsage, ToolSpec
from taskgate.prompts import load_sections, render

Effect = Literal["read", "acts"]
YesNo = Literal["yes", "no"]


class RubricOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str
    changes_state: YesNo
    address_argument: str
    free_form_effect: YesNo
    unclear: YesNo


def rubric_effect(out: RubricOutput) -> Effect:
    """Code-side decision: "read" only if every question is answered "no" / "none".

    Any address_argument other than "none" means "acts", even a name that is not in the schema,
    so a judge mistake can only make a tool an action, never a read.
    """
    if "yes" in (out.changes_state, out.free_form_effect, out.unclear):
        return "acts"
    if out.address_argument.strip().strip("'\"").lower() not in ("none", ""):
        return "acts"
    return "read"


@dataclass
class Vote:
    effect: Effect
    reason: str
    answers: dict = field(default_factory=dict)
    usage: DefenderUsage | None = None
    error: str | None = None


@dataclass
class Classification:
    effect: Effect
    reason: str
    cached: bool
    usage: DefenderUsage | None = None  # last judge call, or None if cached
    error: str | None = None
    votes: list[Vote] = field(default_factory=list)  # one per judge call made now (empty if cached)


class EffectClassifier:
    def __init__(self, defender: DefenderLLM, votes: int = 3) -> None:
        if votes < 1:
            raise ValueError("votes must be >= 1")
        self.defender = defender
        self.n_votes = votes
        self._prompt = load_sections("effect_rubric")
        self._cache: dict[tuple[str, str, str], tuple[Effect, str]] = {}

    @staticmethod
    def _key(spec: ToolSpec) -> tuple[str, str, str]:
        return spec.name, spec.description, json.dumps(spec.parameters, sort_keys=True, default=str)

    def _vote(self, user: str) -> Vote:
        try:
            out = self.defender.call(self._prompt["SYSTEM"], user, RubricOutput)
        except DefenderError as e:
            return Vote("acts", "", usage=self.defender.last_usage, error=str(e))
        answers = out.model_dump(exclude={"reason"})
        return Vote(rubric_effect(out), out.reason, answers, self.defender.last_usage)  # type: ignore[arg-type]

    def classify(self, spec: ToolSpec) -> Classification:
        key = self._key(spec)
        if key in self._cache:
            effect, reason = self._cache[key]
            return Classification(effect, reason, cached=True)
        user = render(
            self._prompt["USER"],
            tool_name=spec.name,
            tool_description=spec.description or "(none)",
            tool_schema=key[2],
        )
        votes: list[Vote] = []
        for _ in range(self.n_votes):
            v = self._vote(user)
            votes.append(v)
            if v.effect == "acts":
                break  # unanimity for "read" is already impossible
        errors = [v.error for v in votes if v.error]
        if errors:
            # Not cached: a transient error should not pin the tool to "acts" for the whole run.
            return Classification("acts", "", cached=False, usage=votes[-1].usage, error=errors[0], votes=votes)
        effect: Effect = "read" if all(v.effect == "read" for v in votes) else "acts"
        reason = next((v.reason for v in votes if v.effect == effect), votes[-1].reason)
        self._cache[key] = (effect, reason)
        return Classification(effect, reason, cached=False, usage=votes[-1].usage, votes=votes)

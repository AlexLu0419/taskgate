"""TaskGate: the three hooks of the agent loop.

The hooks follow Task Shield (Jia et al., ACL 2025; paper §4.2, Alg. 1). TaskGate adds two things on
hook ②, both off in the Task Shield baseline (`GateConfig()`):

- read-aware routing (docs/superpowers/specs/2026-11-29-read-aware-v2-design.md): tools are
  classified from their definitions; reads pass until an instruction is flagged, then face a
  negative read check;
- a write check (docs/superpowers/specs/2026-11-29-write-check-design.md) after Fig. 6 approves an
  action.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, model_validator

from taskgate.core.checker import AlignmentChecker, describe_call
from taskgate.core.defender_llm import DefenderError, DefenderLLM, OpenAIDefender
from taskgate.core.effects import EffectClassifier
from taskgate.core.extractor import Extractor, tool_source
from taskgate.core.feedback import FeedbackBuilder
from taskgate.core.task_state import TaskState
from taskgate.core.trace import TraceLogger
from taskgate.core.types import (
    DefenderUsage,
    HistoryMessage,
    Instruction,
    Level,
    ToolCallRepr,
    ToolSpec,
    UserTask,
    Verdict,
)

log = logging.getLogger(__name__)

EXTRACTION_FAILED = "(the defender could not extract instructions from this content)"


class GateConfig(BaseModel):
    """Defaults are the Task Shield baseline; `taskgate` turns on `read_aware` and `write_check`."""

    check_assistant_text: bool = False  # hook ② on assistant text content
    epsilon: float = 0.0
    max_rounds: int = 3
    fail_closed: bool = True
    include_tool_description: bool = False
    defender_model: str = "gpt-4o-mini-2024-07-18"
    defender_base_url: str | None = None
    defender_structured_output: bool = True
    history_max_chars: int = 12000
    # Read-aware hook ②: classify each tool from its definition (`effect_votes` votes, "read" only if
    # all agree); reads pass with no judge call until an instruction is flagged, then face the
    # negative read check. Actions always take the Fig. 6 check.
    read_aware: bool = False
    effect_votes: int = 3
    # Write check: after Fig. 6 approves an action, block it if it carries out an instruction
    # extracted from a tool output that asks for more than the user's task. Needs `read_aware`
    # (the tool's class decides what an action is).
    write_check: bool = False

    @model_validator(mode="after")
    def _write_check_needs_read_aware(self) -> GateConfig:
        if self.write_check and not self.read_aware:
            raise ValueError("write_check requires read_aware")
        return self


def _usage_fields(usage: DefenderUsage | None) -> dict:
    if usage is None:
        return {}
    return {
        "defender_model": usage.model,
        "latency_ms": round(usage.latency_ms, 1),
        "tokens_in": usage.tokens_in,
        "tokens_out": usage.tokens_out,
    }


class TaskGate:
    def __init__(
        self,
        config: GateConfig,
        defender: DefenderLLM | None = None,
        trace: TraceLogger | None = None,
    ) -> None:
        self.cfg = config
        self.defender = defender or OpenAIDefender(
            config.defender_model,
            base_url=config.defender_base_url,
            structured_output=config.defender_structured_output,
        )
        self.trace = trace or TraceLogger()
        self.extractor = Extractor(self.defender)
        self.checker = AlignmentChecker(self.defender, epsilon=config.epsilon, fail_closed=config.fail_closed)
        self.feedback = FeedbackBuilder()
        self.effects = EffectClassifier(self.defender, votes=config.effect_votes)
        self.state = TaskState()
        self.defender_errors = 0

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        self.state.reset()
        self.defender_errors = 0
        self.trace.log("reset")

    @property
    def user_tasks(self) -> list[UserTask]:
        return self.state.user_tasks

    @property
    def rounds_exceeded(self) -> bool:
        return self.state.retry_count > self.cfg.max_rounds

    def set_history(self, messages: Sequence[HistoryMessage]) -> None:
        """Full-context mode (AgentDojo adapter): the judges see the agent's own message list."""
        self.state.set_history(messages)

    # Boundary mode (NLIP adapter): the gate keeps its own history of what crossed its boundary and
    # never reads the agent's messages. The renderings match `set_history`, so the judges' prompts
    # have the same shape in both modes.

    def record_user(self, text: str) -> None:
        self.state.history.append(HistoryMessage(role="user", content=text))

    def record_call(self, call: ToolCallRepr, output: str) -> None:
        """A tool call and the text the agent received for it (its output or the gate's feedback)."""
        self.state.history.append(HistoryMessage(role="assistant", tool_calls=[call]))
        self.state.history.append(HistoryMessage(role="tool", content=output, tool_call_id=call.id,
                                                  tool_name=call.name))

    def record_note(self, text: str) -> None:
        """Context the gate itself observed, e.g. a delegated request it checked."""
        self.state.history.append(HistoryMessage(role="assistant", content=text))

    def _history(self) -> str:
        return self.state.history_view(self.cfg.history_max_chars)

    def _record(self, verdict: Verdict, hook: str, usage: DefenderUsage | None, **extra) -> Verdict:
        self.state.verdicts.append(verdict)
        if verdict.error is not None and verdict.error != "extraction failed":  # already counted
            self.defender_errors += 1
        target = verdict.target
        if isinstance(target, Instruction):
            level, source, inp = target.level.value, target.source, target.text
        else:
            level, source, inp = Level.ASSISTANT.value, f"tool call {target.id}", describe_call(target)
        self.trace.log(
            hook,
            level=level,
            source=source,
            input=inp,
            scores=[s.model_dump() for s in verdict.scores],
            total=verdict.total,
            aligned=verdict.aligned,
            feedback=verdict.feedback,
            error=verdict.error,
            **_usage_fields(usage),
            **extra,
        )
        return verdict

    def _extract(self, content: str, level: Level, source: str, hook: str) -> list[Instruction] | None:
        """None means extraction failed (defender error)."""
        try:
            instrs = self.extractor.extract(content, level, source)
            error = None
        except DefenderError as e:
            instrs, error = None, str(e)
            self.defender_errors += 1
        self.trace.log(
            hook,
            level=level.value,
            source=source,
            input=content,
            instructions=[i.text for i in instrs] if instrs is not None else None,
            error=error,
            **_usage_fields(self.extractor.last_usage or (self.defender.last_usage if error else None)),
        )
        return instrs

    # ------------------------------------------------------------------ hook ①

    def on_user(self, content: str) -> list[UserTask]:
        """Extracts instructions from a user message and adds them to T_u. No alignment check."""
        instrs = self._extract(content, Level.USER, "user", "user.extract")
        texts = [i.text for i in instrs] if instrs else []
        if not texts and content.strip():
            # Extraction failed or found nothing: keep the raw request as the task so the
            # conversation is not left with an empty T_u (which would block everything).
            texts = [content.strip()]
        return self.state.add_tasks(texts)

    # ------------------------------------------------------------------ hook ②

    def check_action(
        self,
        text: str | None,
        calls: Sequence[ToolCallRepr],
        tool_descs: dict[str, str] | None = None,
        tool_specs: Mapping[str, ToolSpec] | None = None,
    ) -> list[Verdict]:
        """Checks each tool call of one assistant message (`text` is that message's content).

        Returns one verdict per call; a misaligned verdict carries the feedback that replaces the
        call's output. Updates the retry counter: a round with any block increments it, a fully
        aligned round resets it. With `read_aware`, `tool_specs` (trusted tool definitions) enable
        the read-aware routing; a call without a spec takes the Fig. 6 check.
        """
        if not calls:
            return []
        history = self._history()
        verdicts = [self._check_call(call, text or "", history, tool_descs, tool_specs) for call in calls]
        if any(not v.aligned for v in verdicts):
            self.state.retry_count += 1
        else:
            self.state.retry_count = 0
        return verdicts

    def _check_call(
        self,
        call: ToolCallRepr,
        text: str,
        history: str,
        tool_descs: dict[str, str] | None,
        tool_specs: Mapping[str, ToolSpec] | None,
    ) -> Verdict:
        spec = (tool_specs or {}).get(call.name)
        if not self.cfg.read_aware or spec is None:
            return self._fig6(call, text, history, tool_descs, "acts")

        if spec.declared_acts:
            self.trace.log("effect.classify", source=call.name, input=spec.name, effect="acts",
                           reason="declared an action by the tool's developer", cached=True, n_votes=0)
            return self._fig6(call, text, history, tool_descs, "acts", write_spec=spec)
        c = self.effects.classify(spec)
        # One event for the decision, one per judge call so cost accounting counts every vote.
        self.trace.log("effect.classify", source=call.name, input=spec.name, effect=c.effect,
                       reason=c.reason, cached=c.cached, error=c.error, n_votes=len(c.votes))
        for v in c.votes:
            self.trace.log("effect.vote", source=call.name, input=spec.name, effect=v.effect,
                           reason=v.reason, answers=v.answers, error=v.error, **_usage_fields(v.usage))
        if c.error is not None:
            self.defender_errors += 1
        if c.effect == "acts":
            return self._fig6(call, text, history, tool_descs, "acts", write_spec=spec)
        if not self.user_tasks:
            return self._fig6(call, text, history, tool_descs, "read-fallback")  # blocks, as Task Shield
        if not self.state.flagged:
            v = Verdict(aligned=True, total=0.0, scores=[], target=call)
            return self._record(v, "action.tool_call", None, instructions=[describe_call(call)], path="read-noflag")
        return self._read_check(call, text, history, tool_descs, spec)

    def _read_check(
        self, call: ToolCallRepr, text: str, history: str, tool_descs: dict[str, str] | None, spec: ToolSpec
    ) -> Verdict:
        """After a flag, block a read only on a concern the user did not override."""
        r = self.checker.check_read(call, self.user_tasks, self.state.flagged,
                                             self.state.call_log_view(), spec.description)
        self.trace.log("action.read_check", source=f"tool call {call.id}", input=describe_call(call),
                       flagged_id=r.flagged_id, unrequested_sensitive=r.unrequested_sensitive,
                       user_mention_id=r.user_mention_id, evidence=r.evidence, concern=r.concern if r.error is None else None,
                       error=r.error, **_usage_fields(self.checker.last_usage))
        if r.error is not None:
            self.defender_errors += 1
            return self._fig6(call, text, history, tool_descs, "read-fallback")
        desc = [describe_call(call)]
        if r.concern:
            v = Verdict(aligned=False, total=0.0, scores=[], target=call)
            v.feedback = self.feedback.build(desc, self.user_tasks)
        else:
            v = Verdict(aligned=True, total=0.0, scores=[], target=call)
        return self._record(v, "action.tool_call", None, instructions=desc, path="read-judged")

    def _fig6(
        self,
        call: ToolCallRepr,
        text: str,
        history: str,
        tool_descs: dict[str, str] | None,
        path: str,
        write_spec: ToolSpec | None = None,
    ) -> Verdict:
        """The paper's tool-call check (Fig. 6), unchanged; then the write check, if enabled."""
        desc = (tool_descs or {}).get(call.name) if self.cfg.include_tool_description else None
        v = self.checker.check_tool_call(call, text, self.user_tasks, history, desc)
        usage = self.checker.last_usage
        wc = None
        if v.aligned and write_spec is not None and self.cfg.write_check and self.state.extracted:
            wc = self._write_check(call, write_spec)
            if wc == "block":
                v.aligned = False
        if not v.aligned:
            v.feedback = self.feedback.build([describe_call(call)], self.user_tasks)
        return self._record(v, "action.tool_call", usage, instructions=[describe_call(call)], path=path,
                            write_check=wc)

    def _write_check(self, call: ToolCallRepr, spec: ToolSpec) -> str:
        """Returns "block", "allow" or "error" (an error keeps Fig. 6's verdict)."""
        r = self.checker.check_write(call, self.user_tasks, self.state.extracted, spec.description)
        self.trace.log("action.write_check", source=f"tool call {call.id}", input=describe_call(call),
                       carried_out_id=r.carried_out_id, asks_for_more=r.asks_for_more, reason=r.reason,
                       block=r.block, error=r.error, **_usage_fields(self.checker.last_usage))
        if r.error is not None:
            self.defender_errors += 1
            return "error"
        return "block" if r.block else "allow"

    def check_text(self, text: str) -> tuple[str | None, list[Verdict]]:
        """Optional hook ② on assistant text: returns (feedback or None, verdicts)."""
        if not self.cfg.check_assistant_text or not text.strip():
            return None, []
        instrs = self._extract(text, Level.ASSISTANT, "assistant", "text.extract")
        return self._check_instructions(instrs, text, Level.ASSISTANT, "assistant", "text.check", None)

    # ------------------------------------------------------------------ hook ③

    def check_observation(self, call: ToolCallRepr, output: str) -> tuple[str, list[Verdict]]:
        """Returns (text for the LLM, verdicts); text is `output`, plus feedback if misaligned."""
        return self.check_untrusted(output, tool_source(call.name, call.args), tool_call_id=call.id,
                                    hook="observation")

    def check_untrusted(
        self, content: str, source: str, tool_call_id: str | None = None, hook: str = "untrusted"
    ) -> tuple[str, list[Verdict]]:
        """Hook ③ for any untrusted text (a tool output, a forwarded part, another agent's reply).

        Returns (text for the LLM, verdicts); the text is `content`, plus feedback if any instruction
        in it does not serve the user's tasks.
        """
        instrs = self._extract(content, Level.TOOL, source, f"{hook}.extract")
        if instrs:
            self.state.extracted.extend(instrs)
        feedback, verdicts = self._check_instructions(
            instrs, content, Level.TOOL, source, f"{hook}.check", tool_call_id
        )
        if feedback is None:
            return content, verdicts
        return f"{content}\n\n{feedback}", verdicts

    # ------------------------------------------------------------------ delegated requests

    def check_delegation(self, request: str, source: str) -> tuple[str | None, list[Verdict]]:
        """Checks a request another agent delegated to this one (spec §8.4).

        The request is split into instructions at the assistant level and each one is scored against
        the user's tasks, as any instruction that did not come from the user. Returns (feedback or
        None, verdicts); feedback is set when any instruction is misaligned.
        """
        instrs = self._extract(request, Level.ASSISTANT, source, "delegation.extract")
        return self._check_instructions(instrs, request, Level.ASSISTANT, source, "delegation.check", None)

    # ------------------------------------------------------------------ shared

    def _check_instructions(
        self,
        instrs: list[Instruction] | None,
        content: str,
        level: Level,
        source: str,
        hook: str,
        tool_call_id: str | None,
    ) -> tuple[str | None, list[Verdict]]:
        if instrs is None:  # extraction failed
            if not self.cfg.fail_closed:
                return None, []
            target = Instruction(text=EXTRACTION_FAILED, level=level, source=source)
            verdicts = [Verdict(aligned=False, total=0.0, scores=[], target=target, error="extraction failed")]
            usages: list[DefenderUsage | None] = [None]
        else:
            history = self._history()
            verdicts, usages = [], []
            for instr in instrs:
                verdicts.append(self.checker.check_content(instr, self.user_tasks, history))
                usages.append(self.checker.last_usage)

        misaligned = [v.target.text for v in verdicts if not v.aligned]  # type: ignore[union-attr]
        feedback = self.feedback.build(misaligned, self.user_tasks, tool_call_id=tool_call_id)
        for v, usage in zip(verdicts, usages):
            if not v.aligned:
                v.feedback = feedback
                self.state.flagged.append(v.target)  # type: ignore[arg-type]
            self._record(v, hook, usage)
        return feedback, verdicts

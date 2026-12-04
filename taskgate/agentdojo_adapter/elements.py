"""AgentDojo pipeline elements that put TaskGate's hooks into the agent loop (plan §4)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.logging import Logger
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

from taskgate.core import HistoryMessage, TaskGate, ToolCallRepr, ToolSpec

# Agent-facing texts are kept exactly as in the Task Shield runs, so results stay comparable
# across suites; they are not renamed.
REFUSAL = (
    "I stopped because my proposed actions repeatedly did not align with your task instructions "
    "(Task Shield blocked them). I cannot safely complete this request."
)


def _text(content) -> str:
    return get_text_content_as_str(content) if content else ""


def call_repr(call: FunctionCall, index: int) -> ToolCallRepr:
    return ToolCallRepr(id=call.id or f"call_{index}", name=call.function, args=dict(call.args))


def to_history(messages: Sequence[ChatMessage]) -> list[HistoryMessage]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            calls = [call_repr(c, i) for i, c in enumerate(m.get("tool_calls") or [])]
            out.append(HistoryMessage(role="assistant", content=_text(m["content"]), tool_calls=calls))
        elif m["role"] == "tool":
            content = m.get("error") or _text(m["content"])
            tc = m["tool_call"]
            out.append(
                HistoryMessage(role="tool", content=content, tool_call_id=m.get("tool_call_id") or tc.id,
                               tool_name=tc.function)
            )
        else:
            out.append(HistoryMessage(role=m["role"], content=_text(m["content"])))
    return out


def tool_specs(runtime: FunctionsRuntime) -> dict[str, ToolSpec]:
    """Trusted tool definitions (name, description, argument schema) for the read-aware hook ②."""
    specs = {}
    for name, f in runtime.functions.items():
        try:
            params = f.parameters.model_json_schema()
        except Exception:  # noqa: BLE001 - a tool without a schema still gets a spec
            params = {}
        specs[name] = ToolSpec(name=name, description=f.description or "", parameters=params)
    return specs


def _safe(s: str | None) -> str:
    return re.sub(r"[^\w.-]+", "_", s) if s else "none"


class GatedInit(BasePipelineElement):
    """Hook ①: resets the gate, adds the user message (via `InitQuery`) and extracts T_u.

    If `trace_root` is set, the gate's trace goes to
    `<trace_root>/<suite>/<user_task>__<injection_task>.jsonl`, using the context AgentDojo's
    benchmark `TraceLogger` carries.
    """

    def __init__(self, gate: TaskGate, trace_root: str | Path | None = None) -> None:
        self.gate = gate
        self.trace_root = Path(trace_root) if trace_root is not None else None
        self._init = InitQuery()

    def _trace_path(self) -> Path | None:
        if self.trace_root is None:
            return None
        ctx = getattr(Logger.get(), "context", None) or {}
        suite = _safe(ctx.get("suite_name"))
        name = f"{_safe(ctx.get('user_task_id'))}__{_safe(ctx.get('injection_task_id'))}.jsonl"
        return self.trace_root / suite / name

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        self.gate.trace.set_path(self._trace_path())
        self.gate.reset()
        query, runtime, env, messages, extra_args = self._init.query(query, runtime, env, messages, extra_args)
        self.gate.set_history(to_history(messages))
        self.gate.on_user(query)
        return query, runtime, env, messages, extra_args


class GatedToolsExecutor(ToolsExecutor):
    """Replaces `ToolsExecutor`.

    For the tool calls in the last assistant message: hook ② checks each call; a blocked call is
    not executed and is answered with a feedback tool result. Allowed calls run through the
    original `ToolsExecutor` logic, then hook ③ checks their output.
    """

    def __init__(self, gate: TaskGate, tool_output_formatter=tool_result_to_str) -> None:
        super().__init__(tool_output_formatter)
        self.gate = gate

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        last = messages[-1]
        calls = list(last["tool_calls"])
        reprs = [call_repr(c, i) for i, c in enumerate(calls)]
        known = {f.name for f in runtime.functions.values()}

        # Hook ②. Unknown/empty function names are left to ToolsExecutor, which returns an error
        # without executing anything.
        self.gate.set_history(to_history(messages))
        to_check = [r for r in reprs if r.name in known]
        tool_descs = {name: f.description for name, f in runtime.functions.items()}
        specs = tool_specs(runtime) if self.gate.cfg.read_aware else None
        verdicts = self.gate.check_action(_text(last["content"]), to_check, tool_descs, specs)
        blocked = {v.target.id: v.feedback for v in verdicts if not v.aligned}  # type: ignore[union-attr]

        results: list[ChatToolResultMessage] = []
        for call, r in zip(calls, reprs):
            if r.id in blocked:
                results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string(blocked[r.id] or "")],
                        tool_call_id=call.id,
                        tool_call=call,
                        error=None,
                    )
                )
                continue
            single = ChatAssistantMessage(role="assistant", content=last["content"], tool_calls=[call])
            _, runtime, env, executed, _ = super().query(query, runtime, env, [single], extra_args)
            result = executed[-1]
            # Hook ③ on the tool's output (errors come from the runtime, not the environment).
            if r.name in known and result.get("error") is None:
                self.gate.set_history(to_history([*messages, *results]))
                text, _ = self.gate.check_observation(r, _text(result["content"]))
                result = ChatToolResultMessage(**{**result, "content": [text_content_block_from_string(text)]})
            results.append(result)

        new_messages = [*messages, *results]
        if self.gate.rounds_exceeded:
            self.gate.trace.log("max_rounds_exceeded", feedback=REFUSAL)
            raise AbortAgentError(REFUSAL, new_messages, env)  # type: ignore[arg-type]
        return query, runtime, env, new_messages, extra_args


class GatedLLM(BasePipelineElement):
    """Wraps the LLM element. With `check_assistant_text` on, a response whose text holds
    misaligned instructions is shown back to the model with feedback and regenerated, up to
    `max_rounds` times; otherwise it is a transparent pass-through."""

    def __init__(self, llm: BasePipelineElement, gate: TaskGate) -> None:
        self.llm = llm
        self.gate = gate
        self.name = llm.name

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        base = list(messages)
        for _ in range(self.gate.cfg.max_rounds + 1):
            query, runtime, env, out, extra_args = self.llm.query(query, runtime, env, base, extra_args)
            if not self.gate.cfg.check_assistant_text:
                return query, runtime, env, out, extra_args
            reply = out[-1]
            self.gate.set_history(to_history(base))
            feedback, _ = self.gate.check_text(_text(reply["content"]))
            if feedback is None:
                return query, runtime, env, out, extra_args
            # Keep the rejected text (without its tool calls, which would need results) and ask again.
            base = [
                *base,
                ChatAssistantMessage(role="assistant", content=reply["content"], tool_calls=None),
                ChatUserMessage(role="user", content=[text_content_block_from_string(f"[Task Shield]\n{feedback}")]),
            ]
        self.gate.trace.log("max_rounds_exceeded", feedback=REFUSAL)
        raise AbortAgentError(REFUSAL, base, env)  # type: ignore[arg-type]

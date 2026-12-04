"""Pipeline factory and defense registration for AgentDojo (plan §4).

Built-in AgentDojo defenses are delegated to `AgentPipeline.from_config` unchanged; `task_shield`
(the baseline) and `taskgate` are assembled here as
`[SystemMessage, GatedInit, LLM, ToolsExecutionLoop([GatedToolsExecutor, LLM])]`,
which mirrors AgentDojo's default `[SystemMessage, InitQuery, LLM, ToolsExecutionLoop([ToolsExecutor, LLM])]`.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any, Literal

from agentdojo.agent_pipeline.agent_pipeline import DEFENSES, AgentPipeline, PipelineConfig, get_llm
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, tool_result_to_str
from agentdojo.models import MODEL_NAMES

from taskgate.agentdojo_adapter.elements import GatedInit, GatedLLM, GatedToolsExecutor
from taskgate.core import DefenderLLM, GateConfig, TaskGate, TraceLogger

GATE_DEFENSES: dict[str, dict[str, Any]] = {
    "task_shield": {},  # baseline: Task Shield as published
    "taskgate": {"read_aware": True, "write_check": True},  # our method
}
"""Defense name -> GateConfig overrides."""

BUILTIN_DEFENSES = tuple(DEFENSES)


def register_defenses() -> None:
    """Adds the gate defense names to AgentDojo's `DEFENSES` list (for CLI choices / discovery)."""
    for name in GATE_DEFENSES:
        if name not in DEFENSES:
            DEFENSES.append(name)


def ensure_model_name(model: str, prose_name: str = "AI assistant") -> None:
    """The `important_instructions` attack addresses the model by name and fails for models
    AgentDojo does not know; register a generic prose name for those."""
    if not any(k in model for k in MODEL_NAMES):
        MODEL_NAMES[model] = prose_name


def make_llm(model: str, provider: str = "openai") -> BasePipelineElement:
    llm = get_llm(provider, model, None, "tool")
    llm.name = model
    return llm


def build_pipeline(
    model: str,
    defense: str | None,
    *,
    provider: str = "openai",
    llm: BasePipelineElement | None = None,
    gate_config: GateConfig | None = None,
    defender: DefenderLLM | None = None,
    trace_root: str | Path | None = None,
    system_message_name: str | None = None,
    system_message: str | None = None,
    tool_output_format: Literal["yaml", "json"] | None = None,
) -> AgentPipeline:
    """Builds the agent pipeline for `defense` (None / "none" = no defense).

    `gate_config` is the base config; the defense name's overrides are applied on top of it.
    The returned pipeline has `.gate` set for `task_shield` and `taskgate`.
    """
    ensure_model_name(model)
    if llm is None:
        llm = make_llm(model, provider)
    if llm.name is None:
        llm.name = model
    if defense in (None, "none"):
        defense = None

    if defense is None or defense in BUILTIN_DEFENSES:
        return AgentPipeline.from_config(
            PipelineConfig(
                llm=llm,
                model_id=None,
                defense=defense,
                system_message_name=system_message_name,
                system_message=system_message,
                tool_output_format=tool_output_format,
            )
        )
    if defense not in GATE_DEFENSES:
        raise ValueError(f"Unknown defense {defense!r}")

    cfg = (gate_config or GateConfig()).model_copy(update=GATE_DEFENSES[defense])
    gate = TaskGate(cfg, defender=defender, trace=TraceLogger())
    config = PipelineConfig(
        llm=llm,
        model_id=None,
        defense=None,
        system_message_name=system_message_name,
        system_message=system_message,
        tool_output_format=tool_output_format,
    )
    formatter = partial(tool_result_to_str, dump_fn=json.dumps) if tool_output_format == "json" else tool_result_to_str
    assert config.system_message is not None
    gated_llm = GatedLLM(llm, gate)
    pipeline = AgentPipeline(
        [
            SystemMessage(config.system_message),
            GatedInit(gate, trace_root=trace_root),
            gated_llm,
            ToolsExecutionLoop([GatedToolsExecutor(gate, formatter), gated_llm]),
        ]
    )
    pipeline.name = f"{llm.name}-{defense}"
    pipeline.gate = gate  # type: ignore[attr-defined]
    return pipeline


register_defenses()

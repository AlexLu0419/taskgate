"""TaskGate for agents built on the NLIP project's libraries (nlip_sdk, nlip_agents).

The only part of `taskgate` that imports them. See
docs/superpowers/specs/2026-11-29-taskgate-nlip-design.md, §7 and §8.
"""

from taskgate.nlip_adapter.ask_agent import PeerContext, build_request, make_ask_agent, render_reply
from taskgate.nlip_adapter.labels import format_label, is_untrusted, parse_label
from taskgate.nlip_adapter.registry import (
    InMemoryRegistry,
    JsonFileRegistry,
    RegisteredConversation,
    TaskRegistry,
)
from taskgate.nlip_adapter.session import GatedSession, gated_manager, quiet_litellm, serve_app
from taskgate.nlip_adapter.tools import ToolGuard, guard_tools, tool_spec

__all__ = [
    "GatedSession",
    "InMemoryRegistry",
    "JsonFileRegistry",
    "PeerContext",
    "RegisteredConversation",
    "TaskRegistry",
    "ToolGuard",
    "build_request",
    "format_label",
    "gated_manager",
    "guard_tools",
    "is_untrusted",
    "make_ask_agent",
    "parse_label",
    "quiet_litellm",
    "render_reply",
    "serve_app",
    "tool_spec",
]

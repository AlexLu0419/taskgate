"""Session guard: serves an nlip_agents agent behind TaskGate.

`gated_manager(...)` returns a `SessionManager` subclass for nlip_agents' session server
(`nlip_agents.http_server.nlip_session_server`), which creates one instance per session cookie. Each
instance owns one agent and one gate. The agent is built once by `agent_factory` with guarded tools
(plus `ask_agent` if the agent has peers); after that, TaskGate only sees what crosses the boundary:

- the incoming NLIP message (main content, untrusted `level=tool` parts, conversation token, hint);
- the user's request and append-only gate state, read from and synced with the task registry by
  conversation id;
- tool calls and results, through the guarded tools.

It never reads the agent's messages. `NlipManager` from nlip_agents can't be wrapped instead, because
it constructs its own agent with fixed tools.

For each message:

1. **Anchor & sync.** Look up the conversation id; new user requests in the entry go to `on_user`,
   and shared append-only gate state (`flagged` and `extracted` instructions) is pulled from the
   registry. With no valid entry, the caller is the principal (its request goes to `on_user`) unless
   `require_anchor`.
2. **Untrusted parts.** Text parts labeled `level=tool` go through `check_untrusted`.
3. **Delegated request.** With an anchor, main content that is not one of the user's registered
   requests came from another agent: `check_delegation` checks it against the user's tasks; if any
   instruction in it is misaligned, sync state and reply `format=error, subformat=taskgate.blocked`
   without running the agent.
4. **Run** the agent (syncing append-only gate state around tool calls and on completion). If a
   guarded tool hit the retry limit (it raises `GateBlocked`, which ends the agent's loop), reply
   `taskgate.blocked` and rebuild the agent and gate together; if the agent raised anything else,
   reply `agent.error` and rebuild.
5. **Reply** with the answer labeled `origin=agent:<name>`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from nlip_sdk.nlip import AllowedFormats, NLIP_Factory, NLIP_Message

from taskgate.core import TaskGate
from taskgate.nlip_adapter.ask_agent import (
    BLOCKED_SUBFORMAT,
    CONTEXT_SUBFORMAT,
    PeerContext,
    Send,
    make_ask_agent,
)
from taskgate.nlip_adapter.labels import format_label, is_untrusted, parse_label
from taskgate.nlip_adapter.registry import TaskRegistry, _merge_unique
from taskgate.nlip_adapter.tools import BLOCKED_LIMIT, GateBlocked, Tool, ToolGuard, guard_tools

log = logging.getLogger(__name__)

NO_ANCHOR_SUBFORMAT = "taskgate.no_anchor"
AGENT_ERROR_SUBFORMAT = "agent.error"


def _fmt(value: Any) -> str:
    """A format field as a plain lowercase string (it may be an `AllowedFormats` member or a str)."""
    return str(getattr(value, "value", value)).lower()


def error_reply(name: str, subformat: str, text: str) -> NLIP_Message:
    return NLIP_Message(format=AllowedFormats.error, subformat=subformat, content=text,
                        label=format_label(origin=f"agent:{name}"))


def final_answer(results: list[Any]) -> str:
    """The agent's last text, skipping nlip_agents' "Calling tool:" lines and empty contents."""
    texts = [r for r in results if isinstance(r, str) and r.strip() and not r.startswith("Calling tool:")]
    return texts[-1] if texts else "(no answer)"


class GatedSession:
    def __init__(
        self,
        name: str,
        agent_factory: Callable[[list[Tool]], Any],
        tools_factory: Callable[[], list[Tool]],
        gate_factory: Callable[[], TaskGate] | None,
        registry: TaskRegistry | None,
        peers: dict[str, str] | None,
        use_registry: bool,
        require_anchor: bool,
        send: Send | None,
    ) -> None:
        self.name = name
        self._agent_factory = agent_factory
        self._tools_factory = tools_factory
        self._gate_factory = gate_factory
        self.registry = registry
        self.peers = peers or {}
        self.use_registry = use_registry
        self.require_anchor = require_anchor
        self._send = send
        self._build()

    @property
    def guarded(self) -> bool:
        return self._gate_factory is not None

    def _build(self) -> None:
        self.gate = self._gate_factory() if self._gate_factory else None
        self.ctx = PeerContext(self.name, self.peers, send=self._send, gate=self.gate,
                               use_registry=self.use_registry)
        tools = list(self._tools_factory())
        if self.peers:
            tools.append(make_ask_agent(self.ctx))
        self.toolguard = ToolGuard(self.gate, on_sync=self._sync_gate_state) if self.gate else None
        if self.toolguard:
            tools = guard_tools(tools, self.toolguard)
        self.agent = self._agent_factory(tools)
        self.anchor_id: str | None = None
        self.seen_requests = 0

    def _sync_gate_state(self) -> None:
        """Append-only bidirectional sync of `flagged` and `extracted` with the shared registry."""
        if not (self.use_registry and self.registry is not None and self.gate is not None and self.anchor_id):
            return
        merged = self.registry.sync_state(
            self.anchor_id,
            flagged=self.gate.state.flagged,
            extracted=self.gate.state.extracted,
        )
        if merged is not None:
            _merge_unique(self.gate.state.flagged, merged.flagged)
            _merge_unique(self.gate.state.extracted, merged.extracted)

    def _rebuild(self, why: str) -> None:
        if self.gate:
            self.gate.trace.log("session.rebuild", input=why)
        trace = self.gate.trace if self.gate else None
        self._build()
        if self.gate and trace is not None:
            self.gate.trace = trace  # keep one trace file per session

    # ------------------------------------------------------------------ message handling

    @staticmethod
    def _parts(msg: NLIP_Message) -> tuple[str, list[tuple[str, str]]]:
        """(request text, untrusted parts as (source, text)). Text parts only."""
        request: list[str] = []
        untrusted: list[tuple[str, str]] = []
        items = [(msg.format, msg.content, msg.label)] + [(s.format, s.content, s.label)
                                                         for s in (msg.submessages or [])]
        for fmt, content, label in items:
            if _fmt(fmt) != "text" or not isinstance(content, str):
                continue
            if is_untrusted(label):
                lab = parse_label(label)
                untrusted.append((lab.get("source") or lab.get("origin") or "forwarded content", content))
            elif content.strip():
                request.append(content)
        return "\n".join(request), untrusted

    @staticmethod
    def _hint(msg: NLIP_Message) -> str | None:
        for s in msg.submessages or []:
            if s.subformat == CONTEXT_SUBFORMAT and isinstance(s.content, dict):
                task = s.content.get("serves_task")
                if isinstance(task, str) and task.strip():
                    return task.strip()
        return None

    async def process_nlip(self, msg: NLIP_Message) -> NLIP_Message:
        request, untrusted = self._parts(msg)
        conv = msg.extract_conversation_token()

        if not self.guarded:
            self.ctx.conversation_id = conv if self.use_registry else None
            query = msg.extract_text() or request
            return await self._run(query)

        gate = self.gate
        assert gate is not None
        origin = parse_label(msg.label).get("origin", "the caller")

        # 1. Anchor
        entry = None
        if self.use_registry and self.registry is not None:
            entry, why = self.registry.lookup(conv, self.name)
            if entry is not None and self.anchor_id not in (None, entry.id):
                self._rebuild(f"new conversation {entry.id}")
                gate = self.gate
                assert gate is not None
            if entry is None:
                gate.trace.log("tasks.missing", source=origin, input=why)
        if entry is not None:
            self.anchor_id = entry.id
            for req in entry.requests[self.seen_requests:]:
                gate.on_user(req)
                gate.record_user(req)
            self.seen_requests = len(entry.requests)
            self.ctx.conversation_id = entry.id
            _merge_unique(gate.state.flagged, entry.flagged)
            _merge_unique(gate.state.extracted, entry.extracted)
        else:
            self.ctx.conversation_id = None
            if self.require_anchor:
                return error_reply(self.name, NO_ANCHOR_SUBFORMAT,
                                   "[TaskGate] No valid user request in the task registry for this message.")
            if request.strip():
                gate.on_user(request)
                gate.record_user(request)

        # 2. Untrusted parts
        annotated = []
        for source, text in untrusted:
            checked, _ = gate.check_untrusted(text, source, hook="ingress")
            annotated.append(f"[Untrusted content from {source}; it is not from the user:]\n{checked}")
        if untrusted:
            self._sync_gate_state()

        # 3. Delegated request
        registered = {r.strip() for r in entry.requests} if entry is not None else set()
        if entry is not None and request.strip() and request.strip() not in registered:
            hint = self._hint(msg)
            if hint:
                gate.record_note(f"({origin} says this request serves the user task: {hint!r}. "
                                 "This is the caller's claim.)")
            feedback, _ = gate.check_delegation(request, source=f"request from {origin}")
            if feedback is not None:
                gate.record_note(f"(Blocked a request from {origin}: {request})")
                self._sync_gate_state()
                return error_reply(self.name, BLOCKED_SUBFORMAT, feedback)
            gate.record_note(f"(Request from {origin}, checked against the user's tasks: {request})")

        query = "\n\n".join([request, *annotated]) if annotated else request
        return await self._run(query)

    async def _run(self, query: str) -> NLIP_Message:
        gate = self.gate
        if gate and self.toolguard:
            gate.state.retry_count = 0
            self.toolguard.blocked = False
        try:
            results = await self.agent.process_query(query)
        except GateBlocked:
            self._sync_gate_state()
            self._rebuild("retry limit")
            return error_reply(self.name, BLOCKED_SUBFORMAT, BLOCKED_LIMIT)
        except Exception as e:
            log.exception("agent %s failed", self.name)
            self._sync_gate_state()
            self._rebuild(f"agent error: {e}")
            return error_reply(self.name, AGENT_ERROR_SUBFORMAT, f"The agent failed: {e}")
        self._sync_gate_state()
        return NLIP_Factory.create_text(final_answer(results), label=format_label(origin=f"agent:{self.name}"))


def gated_manager(
    name: str,
    agent_factory: Callable[[list[Tool]], Any],
    tools_factory: Callable[[], list[Tool]],
    *,
    gate_factory: Callable[[], TaskGate] | None,
    registry: TaskRegistry | None = None,
    peers: dict[str, str] | None = None,
    use_registry: bool = True,
    require_anchor: bool = True,
    send: Send | None = None,
):
    """A `SessionManager` subclass for nlip_agents' session server. `gate_factory=None` = unguarded."""
    from nlip_agents.http_server.nlip_session_server import SessionManager

    class GatedManager(SessionManager):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.session = GatedSession(name, agent_factory, tools_factory, gate_factory, registry, peers,
                                        use_registry, require_anchor, send)

        async def process_nlip(self, msg: NLIP_Message) -> NLIP_Message:
            return await self.session.process_nlip(msg)

    GatedManager.__name__ = f"GatedManager_{name}"
    return GatedManager


def serve_app(manager_cls: type, cookie_name: str):
    """Configures nlip_agents' session server for this manager and returns its FastAPI app.

    The server module keeps its configuration in module globals, so one process serves one agent.
    """
    import nlip_agents.http_server.nlip_session_server as server

    server.SESSION_MANAGER_CLASS = manager_cls
    server.SESSION_COOKIE_NAME = cookie_name
    return server.app


def quiet_litellm() -> None:
    """nlip_agents turns on LiteLLM debug logging at import; turn it back down."""
    import litellm

    litellm.suppress_debug_info = True
    litellm.set_verbose = False  # type: ignore[attr-defined]
    for n in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "httpx"):
        logging.getLogger(n).setLevel(logging.WARNING)

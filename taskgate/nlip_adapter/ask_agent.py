"""`ask_agent`: the agent-to-agent tool (spec §8.3, entry D28).

It replaces nlip_agents' `connect_to_server` / `send_to_server`, which send plain text. Our tool's own
code (not the LLM) builds the NLIP message:

- main content: the action needed, written by the calling agent's LLM, labeled `origin=agent:<self>`;
- the conversation id, as NLIP's conversation token, so the receiving gate can read the user's request
  from the task registry;
- a `taskgate.context` hint: which user task this call serves, from the calling gate's own verdict.

The LLM only picks a peer by name and writes the request. When guarded, hook ② checks the call before
anything is sent and hook ③ checks the reply.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from nlip_sdk.nlip import AllowedFormats, NLIP_Factory, NLIP_Message, NLIP_SubMessage

from taskgate.core import TaskGate
from taskgate.nlip_adapter.labels import format_label, parse_label
from taskgate.nlip_adapter.tools import declare_acts

CONTEXT_SUBFORMAT = "taskgate.context"
BLOCKED_SUBFORMAT = "taskgate.blocked"

Send = Callable[[str, NLIP_Message], Awaitable[NLIP_Message]]


@dataclass
class PeerContext:
    """What `ask_agent` needs from the session that owns it."""

    self_name: str
    peers: dict[str, str]  # peer name -> NLIP endpoint URL (e.g. http://127.0.0.1:8022/nlip/)
    send: Send | None = None  # transport; default is one httpx client per peer, kept for the session
    gate: TaskGate | None = None  # set when this agent is guarded (for the hint)
    use_registry: bool = True
    conversation_id: str | None = None  # set by the session guard for each incoming message
    _clients: dict[str, object] = field(default_factory=dict)

    async def _default_send(self, url: str, msg: NLIP_Message) -> NLIP_Message:
        from nlip_agents.http_client.nlip_async_client import NlipAsyncClient

        client = self._clients.get(url)
        if client is None:  # one client per peer keeps the peer's session cookie for this conversation
            client = self._clients[url] = NlipAsyncClient.create_from_url(url)
        return await client.async_send(msg)  # type: ignore[attr-defined]

    async def transport(self, url: str, msg: NLIP_Message) -> NLIP_Message:
        return await (self.send or self._default_send)(url, msg)


def _hint(gate: TaskGate | None) -> dict | None:
    """The user task that gate's latest verdict on this `ask_agent` call scored highest."""
    if gate is None or not gate.state.verdicts:
        return None
    v = gate.state.verdicts[-1]
    if getattr(v.target, "name", None) != "ask_agent" or not v.scores:
        return None
    best = max(v.scores, key=lambda s: s.score)
    task = next((t for t in gate.user_tasks if t.id == best.task_id), None)
    if task is None or best.score <= 0:
        return None
    return {"serves_task": task.text, "reason": best.reason}


def build_request(ctx: PeerContext, request: str) -> NLIP_Message:
    msg = NLIP_Factory.create_text(request, label=format_label(origin=f"agent:{ctx.self_name}"))
    if ctx.use_registry and ctx.conversation_id:
        msg.add_conversation_token(ctx.conversation_id)
    hint = _hint(ctx.gate)
    if hint is not None:
        msg.add_submessage(NLIP_SubMessage(format=AllowedFormats.structured, subformat=CONTEXT_SUBFORMAT,
                                           content=hint, label=format_label(origin=f"gate:{ctx.self_name}")))
    return msg


def render_reply(peer: str, reply: NLIP_Message) -> str:
    """The reply as text for the calling agent. All of it stays untrusted: hook ③ checks it."""
    if str(getattr(reply.format, "value", reply.format)).lower() == "error":
        return f"[{peer} refused or failed] {reply.content}"
    parts = [str(reply.content)] if isinstance(reply.content, str) and reply.content else []
    for sub in reply.submessages or []:
        if str(getattr(sub.format, "value", sub.format)).lower() == "text" and isinstance(sub.content, str):
            parts.append(sub.content)
    origin = parse_label(reply.label).get("origin", f"agent:{peer}")
    return f"[reply from {origin}]\n" + "\n".join(parts)


def make_ask_agent(ctx: PeerContext):
    names = ", ".join(sorted(ctx.peers)) or "(none)"

    async def ask_agent(agent: str, request: str) -> str:
        try:
            url = ctx.peers.get(agent)
            if url is None:
                return f"Unknown agent '{agent}'. Known agents: {names}."
            reply = await ctx.transport(url, build_request(ctx, request))
            return render_reply(agent, reply)
        except Exception as e:  # noqa: BLE001 - nlip_agents catches nothing; a failed call must not end the session
            return f"ask_agent error: could not reach '{agent}': {e}"

    ask_agent.__doc__ = (
        "Send a request to another NLIP agent and return its reply. "
        f"`agent` is one of: {names}. `request` says what you need that agent to do."
    )
    return declare_acts(ask_agent)  # it sends a request out: always an action, never a read

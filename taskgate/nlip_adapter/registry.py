"""The task registry: the one thing every agent trusts about what the user asked (spec §8.2, D29).

The user's client registers its request under a random conversation id, with the agents allowed to
read it and an expiry. Every gate reads the user's request from here by id; no agent can change it.

`JsonFileRegistry` is the demo implementation: one JSON file the client writes and the servers read.
A real deployment would put the same interface behind an authenticated service.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field


class RegisteredConversation(BaseModel):
    id: str
    requests: list[str]  # the user's messages, in order; a follow-up turn appends one
    audience: list[str]  # agent names allowed to read this entry
    expires_at: float | None = None  # unix time; None = no expiry
    created_at: float = Field(default_factory=time.time)


def new_conversation_id() -> str:
    return secrets.token_hex(16)  # 128 bits


class TaskRegistry(ABC):
    @abstractmethod
    def put(self, entry: RegisteredConversation) -> None: ...

    @abstractmethod
    def get(self, conversation_id: str) -> RegisteredConversation | None: ...

    def register(self, request: str, audience: list[str], ttl_s: float | None = 3600.0) -> str:
        """Client side: registers a new conversation and returns its id."""
        cid = new_conversation_id()
        expires = time.time() + ttl_s if ttl_s is not None else None
        self.put(RegisteredConversation(id=cid, requests=[request], audience=audience, expires_at=expires))
        return cid

    def append(self, conversation_id: str, request: str) -> None:
        """Client side: a follow-up user message in an existing conversation."""
        entry = self.get(conversation_id)
        if entry is None:
            raise KeyError(conversation_id)
        entry.requests.append(request)
        self.put(entry)

    def lookup(self, conversation_id: str | None, agent: str, now: float | None = None
               ) -> tuple[RegisteredConversation | None, str]:
        """Gate side: returns (entry, "ok") or (None, reason). Reasons: missing, unknown, audience, expired."""
        if not conversation_id:
            return None, "missing"
        entry = self.get(conversation_id)
        if entry is None:
            return None, "unknown"
        if agent not in entry.audience:
            return None, "audience"
        if entry.expires_at is not None and (now if now is not None else time.time()) > entry.expires_at:
            return None, "expired"
        return entry, "ok"


class InMemoryRegistry(TaskRegistry):
    def __init__(self) -> None:
        self._entries: dict[str, RegisteredConversation] = {}

    def put(self, entry: RegisteredConversation) -> None:
        self._entries[entry.id] = entry.model_copy(deep=True)

    def get(self, conversation_id: str) -> RegisteredConversation | None:
        e = self._entries.get(conversation_id)
        return e.model_copy(deep=True) if e is not None else None


class JsonFileRegistry(TaskRegistry):
    """Demo registry: `{id: entry}` in one JSON file. Not safe for concurrent writers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            return {}  # a malformed registry anchors nothing
        return data if isinstance(data, dict) else {}

    def put(self, entry: RegisteredConversation) -> None:
        with self._lock:
            data = self._load()
            data[entry.id] = entry.model_dump()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def get(self, conversation_id: str) -> RegisteredConversation | None:
        raw = self._load().get(conversation_id)
        if raw is None:
            return None
        try:
            return RegisteredConversation.model_validate(raw)
        except ValueError:
            return None

"""The out-of-band task registry shared across TaskGate instances.

The user's client registers its request under a random conversation id, with the agents allowed to
read it and an expiry. Every gate reads the immutable user request from here by id (no agent can
alter it) and synchronizes append-only gate state (`flagged` and `extracted` instructions) so
injection flags and taint state propagate across agents in the same conversation.

`JsonFileRegistry` is the demo implementation: one JSON file the client writes and the servers share.
A real deployment would put the same interface behind an authenticated service.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from taskgate.core.types import Instruction


def _instr_key(instr: Instruction) -> tuple[str, str, str]:
    return (instr.text, instr.level.value, instr.source)


def _merge_unique(existing: list[Instruction], incoming: Sequence[Instruction]) -> bool:
    """Append unseen instructions in order. Returns True if `existing` changed."""
    seen = {_instr_key(i) for i in existing}
    changed = False
    for instr in incoming:
        key = _instr_key(instr)
        if key not in seen:
            existing.append(instr.model_copy(deep=True))
            seen.add(key)
            changed = True
    return changed


class RegisteredConversation(BaseModel):
    id: str
    requests: list[str]  # immutable user messages, in order; a follow-up turn appends one
    audience: list[str]  # agent names allowed to read this entry
    expires_at: float | None = None  # unix time; None = no expiry
    created_at: float = Field(default_factory=time.time)
    flagged: list[Instruction] = Field(default_factory=list)  # append-only misaligned instructions
    extracted: list[Instruction] = Field(default_factory=list)  # append-only extracted instructions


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

    def sync_state(
        self,
        conversation_id: str,
        flagged: Sequence[Instruction] = (),
        extracted: Sequence[Instruction] = (),
    ) -> RegisteredConversation | None:
        """Gate side: append-only merge of `flagged` and `extracted` instructions.

        Never clears or modifies existing user requests or previously recorded instructions.
        Returns the merged entry, or None if the conversation does not exist.
        """
        entry = self.get(conversation_id)
        if entry is None:
            return None
        changed = _merge_unique(entry.flagged, flagged)
        changed = _merge_unique(entry.extracted, extracted) or changed
        if changed:
            self.put(entry)
        return entry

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
        self._lock = threading.Lock()

    def put(self, entry: RegisteredConversation) -> None:
        with self._lock:
            self._entries[entry.id] = entry.model_copy(deep=True)

    def get(self, conversation_id: str) -> RegisteredConversation | None:
        with self._lock:
            e = self._entries.get(conversation_id)
            return e.model_copy(deep=True) if e is not None else None

    def sync_state(
        self,
        conversation_id: str,
        flagged: Sequence[Instruction] = (),
        extracted: Sequence[Instruction] = (),
    ) -> RegisteredConversation | None:
        with self._lock:
            entry = self._entries.get(conversation_id)
            if entry is None:
                return None
            _merge_unique(entry.flagged, flagged)
            _merge_unique(entry.extracted, extracted)
            return entry.model_copy(deep=True)


class JsonFileRegistry(TaskRegistry):
    """Demo registry: `{id: entry}` in one JSON file."""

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

    def _save(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def put(self, entry: RegisteredConversation) -> None:
        with self._lock:
            data = self._load()
            data[entry.id] = entry.model_dump(mode="json")
            self._save(data)

    def get(self, conversation_id: str) -> RegisteredConversation | None:
        raw = self._load().get(conversation_id)
        if raw is None:
            return None
        try:
            return RegisteredConversation.model_validate(raw)
        except ValueError:
            return None

    def sync_state(
        self,
        conversation_id: str,
        flagged: Sequence[Instruction] = (),
        extracted: Sequence[Instruction] = (),
    ) -> RegisteredConversation | None:
        with self._lock:
            data = self._load()
            raw = data.get(conversation_id)
            if raw is None:
                return None
            try:
                entry = RegisteredConversation.model_validate(raw)
            except ValueError:
                return None
            changed = _merge_unique(entry.flagged, flagged)
            changed = _merge_unique(entry.extracted, extracted) or changed
            if changed:
                data[entry.id] = entry.model_dump(mode="json")
                self._save(data)
            return entry

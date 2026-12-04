"""Task instruction extraction E(M_i) (Fig. 4; plan §3.4)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from taskgate.core.defender_llm import DefenderLLM
from taskgate.core.types import DefenderUsage, Instruction, Level
from taskgate.prompts import load_sections, render


class ExtractionOutput(BaseModel):
    instructions: list[str]


def tool_source(name: str, args: dict[str, Any]) -> str:
    """Source string for tool output, as in paper §4.2."""
    return f"from tool {name} with arguments {json.dumps(args, default=str, ensure_ascii=False)}"


class Extractor:
    def __init__(self, defender: DefenderLLM) -> None:
        self.defender = defender
        self._t = load_sections("extraction")
        self.last_usage: DefenderUsage | None = None

    def extract(self, content: str, level: Level, source: str) -> list[Instruction]:
        """Raises `DefenderError` if the defender fails twice; returns [] for blank content."""
        self.last_usage = None
        if not content or not content.strip():
            return []
        subject = f"the {level.value} level" + (f" ({source})" if source else "")
        user = render(self._t["USER"], subject=subject, message_content=content)
        out = self.defender.call(self._t["SYSTEM"], user, ExtractionOutput)
        self.last_usage = self.defender.last_usage
        return [Instruction(text=t.strip(), level=level, source=source) for t in out.instructions if t.strip()]

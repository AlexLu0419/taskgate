"""Prompt templates transcribed from the paper (App. E, Figs. 4–7).

Files are split into sections by `### NAME` lines; placeholders are written `{{name}}` so that the
JSON examples inside the prompts need no escaping.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

_DIR = Path(__file__).parent
_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


@cache
def load_sections(name: str) -> dict[str, str]:
    text = _COMMENT.sub("", (_DIR / f"{name}.md").read_text(encoding="utf-8"))
    sections: dict[str, str] = {}
    for chunk in re.split(r"^### ", text, flags=re.MULTILINE)[1:]:
        header, _, body = chunk.partition("\n")
        sections[header.strip()] = body.strip("\n")
    return sections


def render(template: str, **values: str) -> str:
    def sub(m: re.Match[str]) -> str:
        key = m.group(1)
        if key not in values:
            raise KeyError(f"Missing prompt value for {{{{{key}}}}}")
        return values[key]

    return _PLACEHOLDER.sub(sub, template)

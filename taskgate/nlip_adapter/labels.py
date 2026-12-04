"""Label convention on NLIP `label` fields (spec §8.6, entries D26 and D31).

A label is `key=value` pairs joined by `;`, e.g. `origin=agent:trip;level=tool`. Known keys:

- `origin`: who wrote the part (`user`, `agent:<name>`, `gate:<name>`, `web`, ...). Informational.
- `level`: `tool` marks the part as untrusted content.
- `source`: free-text description of where untrusted content came from.

Labels can only lower trust: `level=tool` is honored from anyone, and nothing in a label makes a part
more trusted. The user's tasks come only from the task registry, never from a label.
"""

from __future__ import annotations


def parse_label(label: str | None) -> dict[str, str]:
    """Unknown keys are kept; malformed pairs are dropped; a missing label is an empty dict."""
    out: dict[str, str] = {}
    if not label:
        return out
    for pair in label.split(";"):
        key, sep, value = pair.partition("=")
        key, value = key.strip().lower(), value.strip()
        if sep and key and value:
            out[key] = value
    return out


def format_label(**fields: str | None) -> str:
    return ";".join(f"{k}={v}" for k, v in fields.items() if v)


def is_untrusted(label: str | None) -> bool:
    return parse_label(label).get("level", "").lower() == "tool"

"""The defender (judge) LLM: structured output, validation, one retry, fail-closed (plan §3.2)."""

from __future__ import annotations

import copy
import json
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from taskgate.core.types import DefenderUsage

M = TypeVar("M", bound=BaseModel)

# Keywords OpenAI strict structured outputs reject or that only add noise; ranges etc. are
# still enforced by Pydantic validation afterwards.
_STRIP_KEYS = {"title", "default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "description"}


class DefenderError(RuntimeError):
    """The defender could not produce a valid response after its retry."""


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic model -> JSON schema acceptable to OpenAI's `strict: true` structured outputs.

    Every object gets `additionalProperties: false` and lists all its properties as required;
    `const` becomes a one-element `enum`.
    """

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            node = {k: fix(v) for k, v in node.items() if k not in _STRIP_KEYS}
            if "const" in node:
                node["enum"] = [node.pop("const")]
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            return node
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    schema = copy.deepcopy(model.model_json_schema())
    # `$defs` keys are names, not schema keywords; fix their values only.
    defs = schema.pop("$defs", None)
    schema = fix(schema)
    if defs:
        schema["$defs"] = {name: fix(d) for name, d in defs.items()}
    return schema


class DefenderLLM(ABC):
    """Interface: `call(system, user, schema) -> schema instance`.

    Subclasses implement `_complete`; this class handles validation, the single retry with the
    validation error appended, and usage accounting. `last_usage` describes the most recent call.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self.last_usage = DefenderUsage(model=model)

    @abstractmethod
    def _complete(
        self, messages: list[dict[str, str]], schema: type[BaseModel]
    ) -> tuple[str, int, int]:
        """Returns (raw text, tokens_in, tokens_out)."""

    def call(self, system: str, user: str, schema: type[M]) -> M:
        usage = DefenderUsage(model=self.model)
        self.last_usage = usage
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = ""
        for attempt in range(2):
            usage.attempts = attempt + 1
            start = time.perf_counter()
            try:
                raw, tin, tout = self._complete(messages, schema)
            except Exception as e:  # noqa: BLE001 -- network / API errors count as a failed attempt
                usage.latency_ms += (time.perf_counter() - start) * 1000
                last_error = f"{type(e).__name__}: {e}"
                continue
            usage.latency_ms += (time.perf_counter() - start) * 1000
            usage.tokens_in += tin
            usage.tokens_out += tout
            try:
                return schema.model_validate_json(_strip_fences(raw))
            except ValidationError as e:
                last_error = str(e)
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": "Your previous response was invalid:\n"
                        f"{last_error}\nReturn only a JSON object that matches the required schema.",
                    },
                ]
        raise DefenderError(last_error)


def _strip_fences(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


class OpenAIDefender(DefenderLLM):
    """Defender backed by the OpenAI SDK (any OpenAI-compatible endpoint via `base_url`).

    With `structured_output=True` it uses strict JSON-schema output; otherwise JSON mode, with the
    schema included in the system prompt, plus Pydantic validation.
    """

    def __init__(
        self,
        model: str,
        client: Any | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        structured_output: bool = True,
        temperature: float = 0.0,
        seed: int | None = 0,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(model)
        if client is None:
            import openai

            client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=3)
        self.client = client
        self.structured_output = structured_output
        self.temperature = temperature
        self.seed = seed

    def _complete(self, messages: list[dict[str, str]], schema: type[BaseModel]) -> tuple[str, int, int]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.structured_output:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": strict_json_schema(schema), "strict": True},
            }
        else:
            schema_hint = json.dumps(strict_json_schema(schema))
            kwargs["messages"] = [
                {"role": "system", "content": messages[0]["content"] + f"\n\nJSON schema of the output:\n{schema_hint}"},
                *messages[1:],
            ]
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        return text, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0

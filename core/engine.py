"""Async ReAct loop with bounded tool-error recovery."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from core.llm_gateway import GatewayError, LLMGateway
from core.skill_registry import SkillRegistry, load_skills, registry, tool_result_text

DEFAULT_SYSTEM_PROMPT = (
    "You are Afsha, a helpful software-development assistant. Use available tools when "
    "they are useful. Consult recall_memory for relevant project history and preferences; "
    "save durable new facts with save_memory. If a tool reports an error, inspect it and "
    "try a corrected call."
)


def _as_mapping(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            if value.lstrip().startswith(("{", "[")):
                raise ValueError(f"{label} contains malformed JSON: {error}") from error
            return {"content": value}
        if isinstance(decoded, str):
            return {"content": decoded}
        if not isinstance(decoded, Mapping):
            raise TypeError(f"{label} JSON must contain an object.")
        return dict(decoded)
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
        except TypeError:
            dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, Mapping):
        return dict(attributes)
    fields = (
        "choices", "message", "role", "content", "tool_calls", "id", "type",
        "function", "arguments",
    )
    extracted = {
        field: getattr(value, field)
        for field in fields
        if hasattr(value, field)
    }
    if extracted:
        return extracted
    raise TypeError(f"{label} must be an SDK object, mapping, or JSON string.")


def _normalize_completion_response(response: Any) -> dict[str, Any]:
    payload = _as_mapping(response, "LLM completion response")
    if "error" in payload and "choices" not in payload:
        raise RuntimeError(f"LLM provider returned an error: {payload['error']}")
    choices = payload.get("choices")
    if choices is not None:
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or not choices
        ):
            raise ValueError("LLM completion response has no choices.")
        choice = _as_mapping(choices[0], "LLM completion choice")
        if "message" not in choice:
            raise ValueError("LLM completion choice has no assistant message.")
        message = _as_mapping(choice["message"], "LLM assistant message")
    elif "message" in payload and not any(
        key in payload for key in ("role", "content", "tool_calls")
    ):
        message = _as_mapping(payload["message"], "LLM assistant message")
    else:
        message = payload

    tool_calls = message.get("tool_calls") or []
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        raise TypeError("Assistant tool_calls must be a list.")
    normalized_calls: list[dict[str, Any]] = []
    for raw_call in tool_calls:
        tool_call = _as_mapping(raw_call, "Assistant tool call")
        function = _as_mapping(tool_call.get("function"), "Assistant tool function")
        call_id = tool_call.get("id")
        name = function.get("name")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Assistant tool call is missing its id.")
        if not isinstance(name, str) or not name:
            raise ValueError("Assistant tool function is missing its name.")
        arguments = function.get("arguments", "{}")
        if arguments is None:
            arguments = "{}"
        elif isinstance(arguments, Mapping):
            arguments = json.dumps(arguments, ensure_ascii=False)
        elif not isinstance(arguments, str):
            raise TypeError("Assistant tool arguments must be a JSON string or object.")
        normalized_calls.append(
            {
                **tool_call,
                "id": call_id,
                "function": {**function, "arguments": arguments},
            }
        )
    if normalized_calls:
        message["tool_calls"] = normalized_calls
    else:
        message.pop("tool_calls", None)
    return message


class AgentEngine:
    """Run user prompts through the model and registered tools."""

    def __init__(
        self,
        gateway: LLMGateway,
        skills: SkillRegistry = registry,
        max_retries: int = 3,
        max_turns: int = 20,
    ) -> None:
        if max_retries < 0 or max_turns < 1:
            raise ValueError("max_retries must be non-negative and max_turns must be positive.")
        self.gateway = gateway
        self.skills = skills
        self.max_retries = max_retries
        self.max_turns = max_turns
        if skills is registry:
            load_skills()

    async def run(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> str:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        recovery_rounds = 0

        for _ in range(self.max_turns):
            try:
                response = await self.gateway.complete(
                    messages,
                    tools=self.skills.tool_schemas(),
                )
            except GatewayError as error:
                raise RuntimeError(f"LLM provider request failed: {error}") from error
            message = _normalize_completion_response(response)
            messages.append(message)
            tool_calls = message.get("tool_calls", [])
            if not tool_calls:
                content = message.get("content")
                return content if isinstance(content, str) else ""

            had_error = False
            for tool_call in tool_calls:
                function = tool_call["function"]
                try:
                    arguments = json.loads(function["arguments"] or "{}")
                    result = await self.skills.execute(function["name"], arguments)
                    content = tool_result_text(result)
                except Exception as error:
                    had_error = True
                    content = json.dumps(
                        {"error": f"{type(error).__name__}: {error}"},
                        ensure_ascii=False,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id"),
                        "content": content,
                    }
                )

            if had_error:
                recovery_rounds += 1
                if recovery_rounds > self.max_retries:
                    raise RuntimeError(
                        f"Tool execution failed after {self.max_retries} recovery retries."
                    )
        raise RuntimeError(f"Agent exceeded its limit of {self.max_turns} model turns.")

"""Async ReAct loop with bounded tool-error recovery."""

from __future__ import annotations

import json
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from core.llm_gateway import (
    GatewayError,
    LLMGateway,
    normalize_completion_response,
)
from core.skill_registry import SkillRegistry, load_skills, registry, tool_result_text

DEFAULT_SYSTEM_PROMPT = (
    "You are Afsha, a helpful software-development assistant. Use available tools when "
    "they are useful. Consult recall_memory for relevant project history and preferences; "
    "save durable new facts with save_memory. If a tool reports an error, inspect it and "
    "try a corrected call. Answer the user's actual request instead of merely acknowledging "
    "it. For live internet research, use web_search and fetch_webpage when available. "
    "Provide a clear, useful final response after tool execution."
)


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
        history: Sequence[Mapping[str, Any]] | None = None,
        on_tool_call: Callable[
            [str, dict[str, Any]],
            Awaitable[None] | None,
        ] | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for item in history or ():
            if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
                messages.append({"role": item["role"], "content": item["content"]})
        messages.append({"role": "user", "content": prompt})
        recovery_rounds = 0

        for _ in range(self.max_turns):
            try:
                response = await self.gateway.complete(
                    messages,
                    tools=self.skills.tool_schemas(),
                )
            except GatewayError as error:
                raise RuntimeError(f"LLM provider request failed: {error}") from error
            completion = normalize_completion_response(response)
            message: dict[str, Any] = {
                "role": "assistant",
                "content": completion.content,
            }
            if completion.tool_calls:
                message["tool_calls"] = completion.tool_calls
            messages.append(message)
            tool_calls = completion.tool_calls
            if not tool_calls:
                return completion.content or ""

            had_error = False
            for tool_call in tool_calls:
                function = tool_call["function"]
                try:
                    arguments = json.loads(function["arguments"] or "{}")
                    if not isinstance(arguments, dict):
                        raise TypeError("Tool arguments must be a JSON object.")
                    if on_tool_call:
                        callback_result = on_tool_call(function["name"], arguments)
                        if inspect.isawaitable(callback_result):
                            await callback_result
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

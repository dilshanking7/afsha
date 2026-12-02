"""Sequential Architect, Coder, and Reviewer agent workflow."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from core.engine import AgentEngine
from core.llm_gateway import LLMGateway
from core.skill_registry import SkillRegistry, registry

ROLE_PROMPTS = {
    "Architect": (
        "You are the Afsha Architect. Analyze the task and produce a concrete, "
        "testable implementation plan with risks and acceptance criteria. Do not edit files. "
        "Always reply naturally in the exact language and tone the user uses (e.g., if the "
        "user writes in Hinglish, Hindi, or English, respond in that same language). "
        "If the user writes Hinglish in the Latin alphabet, reply strictly in clean, natural "
        "Roman Hinglish; never use Devanagari unless the user uses Devanagari. "
        "Access paths outside the active project only when the user directly requests them."
    ),
    "Coder": (
        "You are the Afsha Coder. Implement the user's task by following the Architect's "
        "plan. Use available tools for repository work and tests; report what you actually did. "
        "Always reply naturally in the exact language and tone the user uses (e.g., if the "
        "user writes in Hinglish, Hindi, or English, respond in that same language). "
        "If the user writes Hinglish in the Latin alphabet, reply strictly in clean, natural "
        "Roman Hinglish; never use Devanagari unless the user uses Devanagari. "
        "Access paths outside the active project only when the user directly requests them."
    ),
    "Reviewer": (
        "You are the Afsha Reviewer. Inspect the task, plan, and implementation using "
        "available tools. Fix clear defects if needed, then give a concise but detailed "
        "summary of changes and verification. Always reply naturally in the exact language "
        "and tone the user uses (e.g., if the user writes in Hinglish, Hindi, or English, "
        "respond in that same language). "
        "If the user writes Hinglish in the Latin alphabet, reply strictly in clean, natural "
        "Roman Hinglish; never use Devanagari unless the user uses Devanagari. "
        "Access paths outside the active project only "
        "when the user directly requests them."
    ),
}
_CODING_ACTIONS = re.compile(
    r"\b(?:implement|refactor|debug|fix|add|create|build|write|review|design)\w*\b",
    re.IGNORECASE,
)
_COMPLEX_SCOPE = re.compile(
    r"\b(?:feature|architecture|end[\s-]+to[\s-]+end|multiple|several|across|"
    r"integration|workflow|tests?|test suite|also|aur)\b",
    re.IGNORECASE,
)


def should_auto_swarm(task: str) -> bool:
    """Return whether a coding request is clearly multi-step or broad in scope."""
    actions = _CODING_ACTIONS.findall(task)
    return len(actions) >= 2 or bool(actions and _COMPLEX_SCOPE.search(task))


class AgentSwarm:
    """Run a bounded three-role workflow over the configured gateway and skills."""

    def __init__(
        self,
        gateway: LLMGateway,
        skills: SkillRegistry = registry,
    ) -> None:
        self.gateway = gateway
        self.skills = skills

    async def run(
        self,
        task: str,
        on_tool_call: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
        on_tool_error: Callable[[str, str], Awaitable[None] | None] | None = None,
        on_role_start: Callable[[str], Awaitable[None] | None] | None = None,
        on_tool_approval: Callable[
            [str, dict[str, Any]],
            Awaitable[bool] | bool,
        ] | None = None,
        history: Sequence[Mapping[str, str]] | None = None,
    ) -> str:
        if not task.strip():
            raise ValueError("Swarm task cannot be empty.")
        results: dict[str, str] = {}
        agent = AgentEngine(self.gateway, skills=self.skills)
        for role, instructions in ROLE_PROMPTS.items():
            if on_role_start:
                status = on_role_start(role)
                if inspect.isawaitable(status):
                    await status
            context = "\n\n".join(
                f"{previous_role} output:\n{output[:12_000]}"
                for previous_role, output in results.items()
            )
            prompt = f"User task:\n{task.strip()}"
            if context:
                prompt = f"{prompt}\n\n{context}\n\nContinue with your role."
            results[role] = await agent.run(
                prompt,
                system_prompt=instructions,
                history=history,
                on_tool_call=on_tool_call,
                on_tool_error=on_tool_error,
                on_tool_approval=on_tool_approval,
            )
        return results["Reviewer"]

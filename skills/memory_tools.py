"""Memory skills exposed to the agent."""

from __future__ import annotations

from core.memory import recall_memory as _recall_memory
from core.memory import save_memory as _save_memory
from core.skill_registry import register_skill


@register_skill
def save_memory(content: str, category: str = "general") -> str:
    """Save an important fact, project detail, or user preference.

    Args:
        content: A concise, durable fact to remember across sessions.
        category: A short label such as project, preference, or architecture.
    """
    return _save_memory(content, category)


@register_skill
def recall_memory(
    query: str = "",
    category: str | None = None,
    limit: int = 10,
) -> list[dict[str, str | int]]:
    """Search saved facts from earlier Afsha sessions.

    Args:
        query: Optional text to find in saved memory.
        category: Optional exact category filter.
        limit: Maximum number of results, from 1 through 50.
    """
    return _recall_memory(query=query, category=category, limit=limit)

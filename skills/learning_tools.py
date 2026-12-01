"""Agent-callable wrappers for private lessons, profile notes, and learned skills."""

from __future__ import annotations

from core.lessons import record_lesson as save_lesson
from core.lessons import update_user_profile as save_profile_fact
from core.skill_learner import learn_skill as save_learned_skill
from core.skill_registry import register_skill


@register_skill
def learn_skill(name: str, triggers: list[str], steps_markdown: str) -> str:
    """Save a reusable Markdown procedure after completing a repeatable task.

    Args:
        name: Short lowercase kebab-case name for the learned procedure.
        triggers: Task phrases that indicate when this procedure is relevant.
        steps_markdown: Safe, reusable steps; do not include credentials or secrets.
    """
    return save_learned_skill(name, triggers, steps_markdown)


@register_skill
def record_lesson(context: str, mistake: str, fix: str) -> str:
    """Record a bounded, redacted mistake and its corrected approach.

    Args:
        context: Short description of the task where the mistake happened.
        mistake: The incorrect assumption, failed call, or error.
        fix: The corrected approach to use next time.
    """
    lesson_id = save_lesson(context, mistake, fix)
    return f"Recorded lesson {lesson_id}."


@register_skill
def update_user_profile(fact: str) -> str:
    """Remember a stable user preference or non-sensitive system detail.

    Args:
        fact: A durable preference or environment fact; never include secrets.
    """
    return save_profile_fact(fact)

"""Private markdown-based procedural skill learning."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

_SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
_MAX_SKILL_CHARS = 8_000
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(api[_ -]?key|token|password|secret)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9-]{20,})\b"),
)


def learned_skills_directory() -> Path:
    directory = Path.home() / ".afsha" / "learned_skills"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise PermissionError("Afsha learned-skill directory must not be a symbolic link.")
    return directory


def _validate_triggers(triggers: list[str]) -> list[str]:
    if not isinstance(triggers, list) or not 1 <= len(triggers) <= 12:
        raise ValueError("Provide between 1 and 12 learned-skill triggers.")
    result: list[str] = []
    for trigger in triggers:
        if not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 120:
            raise ValueError("Each learned-skill trigger must be 1-120 characters.")
        cleaned = re.sub(r"[\x00-\x1f\x7f]", "", trigger).strip()
        for pattern in _SECRET_PATTERNS:
            cleaned = pattern.sub("[REDACTED]", cleaned)
        if not cleaned:
            raise ValueError("Learned-skill triggers cannot be empty after sanitization.")
        result.append(cleaned)
    return result


def _atomic_private_write(path: Path, contents: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        path.parent.chmod(0o700)
    if path.is_symlink():
        raise PermissionError("Learned-skill files must not be symbolic links.")
    temporary_path = path.with_suffix(".md.tmp")
    if temporary_path.is_symlink():
        raise PermissionError("Learned-skill temporary files must not be symbolic links.")
    descriptor = os.open(
        temporary_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(contents)
    os.replace(temporary_path, path)
    if os.name == "posix":
        path.chmod(0o600)


def learn_skill(name: str, triggers: list[str], steps_markdown: str) -> str:
    """Save a bounded, reusable procedure as a private Markdown skill."""
    normalized_name = name.strip().lower()
    if not _SKILL_NAME.fullmatch(normalized_name):
        raise ValueError("Skill names must be 2-64 lowercase letters, digits, or hyphens.")
    normalized_triggers = _validate_triggers(triggers)
    if not isinstance(steps_markdown, str) or not steps_markdown.strip():
        raise ValueError("Learned skill steps cannot be empty.")
    steps = steps_markdown.strip()
    for pattern in _SECRET_PATTERNS:
        steps = pattern.sub("[REDACTED]", steps)
    if len(steps) > _MAX_SKILL_CHARS:
        raise ValueError(f"Learned skill steps must be {_MAX_SKILL_CHARS} characters or fewer.")

    directory = learned_skills_directory()
    path = directory / f"{normalized_name}.md"
    if path.exists():
        raise FileExistsError(f"A learned skill named {normalized_name!r} already exists.")
    metadata = json.dumps(
        {"name": normalized_name, "triggers": normalized_triggers},
        ensure_ascii=True,
        separators=(",", ":"),
    )
    contents = f"<!-- afsha-skill:{metadata} -->\n# {normalized_name}\n\n{steps}\n"
    _atomic_private_write(path, contents)
    return f"Learned skill saved: {path.name}"


def list_learned_skills() -> list[dict[str, str | list[str]]]:
    """List saved Markdown skills without loading them as executable code."""
    directory = learned_skills_directory()
    if not directory.exists():
        return []
    skills: list[dict[str, str | list[str]]] = []
    for path in sorted(directory.glob("*.md")):
        if path.is_symlink():
            raise PermissionError(f"Learned skill must not be a symbolic link: {path.name}")
        if path.stat().st_size > _MAX_SKILL_CHARS + 1_000:
            raise ValueError(f"Learned skill is too large: {path.name}")
        lines = path.read_text(encoding="utf-8").splitlines()
        if (
            not lines
            or not lines[0].startswith("<!-- afsha-skill:")
            or not lines[0].endswith(" -->")
        ):
            raise ValueError(f"Learned skill metadata is invalid: {path.name}")
        metadata = json.loads(lines[0][len("<!-- afsha-skill:") : -len(" -->")])
        if not isinstance(metadata, dict):
            raise ValueError(f"Learned skill metadata is invalid: {path.name}")
        triggers = metadata.get("triggers")
        name = metadata.get("name")
        if (
            name != path.stem
            or not isinstance(triggers, list)
            or any(not isinstance(trigger, str) for trigger in triggers)
        ):
            raise ValueError(f"Learned skill metadata is invalid: {path.name}")
        skills.append({"name": name, "triggers": triggers})
    return skills


def relevant_learned_skills(
    task: str,
    limit: int = 3,
) -> list[dict[str, str | list[str]]]:
    """Load only trigger-matched Markdown procedures for a task."""
    if not 1 <= limit <= 10:
        raise ValueError("Learned-skill result limit must be between 1 and 10.")
    terms = set(re.findall(r"[\w'-]{3,}", task.casefold()))
    if not terms:
        return []
    relevant: list[tuple[int, dict[str, str | list[str]]]] = []
    for skill in list_learned_skills():
        triggers = skill["triggers"]
        score = sum(
            1
            for trigger in triggers
            if terms.intersection(re.findall(r"[\w'-]{3,}", trigger.casefold()))
        )
        if score:
            name = str(skill["name"])
            path = learned_skills_directory() / f"{name}.md"
            body = "\n".join(path.read_text(encoding="utf-8").splitlines()[2:])
            relevant.append((score, {**skill, "steps_markdown": body[:_MAX_SKILL_CHARS]}))
    relevant.sort(key=lambda result: result[0], reverse=True)
    return [skill for _, skill in relevant[:limit]]

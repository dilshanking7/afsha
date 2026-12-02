"""Private bounded Afsha brain state for goals, mood, and task plans."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

_MAX_TEXT = 2_000
_MAX_GOALS = 20
_MAX_PLAN_STEPS = 40
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(api[_ -]?key|token|password|secret)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9-]{20,})\b"),
)


def brain_path() -> Path:
    return Path.home() / ".afsha" / "brain.json"


def _safe_text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty.")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value).strip()
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    if len(cleaned) > _MAX_TEXT:
        raise ValueError(f"{field} must be {_MAX_TEXT} characters or fewer.")
    return cleaned


def load_brain_state() -> dict[str, Any]:
    path = brain_path()
    if path.is_symlink() or path.parent.is_symlink():
        raise PermissionError("Afsha brain state must not use symbolic links.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"mood": "neutral", "goals": [], "plan": [], "preferences": []}
    except json.JSONDecodeError as error:
        raise ValueError("Afsha brain state contains invalid JSON.") from error
    if not isinstance(raw, dict):
        raise ValueError("Afsha brain state must be a JSON object.")
    return {
        "mood": _safe_text(str(raw.get("mood") or "neutral"), "Mood"),
        "goals": [str(item) for item in raw.get("goals", [])[:_MAX_GOALS] if isinstance(item, str)],
        "plan": [str(item) for item in raw.get("plan", [])[:_MAX_PLAN_STEPS] if isinstance(item, str)],
        "preferences": [
            str(item) for item in raw.get("preferences", [])[:_MAX_GOALS] if isinstance(item, str)
        ],
    }


def save_brain_state(state: dict[str, Any]) -> Path:
    path = brain_path()
    if path.is_symlink() or path.parent.is_symlink():
        raise PermissionError("Afsha brain state must not use symbolic links.")
    normalized = {
        "mood": _safe_text(str(state.get("mood") or "neutral"), "Mood")[:100],
        "goals": [_safe_text(str(item), "Goal") for item in state.get("goals", [])[:_MAX_GOALS]],
        "plan": [_safe_text(str(item), "Plan step") for item in state.get("plan", [])[:_MAX_PLAN_STEPS]],
        "preferences": [
            _safe_text(str(item), "Preference")
            for item in state.get("preferences", [])[:_MAX_GOALS]
        ],
    }
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        path.parent.chmod(0o700)
    temporary = path.with_suffix(".json.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(normalized, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, path)
        if os.name == "posix":
            path.chmod(0o600)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary.unlink(missing_ok=True)
        raise
    return path


def set_mood(mood: str) -> dict[str, Any]:
    state = load_brain_state()
    state["mood"] = _safe_text(mood, "Mood")[:100]
    save_brain_state(state)
    return state


def add_goal(goal: str) -> dict[str, Any]:
    state = load_brain_state()
    safe_goal = _safe_text(goal, "Goal")
    if safe_goal not in state["goals"]:
        state["goals"] = [safe_goal, *state["goals"]][:_MAX_GOALS]
    save_brain_state(state)
    return state


def set_plan(steps: list[str]) -> dict[str, Any]:
    if not isinstance(steps, list):
        raise TypeError("Plan steps must be a list.")
    state = load_brain_state()
    state["plan"] = [_safe_text(str(step), "Plan step") for step in steps[:_MAX_PLAN_STEPS]]
    save_brain_state(state)
    return state


MOOD_MARKERS = (
    ("excited", ("excited", "khush", "happy", "खुश")),
    ("tired", ("tired", "thak", "sleepy", "exhausted", "थका")),
    ("upset", ("upset", "sad", "dukh", "hurt", "angry", "गुस्स")),
    ("focused", ("focused", "serious", "important", "urgent", "काम पर")),
)


def infer_mood(prompt: str) -> str:
    normalized = prompt.casefold()
    for mood, markers in MOOD_MARKERS:
        if any(marker in normalized for marker in markers):
            return mood
    return "neutral"


def clear_goals() -> dict[str, Any]:
    state = load_brain_state()
    state["goals"] = []
    state["plan"] = []
    save_brain_state(state)
    return state


def format_brain_context() -> str:
    state = load_brain_state()
    lines = [f"Current user interaction mood: {state['mood']}."]
    if state["goals"]:
        lines.append("Active goals:\n- " + "\n- ".join(state["goals"][:10]))
    if state["plan"]:
        lines.append("Current plan:\n- " + "\n- ".join(state["plan"][:40]))
    if state["preferences"]:
        lines.append("Known preferences:\n- " + "\n- ".join(state["preferences"][:10]))
    return "\n".join(lines)

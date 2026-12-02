from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.brain import (
    add_goal,
    clear_goals,
    format_brain_context,
    infer_mood,
    set_mood,
    set_plan,
)
from core.engine import AgentEngine


def test_brain_state_is_private_and_bounded(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    state = set_mood("focused")
    state = add_goal("Build a public website")
    state = set_plan(["Inspect requirements", "Build page", "Test page"])

    assert state["mood"] == "focused"
    assert state["goals"] == ["Build a public website"]
    assert state["plan"] == ["Inspect requirements", "Build page", "Test page"]

    context = format_brain_context()
    assert "focused" in context
    assert "Build a public website" in context

    clear_goals()
    assert add_goal("api_key=secret-value")["goals"] == ["[REDACTED]"]


def test_mood_inference_is_conservative() -> None:
    assert infer_mood("I am tired and want a short answer") == "tired"
    assert infer_mood("I'm excited to start") == "excited"
    assert infer_mood("Please explain the code") == "neutral"


def test_engine_injects_mood_and_goal_context(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    set_mood("calm")
    add_goal("Manage a public website")

    class FakeGateway:
        def __init__(self) -> None:
            self.messages = None

        async def complete(self, messages, tools=None):
            del tools
            self.messages = messages
            return {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}

    gateway = FakeGateway()
    answer = asyncio.run(AgentEngine(gateway).run("I'm tired. Keep this simple."))

    assert answer == "Done."
    system = gateway.messages[0]["content"]
    assert "Private Afsha brain state" in system
    assert "tired" in system
    assert "Manage a public website" in system

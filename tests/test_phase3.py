from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

import server
from core.memory import MemoryStore
from core.swarm import AgentSwarm, ROLE_PROMPTS, should_auto_swarm
from core.skill_registry import SkillRegistry


def test_swarm_runs_architect_coder_and_reviewer_roles() -> None:
    class FakeGateway:
        def __init__(self) -> None:
            self.outputs = ["Plan ready.", "Implementation complete.", "Review passed."]

        async def complete(self, messages, tools=None):
            output = self.outputs.pop(0)
            return {"choices": [{"message": {"role": "assistant", "content": output}}]}

    roles: list[str] = []
    swarm = AgentSwarm(FakeGateway(), SkillRegistry())

    result = asyncio.run(
        swarm.run(
            "Build a small feature.",
            on_role_start=roles.append,
        )
    )

    assert roles == ["Architect", "Coder", "Reviewer"]
    assert result == "Review passed."


def test_swarm_classifier_selects_broad_coding_tasks_only() -> None:
    assert should_auto_swarm("Implement a feature and add tests.")
    assert should_auto_swarm("Fix the bug, then refactor the module.")
    assert not should_auto_swarm("Open Instagram in my browser.")
    assert not should_auto_swarm("Explain what this function does.")
    assert not should_auto_swarm("Fix a typo.")
    assert all(
        "reply strictly in clean, natural Roman Hinglish" in prompt
        for prompt in ROLE_PROMPTS.values()
    )


def test_swarm_passes_conversation_history_to_each_role() -> None:
    class FakeGateway:
        def __init__(self) -> None:
            self.messages = []

        async def complete(self, messages, tools=None):
            self.messages.append(messages)
            return {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}

    gateway = FakeGateway()
    history = [
        {"role": "user", "content": "We are working on the browser feature."},
        {"role": "assistant", "content": "I will preserve the visible browser mode."},
    ]

    asyncio.run(AgentSwarm(gateway, SkillRegistry()).run("Add its tests.", history=history))

    assert len(gateway.messages) == 3
    assert all(
        messages[1:3] == history
        for messages in gateway.messages
    )


def test_dashboard_and_chat_api_use_byok_without_returning_the_key(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "shared-memory"))
    server._sessions.clear()
    server._session_locks.clear()
    gateways: list[dict[str, object]] = []
    histories: list[list[dict[str, str]]] = []
    swarm_tasks: list[str] = []

    class FakeGateway:
        def __init__(self, provider=None, model=None, api_key=None):
            gateways.append(
                {"provider": provider, "model": model, "api_key": api_key}
            )
            self.client = SimpleNamespace(close=self.close)

        async def close(self):
            return None

    class FakeAgent:
        def __init__(self, gateway):
            self.gateway = gateway

        async def run(self, prompt, history=None, on_tool_call=None):
            histories.append(list(history or []))
            if on_tool_call:
                on_tool_call("web_search", {"query": "latest docs"})
            return f"Answer: {prompt}"

    class FakeSwarm:
        def __init__(self, _gateway):
            pass

        async def run(self, task, history=None, on_tool_call=None):
            swarm_tasks.append(task)
            histories.append(list(history or []))
            return f"Swarm answer: {task}"

    monkeypatch.setattr(server, "LLMGateway", FakeGateway)
    monkeypatch.setattr(server, "AgentEngine", FakeAgent)
    monkeypatch.setattr(server, "AgentSwarm", FakeSwarm)

    with TestClient(server.app) as client:
        dashboard_response = client.get("/")
        skills_response = client.get("/api/skills")
        first = client.post(
            "/api/chat",
            json={
                "message": "Search the docs.",
                "session_id": "5b021b52-5cf2-4d58-b671-77ed7a4e9051",
                "provider": "github",
                "api_key": "test-secret",
            },
        )
        second = client.post(
            "/api/chat",
            json={
                "message": "Summarize them.",
                "session_id": "5b021b52-5cf2-4d58-b671-77ed7a4e9051",
                "provider": "github",
            },
        )
        third = client.post(
            "/api/chat",
            json={
                "message": "Continue from the other browser session.",
                "session_id": "29f1595c-a0d7-4a6c-9a9d-bf5f2d121d53",
                "provider": "github",
            },
        )
        MemoryStore().forget_conversation_history()
        fourth = client.post(
            "/api/chat",
            json={
                "message": "Start over after the archive was cleared.",
                "session_id": "29f1595c-a0d7-4a6c-9a9d-bf5f2d121d53",
                "provider": "github",
            },
        )
        fifth = client.post(
            "/api/chat",
            json={
                "message": "Implement a feature and add tests.",
                "session_id": "29f1595c-a0d7-4a6c-9a9d-bf5f2d121d53",
                "provider": "github",
            },
        )

    assert dashboard_response.status_code == 200
    assert "Afsha Developer Console" in dashboard_response.text
    assert skills_response.status_code == 200
    assert any(skill["name"] == "web_search" for skill in skills_response.json())
    assert first.status_code == 200
    assert first.json()["tools_called"] == ["web_search"]
    assert second.json()["answer"] == "Answer: Summarize them."
    assert third.status_code == 200
    assert histories[2] == [
        {"role": "user", "content": "Search the docs."},
        {"role": "assistant", "content": "Answer: Search the docs."},
        {"role": "user", "content": "Summarize them."},
        {"role": "assistant", "content": "Answer: Summarize them."},
    ]
    assert fourth.status_code == 200
    assert histories[3] == []
    assert fifth.status_code == 200
    assert fifth.json()["answer"] == "Swarm answer: Implement a feature and add tests."
    assert swarm_tasks == ["Implement a feature and add tests."]
    assert histories[1] == [
        {"role": "user", "content": "Search the docs."},
        {"role": "assistant", "content": "Answer: Search the docs."},
    ]
    assert gateways[0]["api_key"] == "test-secret"
    assert "test-secret" not in first.text

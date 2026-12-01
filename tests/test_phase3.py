from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

import server
from core.swarm import AgentSwarm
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


def test_dashboard_and_chat_api_use_byok_without_returning_the_key(
    monkeypatch,
) -> None:
    server._sessions.clear()
    server._session_locks.clear()
    gateways: list[dict[str, object]] = []
    histories: list[list[dict[str, str]]] = []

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

    monkeypatch.setattr(server, "LLMGateway", FakeGateway)
    monkeypatch.setattr(server, "AgentEngine", FakeAgent)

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

    assert dashboard_response.status_code == 200
    assert "Afsha Developer Console" in dashboard_response.text
    assert skills_response.status_code == 200
    assert any(skill["name"] == "web_search" for skill in skills_response.json())
    assert first.status_code == 200
    assert first.json()["tools_called"] == ["web_search"]
    assert second.json()["answer"] == "Answer: Summarize them."
    assert histories[1] == [
        {"role": "user", "content": "Search the docs."},
        {"role": "assistant", "content": "Answer: Search the docs."},
    ]
    assert gateways[0]["api_key"] == "test-secret"
    assert "test-secret" not in first.text

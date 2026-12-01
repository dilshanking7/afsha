from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import server
from core.engine import AgentEngine
from core.skill_registry import registry
from skills.browser_agent import (
    BrowserSession,
    _headless_setting,
    _safe_display_url,
    browser_navigate,
)


def test_browser_skills_are_registered() -> None:
    assert {
        "browser_navigate",
        "browser_click",
        "browser_type",
        "browser_scroll",
        "browser_read_page",
    }.issubset(registry.names())


def test_browser_defaults_to_headless_and_can_be_shown_locally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFSHA_BROWSER_HEADLESS", raising=False)
    assert _headless_setting() is True

    monkeypatch.setenv("AFSHA_BROWSER_HEADLESS", "false")
    assert _headless_setting() is False


def test_browser_rejects_local_and_non_http_destinations() -> None:
    for url in ("http://127.0.0.1:8000", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            asyncio.run(browser_navigate(url))


def test_browser_status_redacts_sensitive_url_query_values() -> None:
    url = _safe_display_url(
        "https://example.test/search?q=hello&api_key=secret#fragment"
    )
    assert "api_key=%5Bredacted%5D" in url
    assert "secret" not in url
    assert "fragment" not in url


def test_browser_websocket_guard_blocks_private_network() -> None:
    session = BrowserSession()

    class FakeRoute:
        url = "ws://127.0.0.1:8080/socket"
        closed = None

        async def close(self, **kwargs) -> None:
            self.closed = kwargs

    route = FakeRoute()
    asyncio.run(session._guard_websocket(route))

    assert route.closed["code"] == 1008
    assert "Private network" in route.closed["reason"]


def test_browser_action_saves_screenshot_and_records_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    session = BrowserSession()

    class FakePage:
        url = "https://example.test/page"

        def is_closed(self) -> bool:
            return False

        async def screenshot(self, **_) -> bytes:
            return b"png-data"

    page = FakePage()
    session._page = page

    async def ensure_page():
        return page

    async def action(active_page):
        assert active_page is page
        return {"result": "clicked"}

    monkeypatch.setattr(session, "_ensure_page", ensure_page)

    async def run_action():
        result = await session._record("click", "Submit", action)
        status = await session.status()
        return result, status

    result, status = asyncio.run(run_action())

    assert result == {"result": "clicked"}
    assert session.screenshot_path.read_bytes() == b"png-data"
    assert status["browser_ready"] is True
    assert status["url"] == "https://example.test/page"
    assert status["history"][-1]["action"] == "click"
    assert status["history"][-1]["status"] == "complete"


def test_browser_status_remains_available_during_an_active_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    session = BrowserSession()

    class FakePage:
        url = "https://example.test/"

        def is_closed(self) -> bool:
            return False

        async def screenshot(self, **_) -> bytes:
            return b"png-data"

    page = FakePage()
    session._page = page
    started = asyncio.Event()
    finish = asyncio.Event()

    async def ensure_page():
        return page

    async def slow_action(_):
        started.set()
        await finish.wait()
        return "done"

    monkeypatch.setattr(session, "_ensure_page", ensure_page)

    async def verify():
        task = asyncio.create_task(session._record("navigate", "example", slow_action))
        await started.wait()
        session._active = True
        state = await asyncio.wait_for(session.status(), timeout=0.1)
        finish.set()
        await task
        return state

    status = asyncio.run(verify())
    assert status["active"] is True
    assert status["action"] == "navigate: example"


def test_engine_injects_current_date_into_system_message() -> None:
    class FakeGateway:
        messages = None

        async def complete(self, messages, tools=None):
            del tools
            self.messages = messages
            return {"choices": [{"message": {"role": "assistant", "content": "Today."}}]}

    gateway = FakeGateway()

    assert asyncio.run(
        AgentEngine(gateway).run("What is today's date?")
    ) == "Today."
    expected_date = datetime.now().astimezone().date().isoformat()
    assert f"Current date: {expected_date}." in gateway.messages[0]["content"]


def test_browser_status_and_screenshot_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screenshot = tmp_path / "browser_latest.png"
    screenshot.write_bytes(b"test-png")
    monkeypatch.setattr(server.browser_session, "screenshot_path", screenshot)
    monkeypatch.setattr(
        server.browser_session,
        "status",
        lambda: _resolved(
            {
                "active": True,
                "browser_ready": True,
                "url": "https://example.test",
                "action": "navigate complete",
                "history": [],
                "screenshot_available": True,
                "screenshot_url": "/api/browser/screenshot",
            }
        ),
    )

    with TestClient(server.app) as client:
        status_response = client.get("/api/browser/latest")
        image_response = client.get("/api/browser/screenshot")

    assert status_response.status_code == 200
    assert status_response.json()["active"] is True
    assert status_response.json()["screenshot_url"] == "/api/browser/screenshot"
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/png"
    assert image_response.content == b"test-png"


async def _resolved(value):
    return value

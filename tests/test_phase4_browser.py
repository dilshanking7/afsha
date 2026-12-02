from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server
import skills.browser_agent as browser_agent
from core.engine import AgentEngine
from core.skill_registry import SkillRegistry, registry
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
        "browser_submit_form",
        "browser_type",
        "install_chromium",
        "browser_scroll",
        "browser_read_page",
    }.issubset(registry.names())


def test_browser_defaults_to_visible_locally_and_headless_in_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("CI", "CODESPACES", "GITHUB_ACTIONS", "AFSHA_CLOUD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AFSHA_BROWSER_HEADLESS", raising=False)
    assert _headless_setting() is False

    monkeypatch.setenv("CODESPACES", "true")
    assert _headless_setting() is True

    monkeypatch.setenv("AFSHA_BROWSER_HEADLESS", "false")
    assert _headless_setting() is False


def test_browser_visible_mode_requires_a_gui_without_headless_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    with pytest.raises(RuntimeError, match="headless fallback is disabled"):
        browser_agent._require_visible_desktop("linux")


def test_browser_visible_launch_passes_headless_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch_options: list[dict[str, bool]] = []

    class FakePage:
        async def route_web_socket(self, *_args) -> None:
            return None

        async def route(self, *_args) -> None:
            return None

    class FakeContext:
        async def new_page(self):
            return FakePage()

    class FakeBrowser:
        async def new_context(self, **_kwargs):
            return FakeContext()

    class FakePlaywright:
        class Chromium:
            async def launch(self, **kwargs):
                launch_options.append(kwargs)
                return FakeBrowser()

        def __init__(self) -> None:
            self.chromium = self.Chromium()

        async def start(self):
            return self

    monkeypatch.setattr(browser_agent, "_headless_setting", lambda: False)
    monkeypatch.setattr(browser_agent, "_require_visible_desktop", lambda: None)
    monkeypatch.setattr(
        "playwright.async_api.async_playwright",
        lambda: FakePlaywright(),
    )

    asyncio.run(BrowserSession()._ensure_page())

    assert launch_options == [{"headless": False}]


def test_browser_rejects_local_and_non_http_destinations() -> None:
    for url in ("http://127.0.0.1:8000", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            asyncio.run(browser_navigate(url))


def test_browser_form_submission_requires_confirmation() -> None:
    session = BrowserSession()

    with pytest.raises(PermissionError, match="explicit user approval"):
        asyncio.run(session.submit_form("Register"))


def test_browser_click_cannot_bypass_form_submission_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = BrowserSession()
    clicked: list[bool] = []

    class FakeLocator:
        async def evaluate(self, _script: str) -> bool:
            return True

        async def click(self, **_kwargs) -> None:
            clicked.append(True)

    async def find_locator(*_args, **_kwargs):
        return FakeLocator()

    async def record(_action, _details, operation):
        return await operation(object())

    monkeypatch.setattr(browser_agent, "_find_locator", find_locator)
    monkeypatch.setattr(session, "_record", record)

    with pytest.raises(PermissionError, match="explicit user approval"):
        asyncio.run(session.click("Register"))
    assert clicked == []


def test_sensitive_browser_click_requires_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = BrowserSession()

    class FakeLocator:
        async def evaluate(self, _script: str) -> bool:
            return False

        async def click(self, **_kwargs) -> None:
            pytest.fail("Sensitive browser action ran without approval")

    async def ensure_page():
        return SimpleNamespace()

    async def find_locator(*_args, **_kwargs):
        return FakeLocator()

    monkeypatch.setattr(session, "_ensure_page", ensure_page)
    monkeypatch.setattr(browser_agent, "_find_locator", find_locator)

    with pytest.raises(PermissionError, match="explicit user approval"):
        asyncio.run(session.click("Send"))


def test_browser_enter_requires_confirmation() -> None:
    session = BrowserSession()

    with pytest.raises(PermissionError, match="explicit user approval"):
        asyncio.run(session.type_text("Search", "hackathon", press_enter=True))


def test_install_chromium_requires_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_run(*_args, **_kwargs):
        pytest.fail("Playwright must not download Chromium without approval")

    monkeypatch.setattr(browser_agent.subprocess, "run", unexpected_run)

    with pytest.raises(PermissionError, match="explicit user approval"):
        browser_agent.install_chromium()


def test_install_chromium_uses_playwright_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="Chromium ready", stderr="")

    monkeypatch.setattr(browser_agent.subprocess, "run", fake_run)

    assert browser_agent.install_chromium(confirmed=True) == "Chromium ready"
    command, options = calls[0]
    assert command == [
        browser_agent.sys.executable,
        "-m",
        "playwright",
        "install",
        "chromium",
    ]
    assert options["timeout"] == browser_agent.BROWSER_INSTALL_TIMEOUT_SECONDS


def test_engine_asks_before_submitting_browser_form() -> None:
    executed: list[tuple[str, bool]] = []

    async def browser_submit_form(
        selector_or_text: str,
        confirmed: bool = False,
    ) -> str:
        executed.append((selector_or_text, confirmed))
        return "form submitted"

    skills = SkillRegistry()
    skills.register(browser_submit_form)

    class FakeGateway:
        async def complete(self, messages, tools=None):
            del tools
            if not any(message.get("role") == "tool" for message in messages):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "submit-call",
                                        "type": "function",
                                        "function": {
                                            "name": "browser_submit_form",
                                            "arguments": '{"selector_or_text":"Register"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"content": "Done."}}]}

    cancelled_answer = asyncio.run(
        AgentEngine(FakeGateway(), skills=skills).run(
            "Register me.",
            on_tool_approval=lambda _name, _arguments: False,
        )
    )
    assert cancelled_answer == "Done."
    assert executed == []

    asyncio.run(
        AgentEngine(FakeGateway(), skills=skills).run(
            "Register me.",
            on_tool_approval=lambda _name, _arguments: True,
        )
    )
    assert executed == [("Register", True)]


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

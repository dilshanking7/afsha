from __future__ import annotations

from types import SimpleNamespace

import pytest

from core import update


def test_update_check_reports_only_newer_official_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, url: str):
            assert url == update.LATEST_RELEASE_URL
            return SimpleNamespace(status_code=200, json=lambda: {"tag_name": "v0.3.0"})

    monkeypatch.setattr(update.httpx, "AsyncClient", lambda **_kwargs: FakeClient())

    assert __import__("asyncio").run(update.check_for_update("0.2.0")) == "v0.3.0"
    assert __import__("asyncio").run(update.check_for_update("0.3.0")) is None


def test_update_check_compares_main_commit_when_no_release_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = [
        SimpleNamespace(status_code=404, json=lambda: {}),
        SimpleNamespace(status_code=200, json=lambda: {"sha": "b" * 40}),
    ]

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url: str):
            return responses.pop(0)

    monkeypatch.setattr(update.httpx, "AsyncClient", lambda **_kwargs: FakeClient())
    monkeypatch.setattr(update, "_installed_commit", lambda: "a" * 40)

    assert __import__("asyncio").run(update.check_for_update("0.2.0")) == "main@bbbbbbbbbbbb"


def test_update_install_requires_confirmation() -> None:
    with pytest.raises(PermissionError, match="explicit user confirmation"):
        update.install_afsha_update()


def test_update_installs_only_from_official_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="Successfully installed afsha", stderr="")

    monkeypatch.setattr(update.subprocess, "run", fake_run)

    result = update.install_afsha_update(confirmed=True)

    assert "Successfully installed" in result
    command, options = calls[0]
    assert command[:3] == [update.sys.executable, "-m", "pip"]
    assert command[-1] == update.SOURCE_URL
    assert options["timeout"] == update.UPDATE_TIMEOUT_SECONDS
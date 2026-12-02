from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.engine import AgentEngine
from core.skill_registry import SkillRegistry
from skills import package_tools


def test_install_python_package_requires_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_run(*_args, **_kwargs):
        pytest.fail("pip must not run without user approval")

    monkeypatch.setattr(package_tools.subprocess, "run", unexpected_run)

    with pytest.raises(PermissionError, match="explicit user approval"):
        package_tools.install_python_package("requests")


@pytest.mark.parametrize(
    "package_spec",
    [
        "https://example.test/package.whl",
        "git+https://example.test/package.git",
        "./local-package",
        "--index-url=https://example.test",
        "requests; os_name == 'nt'",
    ],
)
def test_install_python_package_rejects_non_pypi_specs(
    package_spec: str,
) -> None:
    with pytest.raises(ValueError, match="PyPI package name"):
        package_tools.install_python_package(package_spec, confirmed=True)


def test_install_python_package_uses_only_pypi_wheels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="Successfully installed requests", stderr="")

    monkeypatch.setattr(package_tools.subprocess, "run", fake_run)

    result = package_tools.install_python_package("requests>=2.0", confirmed=True)

    assert "Installed requests>=2.0" in result
    command, options = calls[0]
    assert command[:3] == [package_tools.sys.executable, "-m", "pip"]
    assert "--only-binary=:all:" in command
    assert command[command.index("--index-url") + 1] == "https://pypi.org/simple"
    assert command[-1] == "requests>=2.0"
    assert options["timeout"] == package_tools.INSTALL_TIMEOUT_SECONDS
    assert options["check"] is False


def test_agent_requires_approval_before_running_package_installer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approvals: list[tuple[str, dict[str, object]]] = []

    def unexpected_run(*_args, **_kwargs):
        pytest.fail("pip must not run when installation is declined")

    monkeypatch.setattr(package_tools.subprocess, "run", unexpected_run)
    skills = SkillRegistry()
    skills.register(package_tools.install_python_package)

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
                                        "id": "install-call",
                                        "type": "function",
                                        "function": {
                                            "name": "install_python_package",
                                            "arguments": '{"package_spec":"requests"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"content": "Cancelled."}}]}

    answer = asyncio.run(
        AgentEngine(FakeGateway(), skills=skills).run(
            "Install requests.",
            on_tool_approval=lambda name, arguments: approvals.append((name, arguments)) or False,
        )
    )

    assert answer == "Cancelled."
    assert approvals == [("install_python_package", {"package_spec": "requests"})]
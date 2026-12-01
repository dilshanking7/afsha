from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from rich.console import Console
from typer.testing import CliRunner

import cli
from core.llm_gateway import LLMGateway
from core.skill_registry import SkillRegistry, registry
from core.user_config import load_user_config, save_user_config, user_config_path


def test_user_config_saves_keys_with_owner_only_permissions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    path = save_user_config("groq", "openai/gpt-oss-20b", {"groq": "user-secret"})
    config = load_user_config()

    assert path == tmp_path / ".afsha" / "config.json"
    assert config == {
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
        "api_keys": {"groq": "user-secret"},
        "voice": None,
    }
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_gateway_uses_saved_provider_model_and_api_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "AFSHA_PROVIDER",
        "AFSHA_MODEL",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GITHUB_MODELS_TOKEN",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    save_user_config("groq", "openai/gpt-oss-20b", {"groq": "saved-key"})

    gateway = LLMGateway(client=object())

    assert gateway.provider == "groq"
    assert gateway.model == "openai/gpt-oss-20b"
    assert gateway.api_key == "saved-key"


def test_agent_skills_use_the_launch_directory_as_workspace(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    Path("project.txt").write_text("current project", encoding="utf-8")

    cli._engine(provider="ollama")

    read_file = registry.get("read_file").function
    assert read_file(path="project.txt") == "current project"


def test_first_run_setup_saves_a_password_prompted_api_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "AFSHA_PROVIDER",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GITHUB_MODELS_TOKEN",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)

    def answer_prompt(message: str, **kwargs: object) -> str:
        if message == "Default provider":
            return "groq"
        if message == "groq API key":
            assert kwargs["password"] is True
            return "wizard-secret"
        if message.startswith("Default model"):
            return "openai/gpt-oss-20b"
        raise AssertionError(f"Unexpected setup prompt: {message}")

    monkeypatch.setattr(cli.Prompt, "ask", answer_prompt)

    cli._first_run_setup()

    assert load_user_config()["api_keys"]["groq"] == "wizard-secret"
    assert load_user_config()["provider"] == "groq"
    assert load_user_config()["model"] == "openai/gpt-oss-20b"


def test_cli_help_exposes_web_and_swarm_commands() -> None:
    result = CliRunner().invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    assert "web" in result.output
    assert "swarm" in result.output


def test_startup_dashboard_shows_session_tools_and_compacts_for_narrow_terminals(
    tmp_path: Path,
    monkeypatch,
) -> None:
    skills = SkillRegistry()

    def placeholder() -> str:
        return "ok"

    for name in (
        "read_file",
        "browser_navigate",
        "web_search",
        "git_status_diff",
        "save_memory",
        "security_scope",
        "mcp_local_ping",
    ):
        skills.register(placeholder, name=name)

    agent = SimpleNamespace(
        gateway=SimpleNamespace(provider="groq"),
        skills=skills,
    )
    monkeypatch.chdir(tmp_path)

    for width in (120, 60):
        rich_console = Console(record=True, width=width, color_system=None)
        monkeypatch.setattr(cli, "console", rich_console)
        cli._print_startup_dashboard(
            agent,
            "openai/gpt-oss-20b",
            "abc12345",
        )
        output = rich_console.export_text()

        assert "###" in output
        assert "Afsha Agent v0.2.0" in output
        assert "groq/openai/gpt-oss-20b" in output
        assert "abc12345" in output
        assert tmp_path.name in output
        assert "Available Tools & Skills" in output
        assert "read_file" in output
        assert "browser_navigate" in output
        assert "7 tools" in output
        assert "1 skill" in output
        assert "0 learned" in output
        assert "Voice" in output
        assert "/help" in output
        assert "for commands" in output


def test_one_shot_swarm_command_runs_and_closes_gateway(
    monkeypatch,
) -> None:
    closed: list[bool] = []

    async def close() -> None:
        closed.append(True)

    fake_gateway = SimpleNamespace(
        client=SimpleNamespace(close=close),
        provider="ollama",
        model="local-model",
        api_key=None,
    )
    fake_agent = SimpleNamespace(gateway=fake_gateway, skills=object())

    class FakeSwarm:
        def __init__(self, gateway, skills) -> None:
            assert gateway is fake_gateway
            assert skills is fake_agent.skills

        async def run(self, task: str, **kwargs: object) -> str:
            assert task == "Check the docs"
            assert {
                "on_tool_call",
                "on_tool_error",
                "on_tool_approval",
                "on_role_start",
            } == set(kwargs)
            return "Review complete"

    def create_fake_agent(**options: object) -> SimpleNamespace:
        assert options == {"provider": None, "model": None}
        return fake_agent

    monkeypatch.setattr(cli, "_engine", create_fake_agent)
    monkeypatch.setattr(cli, "AgentSwarm", FakeSwarm)

    result = CliRunner().invoke(cli.app, ["swarm", "Check the docs"])

    assert result.exit_code == 0, result.output
    assert "Review complete" in result.output
    assert closed == [True]


def test_web_command_runs_uvicorn_on_requested_port(monkeypatch) -> None:
    import uvicorn

    calls: list[tuple[str, int, str]] = []
    web_app = SimpleNamespace()
    fake_server = ModuleType("server")
    fake_server.app = web_app
    monkeypatch.setitem(sys.modules, "server", fake_server)

    def fake_run(app, host: str, port: int, log_level: str) -> None:
        assert app is web_app
        calls.append((host, port, log_level))

    monkeypatch.setattr(uvicorn, "run", fake_run)

    result = CliRunner().invoke(cli.app, ["web", "--port", "8765"])

    assert result.exit_code == 0, result.output
    assert calls == [("127.0.0.1", 8765, "info")]


def test_config_save_preserves_current_gateway_preferences(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    gateway = SimpleNamespace(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="saved-gemini-key",
    )

    cli._save_current_config(SimpleNamespace(gateway=gateway))

    config = load_user_config()
    assert config["provider"] == "gemini"
    assert config["model"] == "gemini-2.5-flash"
    assert config["api_keys"]["gemini"] == "saved-gemini-key"
    assert user_config_path().exists()

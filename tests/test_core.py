from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.engine import AgentEngine
from core.llm_gateway import LLMGateway, ModelRouter
from core.skill_registry import SkillRegistry
from skills.base_tools import read_file, run_shell, write_file


def test_model_router_separates_simple_and_coding_tasks() -> None:
    router = ModelRouter(fast_model="fast", heavy_model="heavy")

    assert router.route("What time is it?") == "fast"
    assert router.route("Implement a Python function and add a test") == "heavy"


def test_gateway_uses_selected_provider_models() -> None:
    router = ModelRouter()
    gateway = LLMGateway(provider="github", client=object(), router=router)

    assert gateway.provider == "github"
    assert gateway.select_model("What is 2 + 2?") == "gpt-4o-mini"
    assert gateway.select_model("Debug this Python function") == "gpt-4o"


def test_skill_schema_uses_annotations_and_docstring() -> None:
    skills = SkillRegistry()

    def greet(name: str, excited: bool = False) -> str:
        """Greet a person.

        Args:
            name: The person's name.
            excited: Whether to add emphasis.
        """
        return name

    skills.register(greet)
    schema = skills.tool_schemas()[0]["function"]
    assert schema["description"] == "Greet a person."
    assert schema["parameters"]["required"] == ["name"]
    assert schema["parameters"]["properties"]["name"] == {
        "type": "string",
        "description": "The person's name.",
    }
    assert schema["parameters"]["properties"]["excited"]["type"] == "boolean"


def test_skill_loader_resolves_postponed_annotations(tmp_path: Path) -> None:
    (tmp_path / "plugin.py").write_text(
        'from __future__ import annotations\n'
        'from core.skill_registry import register_skill\n'
        '@register_skill\n'
        'def greet(name: str) -> str:\n'
        '    """Greet a person."""\n'
        '    return name\n',
        encoding="utf-8",
    )
    skills = SkillRegistry()

    assert skills.load_directory(tmp_path) == ["greet"]
    assert skills.tool_schemas()[0]["function"]["parameters"]["properties"]["name"] == {
        "type": "string"
    }


def test_file_tools_are_workspace_scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_file("nested/note.txt", "hello")

    assert read_file("nested/note.txt") == "hello"
    with pytest.raises(ValueError, match="inside the current workspace"):
        read_file("../outside.txt")


def test_run_shell_blocks_destructive_commands() -> None:
    with pytest.raises(ValueError, match="blocked"):
        run_shell("rm -rf important")
    with pytest.raises(ValueError, match="operators"):
        run_shell("echo safe; rm -rf important")
    with pytest.raises(ValueError, match="blocked"):
        run_shell("python -c 'print(1)'")
    with pytest.raises(ValueError, match="Git subcommand"):
        run_shell("git push")


def test_engine_feeds_tool_errors_back_for_recovery() -> None:
    skills = SkillRegistry()
    calls = 0

    def succeed(value: int) -> int:
        return value

    skills.register(succeed)

    class FakeGateway:
        async def complete(self, messages, tools=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                message = SimpleNamespace(
                    model_dump=lambda **_: {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "missing", "arguments": "{}"},
                            }
                        ],
                    },
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(name="missing", arguments="{}"),
                        )
                    ],
                    content=None,
                )
            else:
                assert "Unknown skill" in messages[-1]["content"]
                message = SimpleNamespace(
                    model_dump=lambda **_: {"role": "assistant", "content": "Recovered."},
                    tool_calls=None,
                    content="Recovered.",
                )
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    result = asyncio.run(AgentEngine(FakeGateway(), skills=skills).run("Try the tool."))
    assert result == "Recovered."
    assert calls == 2

from __future__ import annotations

import asyncio
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI
from rich.console import Console
from typer.testing import CliRunner

import cli
from core.engine import AgentEngine, DEFAULT_SYSTEM_PROMPT
from core.llm_gateway import GatewayError, LLMGateway, ModelRouter
from core.memory import MemoryStore
from core.skill_registry import SkillRegistry, registry
from core.swarm import ROLE_PROMPTS
import skills.base_tools as base_tools
from skills.base_tools import (
    _is_protected_windows_path,
    create_folder,
    list_dir,
    read_file,
    run_shell,
    search_files,
    write_file,
)


def test_model_router_separates_simple_and_coding_tasks() -> None:
    router = ModelRouter(fast_model="fast", heavy_model="heavy")

    assert router.route("What time is it?") == "fast"
    assert router.route("Implement a Python function and add a test") == "heavy"


def test_current_provider_model_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFSHA_FAST_MODEL", raising=False)
    monkeypatch.delenv("AFSHA_HEAVY_MODEL", raising=False)
    expected_models = {
        "ollama": ("qwen2.5:0.5b", "qwen2.5:1.5b"),
        "groq": ("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
        "gemini": ("gemini-2.5-flash", "gemini-2.5-flash"),
        "openrouter": (
            "meta-llama/llama-3.3-70b-instruct:free",
            "meta-llama/llama-3.3-70b-instruct:free",
        ),
    }

    for provider, expected in expected_models.items():
        router = ModelRouter()
        router.configure(provider)
        assert (router.fast_model, router.heavy_model) == expected


def test_provider_autodetection_uses_active_keys_before_local_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "AFSHA_PROVIDER",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GITHUB_MODELS_TOKEN",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    assert LLMGateway._select_provider(None) == "groq"

    monkeypatch.delenv("GROQ_API_KEY")
    assert LLMGateway._select_provider(None) == "gemini"

    monkeypatch.delenv("GEMINI_API_KEY")
    assert LLMGateway._select_provider(None) == "openrouter"

    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("GITHUB_TOKEN", "retired-github-token")
    assert LLMGateway._select_provider(None) == "ollama"


def test_gateway_lists_models_from_provider_endpoint() -> None:
    requests: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "zeta-model", "object": "model", "created": 0, "owned_by": "groq"},
                    {"id": "alpha-model", "object": "model", "created": 0, "owned_by": "groq"},
                ],
            },
        )

    gateway = LLMGateway(provider="groq", client=object())
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    gateway.client = AsyncOpenAI(
        api_key="test-token",
        base_url=gateway.base_url,
        http_client=http_client,
    )

    async def list_and_close() -> list[str]:
        try:
            return await gateway.list_models()
        finally:
            await gateway.client.close()

    assert asyncio.run(list_and_close()) == ["alpha-model", "zeta-model"]
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/openai/v1/models"


def test_gateway_dynamically_selects_available_groq_model() -> None:
    requested_models: list[str] = []
    model_list_requests = 0

    class FakeClient:
        class Models:
            async def list(self):
                nonlocal model_list_requests
                model_list_requests += 1
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(id="openai/gpt-oss-20b"),
                        SimpleNamespace(id="openai/gpt-oss-120b"),
                        SimpleNamespace(id="llama-3.3-70b-versatile"),
                    ]
                )

        class Completions:
            async def create(self, **kwargs):
                requested_models.append(kwargs["model"])
                return "ok"

        def __init__(self) -> None:
            self.models = self.Models()
            self.chat = SimpleNamespace(
                completions=self.Completions(),
            )

    gateway = LLMGateway(provider="groq", client=FakeClient())

    async def verify() -> None:
        await gateway.complete([{"role": "user", "content": "hello"}])
        await gateway.complete(
            [{"role": "user", "content": "Implement a code change"}]
        )

    asyncio.run(verify())

    assert requested_models == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    assert model_list_requests == 1


def test_gateway_uses_configured_model_when_live_catalog_is_unavailable() -> None:
    requested_models: list[str] = []

    class FakeClient:
        class Models:
            async def list(self):
                raise ConnectionError("catalog temporarily unavailable")

        class Completions:
            async def create(self, **kwargs):
                requested_models.append(kwargs["model"])
                return "ok"

        def __init__(self) -> None:
            self.models = self.Models()
            self.chat = SimpleNamespace(completions=self.Completions())

    gateway = LLMGateway(provider="groq", client=FakeClient())

    asyncio.run(gateway.complete([{"role": "user", "content": "hello"}]))

    assert requested_models == ["openai/gpt-oss-20b"]


@pytest.mark.parametrize(
    ("provider", "available", "prompt", "expected"),
    [
        ("gemini", ("gemini-2.5-flash", "gemini-2.0-flash"), "hello", "gemini-2.5-flash"),
        (
            "openrouter",
            ("vendor/model:free", "vendor/model:paid"),
            "hello",
            "vendor/model:free",
        ),
    ],
)
def test_gateway_prefers_provider_active_model_variants(
    provider: str,
    available: tuple[str, ...],
    prompt: str,
    expected: str,
) -> None:
    gateway = LLMGateway(provider=provider, client=object())
    gateway._available_models = available

    assert asyncio.run(gateway.resolve_model(prompt)) == expected


def test_gateway_uses_selected_provider_models() -> None:
    router = ModelRouter()
    gateway = LLMGateway(provider="github", client=object(), router=router)

    assert gateway.provider == "github"
    assert gateway.select_model("What is 2 + 2?") == "openai/gpt-4o-mini"
    assert gateway.select_model("Debug this Python function") == "openai/gpt-4o"


def test_github_gateway_prefers_models_token_and_has_legacy_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_MODELS_TOKEN", "models-token")
    monkeypatch.setenv("GITHUB_TOKEN", "classic-token")
    gateway = LLMGateway(provider="github", client=object())

    assert gateway.api_key == "models-token"
    assert gateway.base_url == "https://models.github.ai/inference"
    assert gateway._fallback_urls == ("https://models.inference.ai.azure.com",)


def test_gateway_error_includes_endpoint_and_underlying_cause() -> None:
    class FailingClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    raise ConnectionError("DNS lookup failed")

    gateway = LLMGateway(provider="gemini", client=FailingClient())

    with pytest.raises(GatewayError) as error:
        asyncio.run(gateway.complete([{"role": "user", "content": "hello"}]))

    assert "generativelanguage.googleapis.com" in str(error.value)
    assert "DNS lookup failed" in str(error.value)


def test_gateway_error_includes_http_status_url_and_body() -> None:
    request = SimpleNamespace(url="https://api.example.test/v1/chat/completions")
    response = SimpleNamespace(
        status_code=403,
        text='{"error":"token lacks model inference permission"}',
        request=request,
    )

    http_failure = type(
        "HttpFailure",
        (Exception,),
        {"status_code": 403, "request": request, "response": response},
    )

    class FailingClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    raise http_failure("Forbidden")

    gateway = LLMGateway(provider="gemini", client=FailingClient())

    with pytest.raises(GatewayError) as error:
        asyncio.run(gateway.complete([{"role": "user", "content": "hello"}]))

    assert "HTTP 403" in str(error.value)
    assert str(request.url) in str(error.value)
    assert "token lacks model inference permission" in str(error.value)


def test_engine_preserves_detailed_gateway_error() -> None:
    class FailingGateway:
        async def complete(self, messages, tools=None):
            raise GatewayError(
                "github",
                [
                    (
                        "https://models.github.ai/inference",
                        ConnectionError("token lacks model inference permission"),
                    )
                ],
            )

    with pytest.raises(RuntimeError, match="models.github.ai") as error:
        asyncio.run(AgentEngine(FailingGateway(), skills=SkillRegistry()).run("hello"))

    assert "token lacks model inference permission" in str(error.value)


@pytest.mark.parametrize("response_format", ["sdk_object", "dict", "json_string"])
def test_engine_normalizes_completion_response_formats(response_format: str) -> None:
    skills = SkillRegistry()

    def echo(value: str) -> str:
        return value

    skills.register(echo)
    assistant_call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "echo", "arguments": '{"value":"tool result"}'},
            }
        ],
    }
    final_message = {"role": "assistant", "content": "Finished.", "tool_calls": None}

    def make_response(message):
        if response_format == "sdk_object":
            sdk_message = SimpleNamespace(
                **message,
                model_dump=lambda **_: message,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=sdk_message)])
        payload = {"choices": [{"message": message}]}
        return payload if response_format == "dict" else json.dumps(payload)

    class FakeGateway:
        def __init__(self) -> None:
            self.responses = [make_response(assistant_call), make_response(final_message)]
            self.requests = []

        async def complete(self, messages, tools=None):
            self.requests.append(messages)
            return self.responses.pop(0)

    gateway = FakeGateway()

    result = asyncio.run(AgentEngine(gateway, skills=skills).run("Call echo."))

    assert result == "Finished."
    tool_message = next(
        message for message in gateway.requests[1] if message["role"] == "tool"
    )
    assert tool_message["content"] == "tool result"


def test_engine_does_not_raise_for_content_returned_by_the_gateway() -> None:
    class FakeGateway:
        def __init__(self) -> None:
            self.responses = [
                {"choices": [{"message": {"role": "assistant", "content": "Afsha OK"}}]},
            ]

        async def complete(self, messages, tools=None):
            return self.responses.pop(0)

    answer = asyncio.run(AgentEngine(FakeGateway(), skills=SkillRegistry()).run("Hii"))
    assert answer == "Afsha OK"


def test_project_overview_uses_bounded_workspace_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("import asyncio\n\nclass Agent:\n    pass\n\ndef run():\n    return True\n", encoding="utf-8")

    from skills.base_tools import project_overview

    overview = project_overview()

    assert overview["directories"] == ["src/"]
    assert overview["python_modules"] == [
        {
            "path": "src/app.py",
            "imports": ["import asyncio"],
            "symbols": ["class Agent:", "def run():"],
        }
    ]


def test_gateway_explicitly_sends_tool_schemas_and_auto_choice() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.request = None

            class Completions:
                async def create(inner_self, **kwargs):
                    self.request = kwargs
                    return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

            self.chat = SimpleNamespace(completions=Completions())

    client = FakeClient()
    gateway = LLMGateway(provider="github", client=client)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]

    asyncio.run(
        gateway.complete(
            [{"role": "user", "content": "Search the internet"}],
            tools=tools,
        )
    )

    assert client.request["tools"] == tools
    assert client.request["tool_choice"] == "auto"


def test_gateway_and_engine_return_arithmetic_completion_content() -> None:
    request_bodies: list[dict[str, object]] = []
    raw_body = (
        '{"id":"chatcmpl-test","object":"chat.completion","created":0,'
        '"model":"openai/gpt-4o-mini","choices":[{"index":0,'
        '"finish_reason":"stop","message":{"role":"assistant","content":"4"}}]}'
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=raw_body.encode(),
            headers={"content-type": "application/json"},
        )

    gateway = LLMGateway(provider="github", client=object())
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        event_hooks={"response": [gateway._capture_http_response]},
    )
    gateway.client = AsyncOpenAI(
        api_key="test-token",
        base_url=gateway.base_url,
        http_client=http_client,
    )
    debug_output: list[str] = []
    gateway.set_debug_callback(debug_output.append)

    async def get_answer() -> str:
        try:
            return await AgentEngine(gateway, skills=SkillRegistry()).run("2 + 2")
        finally:
            await gateway.client.close()

    answer = asyncio.run(get_answer())

    assert answer == "4"
    assert answer != "OK"
    assert request_bodies[0]["model"] == "openai/gpt-4o-mini"
    assert "API endpoint: https://models.github.ai/inference" in debug_output[0]
    assert "Model: openai/gpt-4o-mini" in debug_output[0]
    assert "Raw HTTP response:" in debug_output[0]
    assert raw_body in debug_output[0]


def test_engine_stops_repeated_identical_tool_calls() -> None:
    class FakeGateway:
        def __init__(self) -> None:
            self.requests = 0

        async def complete(self, messages, tools=None):
            del messages, tools
            self.requests += 1
            if self.requests <= 4:
                return {
                    "choices": [{
                        "message": {
                            "content": None,
                            "tool_calls": [{
                                "id": str(self.requests),
                                "type": "function",
                                "function": {
                                    "name": "echo",
                                    "arguments": '{"value":"same"}',
                                },
                            }],
                        }
                    }]
                }
            return {"choices": [{"message": {"content": "Stopped."}}]}

    def echo(value: str) -> str:
        return value

    skills = SkillRegistry()
    skills.register(echo)
    gateway = FakeGateway()

    answer = asyncio.run(AgentEngine(gateway, skills=skills).run("Repeat carefully."))

    assert answer == "Stopped."


def test_engine_stops_repeated_identical_tool_calls() -> None:
    class FakeGateway:
        def __init__(self) -> None:
            self.requests = 0

        async def complete(self, messages, tools=None):
            del messages, tools
            self.requests += 1
            if self.requests <= 4:
                return {
                    "choices": [{
                        "message": {
                            "content": None,
                            "tool_calls": [{
                                "id": str(self.requests),
                                "type": "function",
                                "function": {
                                    "name": "echo",
                                    "arguments": '{"value":"same"}',
                                },
                            }],
                        }
                    }]
                }
            return {"choices": [{"message": {"content": "Stopped."}}]}

    def echo(value: str) -> str:
        return value

    skills = SkillRegistry()
    skills.register(echo)
    gateway = FakeGateway()

    answer = asyncio.run(AgentEngine(gateway, skills=skills).run("Repeat carefully."))

    assert answer == "Stopped."


def test_engine_runs_web_tool_then_returns_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from skills import web_research

    class FakeDDGS:
        def __init__(self, timeout: float) -> None:
            pass

        def text(self, query: str, max_results: int):
            return [{"title": "Source", "href": "https://example.test", "body": "Evidence"}]

    monkeypatch.setattr(web_research, "DDGS", FakeDDGS)
    skills = SkillRegistry()
    skills.register(web_research.web_search)
    tool_response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "search-1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query":"latest Afsha docs","max_results":1}',
                            },
                        }
                    ],
                }
            }
        ]
    }
    final_response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "I found one source: https://example.test — Evidence.",
                }
            }
        ]
    }

    class FakeGateway:
        def __init__(self) -> None:
            self.responses = [tool_response, final_response]
            self.requests = []

        async def complete(self, messages, tools=None):
            self.requests.append((messages, tools))
            return self.responses.pop(0)

    gateway = FakeGateway()
    calls = []

    def on_tool_call(name: str, arguments: dict[str, object]) -> None:
        calls.append((name, arguments))

    answer = asyncio.run(
        AgentEngine(gateway, skills=skills).run(
            "Search the internet for the latest Afsha docs.",
            on_tool_call=on_tool_call,
        )
    )

    assert answer.startswith("I found one source:")
    assert calls == [("web_search", {"query": "latest Afsha docs", "max_results": 1})]
    assert len(gateway.requests) == 2
    assert gateway.requests[0][1] == gateway.requests[1][1]
    tool_message = next(
        message for message in gateway.requests[1][0] if message["role"] == "tool"
    )
    assert "Evidence" in tool_message["content"]


def test_github_gateway_fails_over_to_legacy_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_url = "https://models.github.ai/inference"
    fallback_url = "https://models.inference.ai.azure.com"

    not_found = type(
        "NotFound",
        (Exception,),
        {
            "status_code": 404,
            "request": SimpleNamespace(url=f"{first_url}/chat/completions"),
        },
    )

    class FakeClient:
        def __init__(self, fails: bool) -> None:
            self.fails = fails
            self.models = []

            class Completions:
                async def create(inner_self, **kwargs):
                    self.models.append(kwargs["model"])
                    if self.fails:
                        raise not_found("endpoint not found")
                    return "completion"

            self.chat = SimpleNamespace(completions=Completions())

    gateway = LLMGateway(provider="github", api_key="test-token")
    primary = FakeClient(fails=True)
    fallback = FakeClient(fails=False)
    gateway.client = primary
    monkeypatch.setattr(gateway, "_new_client", lambda endpoint: fallback)

    result = asyncio.run(gateway.complete([{"role": "user", "content": "hello"}]))

    assert result.content == "completion"
    assert gateway.base_url == fallback_url
    assert primary.models == ["openai/gpt-4o-mini"]
    assert fallback.models == ["gpt-4o-mini"]


def test_doctor_command_reports_provider_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    async def diagnostics():
        return [
            {
                "provider": "github",
                "key_env": "GITHUB_MODELS_TOKEN, GITHUB_TOKEN",
                "credential_available": False,
                "endpoint": "https://models.github.ai/inference: HTTP 401",
                "endpoint_status": "reachable",
            }
        ]

    monkeypatch.setattr(cli, "diagnose_providers", diagnostics)
    result = CliRunner().invoke(cli.app, ["doctor"])

    assert result.exit_code == 0
    assert "GITHUB_MODELS_TOKEN, GITHUB_TOKEN: missing" in result.output
    assert "HTTP 401" in result.output


def test_models_command_displays_live_provider_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeGateway:
        provider = "groq"

        def __init__(self) -> None:
            self.client = SimpleNamespace(close=self.close)

        async def list_models(self):
            return ["alpha-model", "zeta-model"]

        async def close(self):
            return None

    monkeypatch.setattr(cli, "LLMGateway", lambda: FakeGateway())

    result = CliRunner().invoke(cli.app, ["models"])

    assert result.exit_code == 0
    assert "Available models for groq" in result.output
    assert "alpha-model" in result.output
    assert "zeta-model" in result.output


def test_interactive_debug_toggle_installs_and_removes_gateway_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "memory"))

    class FakeGateway:
        provider = "github"
        model = None

        def __init__(self) -> None:
            self.callbacks = []

        def set_debug_callback(self, callback) -> None:
            self.callbacks.append(callback)

        def select_model(self, prompt: str) -> str:
            return "test-model"

    gateway = FakeGateway()
    agent = SimpleNamespace(gateway=gateway, skills=SkillRegistry())
    prompts = iter(["/help", "/debug toggle", "/debug", "/debug toggle", "exit"])
    output = Console(record=True, width=120, color_system=None)
    monkeypatch.setattr(cli, "console", output)
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(prompts))

    asyncio.run(cli._interactive(agent))

    assert gateway.callbacks == [None, cli._print_gateway_debug, None]
    assert "/provider NAME" in output.export_text()


def test_interactive_passes_and_caps_conversation_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "memory"))

    class FakeGateway:
        provider = "github"
        model = None

        def set_debug_callback(self, _callback) -> None:
            return None

        def select_model(self, _prompt: str) -> str:
            return "test-model"

    class FakeAgent:
        def __init__(self) -> None:
            self.gateway = FakeGateway()
            self.skills = SkillRegistry()
            self.turns: list[tuple[str, list[dict[str, str]]]] = []

        async def run(self, prompt: str, history=None, **_kwargs) -> str:
            self.turns.append((prompt, list(history or [])))
            return f"response to {prompt}"

    agent = FakeAgent()
    prompts = iter([*(f"request-{index}" for index in range(14)), "exit"])
    output = Console(record=True, width=120, color_system=None)
    monkeypatch.setattr(cli, "console", output)
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(prompts))

    asyncio.run(cli._interactive(agent))

    assert len(agent.turns) == 14
    assert agent.turns[1][1] == [
        {"role": "user", "content": "request-0"},
        {"role": "assistant", "content": "response to request-0"},
    ]
    assert agent.turns[-1][1] == [
        message
        for index in range(1, 13)
        for message in (
            {"role": "user", "content": f"request-{index}"},
            {"role": "assistant", "content": f"response to request-{index}"},
        )
    ]


def test_interactive_restores_archived_history_in_a_new_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "shared-memory"))

    class FakeGateway:
        provider = "github"
        model = None

        def set_debug_callback(self, _callback) -> None:
            return None

        def select_model(self, _prompt: str) -> str:
            return "test-model"

    class FakeAgent:
        def __init__(self) -> None:
            self.gateway = FakeGateway()
            self.skills = SkillRegistry()
            self.histories: list[list[dict[str, str]]] = []

        async def run(self, _prompt: str, history=None, **_kwargs) -> str:
            self.histories.append(list(history or []))
            return "Chrome was opened."

    output = Console(record=True, width=120, color_system=None)
    monkeypatch.setattr(cli, "console", output)
    first_agent = FakeAgent()
    prompts = iter(["Open Chrome", "exit"])
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(prompts))
    asyncio.run(cli._interactive(first_agent))

    second_agent = FakeAgent()
    prompts = iter(["It still didn't open", "exit"])
    asyncio.run(cli._interactive(second_agent))

    assert second_agent.histories == [[
        {"role": "user", "content": "Open Chrome"},
        {"role": "assistant", "content": "Chrome was opened."},
    ]]


def test_interactive_forget_all_confirms_and_clears_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "memory"))
    store = MemoryStore()
    store.archive_exchange("Open Chrome", "Chrome was opened.")

    class FakeGateway:
        provider = "github"
        model = None

        def set_debug_callback(self, _callback) -> None:
            return None

        def select_model(self, _prompt: str) -> str:
            return "test-model"

    agent = SimpleNamespace(gateway=FakeGateway(), skills=SkillRegistry())
    prompts = iter(["/forget all", "exit"])
    confirmations: list[str] = []
    output = Console(record=True, width=120, color_system=None)
    monkeypatch.setattr(cli, "console", output)
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(prompts))
    monkeypatch.setattr(
        cli.Confirm,
        "ask",
        lambda prompt, default=False: confirmations.append(prompt) or True,
    )

    asyncio.run(cli._interactive(agent))

    assert confirmations == ["Delete all archived conversation history?"]
    assert store.recent_conversation() == []
    assert "Deleted 1 archived exchange(s)." in output.export_text()


def test_interactive_automatically_swarms_complex_coding_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "memory"))

    class FakeGateway:
        provider = "github"
        model = None

        def set_debug_callback(self, _callback) -> None:
            return None

        def select_model(self, _prompt: str) -> str:
            return "test-model"

    class FakeAgent:
        def __init__(self) -> None:
            self.gateway = FakeGateway()
            self.skills = SkillRegistry()
            self.normal_calls = 0

        async def run(self, _prompt: str, **_kwargs) -> str:
            self.normal_calls += 1
            return "single-agent"

    swarm_calls: list[tuple[str, list[dict[str, str]]]] = []

    class FakeSwarm:
        def __init__(self, _gateway, _skills) -> None:
            return None

        async def run(self, task: str, history=None, **_kwargs) -> str:
            swarm_calls.append((task, list(history or [])))
            return "reviewed implementation"

    agent = FakeAgent()
    prompts = iter(["Implement a feature and add tests.", "exit"])
    output = Console(record=True, width=120, color_system=None)
    monkeypatch.setattr(cli, "console", output)
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(prompts))
    monkeypatch.setattr(cli, "AgentSwarm", FakeSwarm)

    asyncio.run(cli._interactive(agent))

    assert agent.normal_calls == 0
    assert swarm_calls == [("Implement a feature and add tests.", [])]
    assert "reviewed implementation" in output.export_text()


def test_cli_tool_warning_is_clean_and_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    output: list[str] = []

    class FakeConsole:
        def print(self, text: str, **kwargs) -> None:
            output.append(text)

    monkeypatch.setattr(cli, "console", FakeConsole())

    cli._tool_warning("fetch_webpage", "Tool error: HTTP 404 Not Found")

    assert output == ["⚠️ Tool warning: fetch_webpage: Tool error: HTTP 404 Not Found"]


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


def test_reloading_skill_module_does_not_duplicate_registration() -> None:
    importlib.reload(base_tools)

    assert registry.get("read_file").function is base_tools.read_file
    assert registry.get("search_files").function is base_tools.search_files


def test_file_tools_allow_explicit_absolute_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    requested_folder = tmp_path / "requested-folder"
    workspace.mkdir()
    requested_folder.mkdir()
    monkeypatch.chdir(workspace)
    target = requested_folder / "note.txt"

    write_file(str(target), "outside the workspace")

    assert read_file(str(target)) == "outside the workspace"
    assert list_dir(str(requested_folder)) == ["note.txt"]


def test_create_folder_supports_explicit_absolute_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    requested_folder = tmp_path / "another-drive" / "projects" / "demo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    result = create_folder(str(requested_folder))

    assert requested_folder.is_dir()
    assert str(requested_folder) in result
    assert create_folder(str(requested_folder)) == result


def test_create_folder_rejects_protected_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))

    with pytest.raises(PermissionError, match="protected"):
        create_folder(str(home / ".afsha" / "config.json"))


def test_engine_runs_local_folder_and_file_workflow_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    skills = SkillRegistry()
    for function in (create_folder, write_file, search_files, list_dir, read_file):
        skills.register(function)
    planned_calls = [
        ("create_folder", {"path": "reports"}),
        (
            "write_file",
            {"path": "reports/summary.txt", "content": "The project status is ready."},
        ),
        ("search_files", {"query": "status is ready", "path": "reports"}),
        ("list_dir", {"path": "reports"}),
        ("read_file", {"path": "reports/summary.txt"}),
    ]

    class FakeGateway:
        def __init__(self) -> None:
            self.call_index = 0

        async def complete(self, messages, tools=None):
            if self.call_index == len(planned_calls):
                return {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}
            name, arguments = planned_calls[self.call_index]
            self.call_index += 1
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call-{self.call_index}",
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

    result = asyncio.run(AgentEngine(FakeGateway(), skills=skills).run("Prepare the report."))

    assert result == "Done."
    assert (workspace / "reports" / "summary.txt").read_text(encoding="utf-8") == (
        "The project status is ready."
    )


def test_file_tools_search_names_and_empty_list_dir_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    nested.mkdir(parents=True)
    (workspace / "notes.txt").write_text("notes", encoding="utf-8")
    (nested / "meeting-notes.md").write_text("meeting", encoding="utf-8")
    (workspace / "memo.txt").write_text("contains notes in its body", encoding="utf-8")
    monkeypatch.chdir(workspace)

    assert list_dir("") == list_dir(".")
    assert search_files("NOTES") == [
        "memo.txt",
        "nested/meeting-notes.md",
        "notes.txt",
    ]


def test_file_tools_keep_relative_paths_inside_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    with pytest.raises(ValueError, match="inside the current workspace"):
        read_file("../outside.txt")


def test_file_tools_expand_home_paths_but_block_global_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    desktop = home / "Desktop"
    desktop.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    (desktop / "notes.txt").write_text("desktop note", encoding="utf-8")

    assert read_file("~/Desktop/notes.txt") == "desktop note"
    with pytest.raises(PermissionError, match="protected"):
        read_file("~/.afsha/config.json")


def test_file_tools_block_sensitive_posix_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name == "nt":
        pytest.skip("POSIX sensitive path checks apply on Unix.")
    monkeypatch.chdir(tmp_path)
    protected_paths = [
        "/etc/passwd",
        "/usr/bin/python",
        str(Path.home() / ".ssh" / "id_rsa"),
        str(Path.home() / ".afsha" / "config.json"),
    ]

    for path in protected_paths:
        with pytest.raises(PermissionError, match="protected"):
            read_file(path)


def test_windows_system_and_credential_paths_are_blocked() -> None:
    for path in (
        r"C:\Windows\System32\config\SAM",
        r"C:\Program Files\Example\settings.ini",
        r"D:\Users\Alice\.ssh\id_ed25519",
        r"C:\Users\Alice\.afsha\config.json",
    ):
        assert _is_protected_windows_path(path)
    assert not _is_protected_windows_path(r"E:\Users\Alice\Desktop\note.txt")


def test_language_mirroring_is_in_engine_and_each_swarm_role() -> None:
    instruction = (
        "Always reply naturally in the exact language and tone the user uses "
        "(e.g., if the user writes in Hinglish, Hindi, or English, respond "
        "in that same language)."
    )

    assert instruction in DEFAULT_SYSTEM_PROMPT
    assert "Use only filesystem drives and desktop capabilities available through this runtime" in (
        DEFAULT_SYSTEM_PROMPT
    )
    assert "When the user specifies a folder to create, an app to open, or a drive to inspect" in (
        DEFAULT_SYSTEM_PROMPT
    )
    assert "reply strictly in clean, natural Roman Hinglish" in DEFAULT_SYSTEM_PROMPT
    assert "never use Devanagari unless the user uses Devanagari" in DEFAULT_SYSTEM_PROMPT
    assert "open_app_or_file with its HTTP(S) URL" in DEFAULT_SYSTEM_PROMPT
    assert "Do not use headless browser_navigate for visible" in DEFAULT_SYSTEM_PROMPT
    assert all(instruction in prompt for prompt in ROLE_PROMPTS.values())
    assert "only when the user directly requests" in DEFAULT_SYSTEM_PROMPT
    assert all(
        "only when the user directly requests" in prompt
        for prompt in ROLE_PROMPTS.values()
    )


def test_run_shell_blocks_destructive_commands() -> None:
    with pytest.raises(ValueError, match="blocked"):
        run_shell("rm -rf important")
    with pytest.raises(ValueError, match="operators"):
        run_shell("echo safe; rm -rf important")
    with pytest.raises(ValueError, match="blocked"):
        run_shell("python -c 'print(1)'")
    with pytest.raises(ValueError, match="Git subcommand"):
        run_shell("git push")


def test_run_shell_accepts_command_argument_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run(arguments, **kwargs):
        captured["arguments"] = arguments
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr("skills.base_tools.subprocess.run", fake_run)

    result = run_shell(["pytest", "-q"])

    assert captured["arguments"] == ["pytest", "-q"]
    assert captured.get("shell", False) is False
    assert result["stdout"] == "ok"

    schema_registry = SkillRegistry()
    schema_registry.register(run_shell)
    command_schema = schema_registry.tool_schemas()[0]["function"]["parameters"][
        "properties"
    ]["command"]
    assert command_schema["anyOf"] == [
        {"type": "string"},
        {"type": "array", "items": {"type": "string"}},
    ]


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


def test_engine_retries_groq_tool_use_failed_once_with_format_guidance() -> None:
    http_error = type(
        "BadRequest",
        (Exception,),
        {
            "status_code": 400,
            "response": SimpleNamespace(
                status_code=400,
                text='{"error":{"code":"tool_use_failed","message":"bad arguments"}}',
            ),
        },
    )("Bad Request")
    provider_error = GatewayError(
        "groq",
        [("https://api.groq.com/openai/v1", http_error)],
    )
    assert provider_error.tool_use_failed

    class FakeGateway:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                raise provider_error
            assert "valid JSON object" in messages[-1]["content"]
            return {"choices": [{"message": {"role": "assistant", "content": "Recovered."}}]}

    gateway = FakeGateway()

    assert asyncio.run(
        AgentEngine(gateway, skills=SkillRegistry()).run("Run the requested tool.")
    ) == "Recovered."
    assert gateway.calls == 2


def test_groq_gateway_retries_tool_use_failed_with_registered_tools_once() -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        400,
        json={"error": {"code": "tool_use_failed", "message": "unknown tool"}},
        request=request,
    )
    error = httpx.HTTPStatusError("Bad Request", request=request, response=response)
    calls: list[dict[str, object]] = []

    class FakeClient:
        class Completions:
            async def create(self, **kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    raise error
                return {"choices": [{"message": {"role": "assistant", "content": "Recovered."}}]}

        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self.Completions())

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search files.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    gateway = LLMGateway(provider="groq", model="test-model", client=FakeClient())

    result = asyncio.run(
        gateway.complete([{"role": "user", "content": "Find notes."}], tools=tools)
    )

    assert result.content == "Recovered."
    assert len(calls) == 2
    assert calls[1]["tools"] == tools
    assert "search_files" in calls[1]["messages"][-1]["content"]


def test_engine_does_not_repeat_gateway_tool_use_retry() -> None:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        400,
        json={"error": {"code": "tool_use_failed", "message": "unknown tool"}},
        request=request,
    )
    error = httpx.HTTPStatusError("Bad Request", request=request, response=response)
    calls = 0

    class FakeClient:
        class Completions:
            async def create(self, **kwargs):
                nonlocal calls
                calls += 1
                raise error

        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self.Completions())

    skills = SkillRegistry()
    skills.register(lambda: "unused", name="available_tool")
    gateway = LLMGateway(provider="groq", model="test-model", client=FakeClient())

    with pytest.raises(RuntimeError, match="provider request failed"):
        asyncio.run(AgentEngine(gateway, skills=skills).run("Use a tool."))

    assert calls == 2


def test_engine_truncates_and_compacts_tool_outputs() -> None:
    skills = SkillRegistry()
    skills.register(lambda: "x" * 6_000, name="large_output")

    def tool_call(call_id: str) -> dict[str, object]:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": "large_output", "arguments": "{}"},
        }

    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [tool_call("call-1")],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [tool_call("call-2")],
                    }
                }
            ]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Finished."}}]},
    ]

    class FakeGateway:
        def __init__(self) -> None:
            self.requests = []

        async def complete(self, messages, tools=None):
            self.requests.append([dict(message) for message in messages])
            return responses.pop(0)

    gateway = FakeGateway()

    assert asyncio.run(AgentEngine(gateway, skills=skills).run("Collect the output.")) == "Finished."
    second_tool_output = next(
        message["content"]
        for message in gateway.requests[1]
        if message["role"] == "tool"
    )
    third_tool_outputs = [
        message["content"]
        for message in gateway.requests[2]
        if message["role"] == "tool"
    ]
    assert len(second_tool_output) == 3_000
    assert [len(content) for content in third_tool_outputs] == [200, 3_000]
    assert sum(map(len, third_tool_outputs)) <= 5_000


def test_engine_truncates_tool_error_outputs_too() -> None:
    skills = SkillRegistry()

    def fail() -> str:
        raise RuntimeError("failure " * 1_000)

    skills.register(fail)

    class FakeGateway:
        def __init__(self) -> None:
            self.responses = [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {"name": "fail", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ]
                },
                {"choices": [{"message": {"role": "assistant", "content": "Recovered."}}]},
            ]
            self.requests = []

        async def complete(self, messages, tools=None):
            self.requests.append([dict(message) for message in messages])
            return self.responses.pop(0)

    gateway = FakeGateway()

    assert asyncio.run(
        AgentEngine(gateway, skills=skills).run("Call the failing tool.")
    ) == "Recovered."
    tool_output = next(
        message["content"]
        for message in gateway.requests[1]
        if message["role"] == "tool"
    )
    assert len(tool_output) == 3_000


def test_engine_keeps_successful_parallel_results_when_a_tool_fails() -> None:
    skills = SkillRegistry()
    executions: list[str] = []
    warnings: list[tuple[str, str]] = []

    def web_search(query: str) -> str:
        executions.append(f"search:{query}")
        return "Found a useful source."

    def fetch_webpage(url: str) -> str:
        executions.append(f"fetch:{url}")
        request = httpx.Request("GET", url)
        response = httpx.Response(404, request=request)
        raise httpx.HTTPStatusError(
            "Page was not found",
            request=request,
            response=response,
        )

    def other_tool() -> str:
        executions.append("other")
        return "Other result."

    skills.register(web_search)
    skills.register(fetch_webpage)
    skills.register(other_tool)

    def call(call_id: str, name: str, arguments: dict[str, str]) -> dict[str, object]:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }

    class FakeGateway:
        def __init__(self) -> None:
            self.responses = [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    call("1", "web_search", {"query": "weather"}),
                                    call("2", "web_search", {"query": "  WEATHER  "}),
                                    call(
                                        "3",
                                        "fetch_webpage",
                                        {"url": "https://example.test/missing"},
                                    ),
                                    call("4", "other_tool", {}),
                                    call("5", "web_search", {"query": "another search"}),
                                    call(
                                        "6",
                                        "web_search",
                                        {"query": "  WEATHER  "},
                                    ),
                                ],
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "The search found a source; the page was unavailable.",
                            }
                        }
                    ]
                },
            ]
            self.requests = []

        async def complete(self, messages, tools=None):
            self.requests.append([dict(message) for message in messages])
            return self.responses.pop(0)

    gateway = FakeGateway()

    answer = asyncio.run(
        AgentEngine(gateway, skills=skills).run(
            "Search and inspect the source.",
            on_tool_error=lambda name, error: warnings.append((name, error)),
        )
    )

    assert answer == "The search found a source; the page was unavailable."
    assert executions == [
        "search:weather",
        "fetch:https://example.test/missing",
        "other",
    ]
    assert len(warnings) == 1
    assert warnings[0][0] == "fetch_webpage"
    tool_observations = [
        message["content"]
        for message in gateway.requests[1]
        if message["role"] == "tool"
    ]
    assert "Found a useful source." in tool_observations[0]
    assert tool_observations[1] == "Ignored duplicate tool call; reuse the earlier result."
    assert tool_observations[2].startswith("Tool error: HTTP 404")
    assert tool_observations[3] == "Other result."
    assert tool_observations[4].startswith("Ignored: this turn is limited to 3 tool calls.")
    assert tool_observations[5] == "Ignored duplicate tool call; reuse the earlier result."

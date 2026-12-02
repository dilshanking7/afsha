"""Provider-neutral asynchronous LLM routing and diagnostics."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from openai import AsyncOpenAI

from core.user_config import load_user_config, provider_api_key


@dataclass(frozen=True)
class CompletionResponse:
    """Normalized assistant completion plus the provider's original payload."""

    content: str | None
    tool_calls: list[dict[str, Any]]
    raw: Any


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None
    fast_model: str
    heavy_model: str
    local: bool = False
    fallback_base_urls: tuple[str, ...] = ()
    key_envs: tuple[str, ...] = ()


PROVIDERS: dict[str, Provider] = {
    "github": Provider(
        "https://models.github.ai/inference",
        "GITHUB_MODELS_TOKEN",
        "openai/gpt-4o-mini",
        "openai/gpt-4o",
        fallback_base_urls=("https://models.inference.ai.azure.com",),
        key_envs=("GITHUB_MODELS_TOKEN", "GITHUB_TOKEN"),
    ),
    "gemini": Provider(
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
    ),
    "groq": Provider(
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    ),
    "openrouter": Provider(
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "meta-llama/llama-3.3-70b-instruct:free",
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
    "ollama": Provider(
        "http://localhost:11434/v1",
        None,
        "qwen2.5:0.5b",
        "qwen2.5:1.5b",
        local=True,
    ),
    "custom": Provider(
        "http://localhost:11434/v1",
        "AFSHA_API_KEY",
        "gpt-4o-mini",
        "gpt-4o",
        local=True,
    ),
}


class GatewayError(RuntimeError):
    """An LLM provider failure with endpoint and underlying response details."""

    def __init__(
        self,
        provider: str,
        failures: list[tuple[str, Exception]],
        tool_retry_attempted: bool = False,
    ) -> None:
        self.provider = provider
        self.failures = failures
        self.tool_use_failed = any(_is_tool_use_failed(error) for _, error in failures)
        self.tool_retry_attempted = tool_retry_attempted
        details = "; ".join(
            _format_request_failure(url, error) for url, error in failures
        )
        super().__init__(f"{provider} request failed: {details}")


class ModelRouter:
    """Choose a fast model for simple prompts and a stronger one for coding."""

    _COMPLEX_TASK = re.compile(
        r"\b(architect|architecture|bug|code|coding|debug|implement|refactor|test suite|"
        r"write (?:a )?(?:function|class|program|test)|review)\b",
        re.IGNORECASE,
    )

    def __init__(self, fast_model: str | None = None, heavy_model: str | None = None) -> None:
        self.fast_model = fast_model
        self.heavy_model = heavy_model

    def configure(self, provider: str) -> None:
        defaults = PROVIDERS[provider]
        self.fast_model = os.getenv("AFSHA_FAST_MODEL", defaults.fast_model)
        self.heavy_model = os.getenv("AFSHA_HEAVY_MODEL", defaults.heavy_model)

    def route(self, prompt: str) -> str:
        """Return the model best suited to a prompt's likely complexity."""
        fast = self.fast_model or os.getenv("AFSHA_FAST_MODEL", PROVIDERS["openrouter"].fast_model)
        heavy = self.heavy_model or os.getenv("AFSHA_HEAVY_MODEL", PROVIDERS["openrouter"].heavy_model)
        return heavy if self._COMPLEX_TASK.search(prompt) else fast


class LLMGateway:
    """OpenAI-compatible client for hosted providers and local Ollama."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        router: ModelRouter | None = None,
        provider: str | None = None,
        base_url: str | None = None,
    ) -> None:
        user_config = load_user_config()
        self.provider = self._select_provider(provider)
        provider_config = PROVIDERS[self.provider]
        key_names = provider_config.key_envs or (
            (provider_config.key_env,) if provider_config.key_env else ()
        )
        environment_key = next(
            (os.getenv(name) for name in key_names if os.getenv(name)),
            None,
        )
        self.api_key = (
            api_key
            or environment_key
            or provider_api_key(self.provider, user_config)
        )
        if client is None and not self.api_key and not provider_config.local:
            names = " or ".join(key_names) or "an API key"
            raise RuntimeError(f"Set {names} or provide an API key to use {self.provider}.")
        self.base_url = (
            base_url
            or os.getenv("AFSHA_BASE_URL")
            or (
                user_config.get("custom_base_url")
                if self.provider == "custom"
                else None
            )
            or provider_config.base_url
        )
        self._fallback_urls = (
            provider_config.fallback_base_urls
            if self.provider == "github" and base_url is None and not os.getenv("AFSHA_BASE_URL")
            else ()
        )
        self._injected_client = client is not None
        self._last_http_response: dict[str, Any] | None = None
        self._debug_callback: Callable[[str], None] | None = None
        self._available_models: tuple[str, ...] | None = None
        self.client = client or self._new_client(self.base_url)
        configured_model = (
            user_config.get("model")
            if user_config.get("provider") == self.provider
            else None
        )
        self.model = model or os.getenv("AFSHA_MODEL") or configured_model
        self.router = router or ModelRouter()
        if router is None or self.router.fast_model is None or self.router.heavy_model is None:
            self.router.configure(self.provider)

    @staticmethod
    def _select_provider(provider: str | None) -> str:
        user_config = load_user_config()
        selected = (
            provider
            or os.getenv("AFSHA_PROVIDER")
            or user_config.get("provider")
            or ""
        )
        selected = selected.strip().lower()
        if selected == "github_models":
            selected = "github"
        if selected:
            if selected not in PROVIDERS:
                supported = ", ".join(PROVIDERS)
                raise ValueError(f"Unknown provider {selected!r}. Choose from: {supported}.")
            return selected
        for name in ("groq", "gemini", "openrouter"):
            config = PROVIDERS[name]
            key_names = config.key_envs or ((config.key_env,) if config.key_env else ())
            if any(os.getenv(key_name) for key_name in key_names):
                return name
        return "ollama"

    @staticmethod
    def _headers() -> dict[str, str]:
        headers = {"X-Title": os.getenv("AFSHA_APP_NAME", "Afsha")}
        if os.getenv("AFSHA_SITE_URL"):
            headers["HTTP-Referer"] = os.environ["AFSHA_SITE_URL"]
        return headers

    def _new_client(self, endpoint: str) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self.api_key or "ollama",
            base_url=endpoint,
            default_headers=self._headers() if self.provider == "openrouter" else None,
            http_client=httpx.AsyncClient(
                event_hooks={"response": [self._capture_http_response]}
            ),
        )

    async def _capture_http_response(self, response: httpx.Response) -> None:
        await response.aread()
        self._last_http_response = {
            "status_code": response.status_code,
            "url": str(response.url),
            "body": response.text,
        }

    def set_debug_callback(self, callback: Callable[[str], None] | None) -> None:
        """Enable or disable request diagnostics without changing API responses."""
        self._debug_callback = callback

    def _emit_debug(
        self,
        endpoint: str,
        model: str,
        response: CompletionResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        if self._debug_callback is None:
            return
        raw_response: Any = self._last_http_response
        if raw_response is None and response is not None:
            raw_response = _json_compatible(response.raw)
        if raw_response is None and error is not None:
            raw_response = str(error)
        if isinstance(raw_response, Mapping) and "body" in raw_response:
            rendered = (
                f"HTTP {raw_response['status_code']} {raw_response['url']}\n"
                f"{raw_response['body']}"
            )
        elif raw_response is not None:
            rendered = json.dumps(
                raw_response,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        else:
            rendered = "<no HTTP response captured>"
        self._debug_callback(
            f"API endpoint: {endpoint}\n"
            f"Model: {model}\n"
            f"Raw HTTP response:\n{rendered}"
        )

    def select_model(self, prompt: str) -> str:
        """Return the explicit model override or the selected route."""
        return self.model or self.router.route(prompt)

    async def list_models(self, timeout: float = 2.0) -> list[str]:
        """Fetch available model IDs from the active provider's models endpoint."""
        try:
            response = await asyncio.wait_for(
                self.client.models.list(),
                timeout=timeout,
            )
        except Exception as error:
            raise GatewayError(self.provider, [(self.base_url, error)]) from error
        data = getattr(response, "data", None)
        if data is None and isinstance(response, Mapping):
            data = response.get("data")
        if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
            raise TypeError("Provider models response must contain a data list.")
        model_ids: list[str] = []
        for item in data:
            model_id = item.get("id") if isinstance(item, Mapping) else getattr(item, "id", None)
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("Provider models response contains an item without an ID.")
            model_ids.append(model_id)
        self._available_models = tuple(sorted(model_ids))
        return list(self._available_models)

    async def resolve_model(self, prompt: str) -> str:
        """Prefer a model returned by the account's live catalog, else use defaults."""
        fallback_model = self.select_model(prompt)
        if self.model or self.provider not in {"groq", "gemini", "openrouter", "custom"}:
            return fallback_model
        if self._available_models is None:
            try:
                await self.list_models(timeout=2.0)
            except (GatewayError, TypeError, ValueError):
                self._available_models = ()
        selected = self._select_available_model(prompt)
        return selected or fallback_model

    def _select_available_model(self, prompt: str) -> str | None:
        available = set(self._available_models or ())
        if not available:
            return None
        configured = self.select_model(prompt)
        if configured in available:
            return configured
        if self.provider == "custom":
            return sorted(available)[0]
        is_complex = (
            self.router.heavy_model != self.router.fast_model
            and configured == self.router.heavy_model
        )
        if self.provider == "groq":
            fast_priority = (
                "openai/gpt-oss-20b",
                "qwen/qwen3-32b",
                "openai/gpt-oss-120b",
            )
            heavy_priority = (
                "openai/gpt-oss-120b",
                "qwen/qwen3-32b",
                "openai/gpt-oss-20b",
            )
            priorities = heavy_priority if is_complex else fast_priority
            for model_id in priorities:
                if model_id in available:
                    return model_id
            llama_models = sorted(model_id for model_id in available if "llama" in model_id.lower())
            return llama_models[0] if llama_models else None
        if self.provider == "gemini":
            if "gemini-2.5-flash" in available:
                return "gemini-2.5-flash"
            gemini_models = sorted(
                model_id for model_id in available if model_id.lower().startswith("gemini-")
            )
            return gemini_models[0] if gemini_models else None
        if self.provider == "openrouter":
            free_models = sorted(model_id for model_id in available if model_id.endswith(":free"))
            if configured in free_models:
                return configured
            return free_models[0] if free_models else None
        return None

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> CompletionResponse:
        """Request a completion and normalize its assistant message."""
        prompt = "\n".join(
            str(message.get("content", ""))
            for message in reversed(messages)
            if message.get("role") == "user"
        )
        selected_model = model or await self.resolve_model(prompt)
        request: dict[str, Any] = {
            "model": selected_model,
            "messages": list(messages),
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        attempts = [(self.base_url, self.client)]
        if not self._injected_client:
            attempts.extend(
                (endpoint, self._new_client(endpoint))
                for endpoint in self._fallback_urls
            )
        failures: list[tuple[str, Exception]] = []
        tool_retry_attempted = False
        for index, (endpoint, client) in enumerate(attempts):
            request["model"] = _model_for_endpoint(selected_model, endpoint)
            self._last_http_response = None
            try:
                raw_result = await client.chat.completions.create(**request)
                result = normalize_completion_response(raw_result)
                if index:
                    self.base_url = endpoint
                    self.client = client
                    self._fallback_urls = tuple(
                        url for url, _ in attempts[index + 1 :]
                    )
                self._emit_debug(endpoint, request["model"], response=result)
                return result
            except Exception as error:
                self._emit_debug(endpoint, request["model"], error=error)
                failures.append((endpoint, error))
                if (
                    self.provider == "groq"
                    and not tool_retry_attempted
                    and _is_tool_use_failed(error)
                ):
                    tool_retry_attempted = True
                    registered_tool_names = [
                        function["name"]
                        for tool in tools or []
                        if isinstance(tool, Mapping)
                        and isinstance((function := tool.get("function")), Mapping)
                        and isinstance(function.get("name"), str)
                    ]
                    retry_request = dict(request)
                    retry_request["messages"] = [
                        *request["messages"],
                        {
                            "role": "user",
                            "content": (
                                "The previous request attempted to call an unregistered tool. "
                                "Registered tool names (exact): "
                                f"{json.dumps(registered_tool_names)}. Retry the original task "
                                "using only these tools and their supplied schemas. If none "
                                "applies, answer without calling a tool."
                            ),
                        },
                    ]
                    try:
                        raw_result = await client.chat.completions.create(**retry_request)
                        result = normalize_completion_response(raw_result)
                    except Exception as retry_error:
                        self._emit_debug(endpoint, request["model"], error=retry_error)
                        failures.append((endpoint, retry_error))
                        if index + 1 >= len(attempts) or not _should_fail_over(retry_error):
                            break
                    else:
                        if index:
                            self.base_url = endpoint
                            self.client = client
                            self._fallback_urls = tuple(
                                url for url, _ in attempts[index + 1 :]
                            )
                        self._emit_debug(endpoint, request["model"], response=result)
                        return result
                if index + 1 >= len(attempts) or not _should_fail_over(error):
                    break
        raise GatewayError(
            self.provider,
            failures,
            tool_retry_attempted=tool_retry_attempted,
        ) from failures[-1][1]


def _as_mapping(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            if value.lstrip().startswith(("{", "[")):
                raise ValueError(f"{label} contains malformed JSON: {error}") from error
            return {"content": value}
        if isinstance(decoded, str):
            return {"content": decoded}
        if not isinstance(decoded, Mapping):
            raise TypeError(f"{label} JSON must contain an object.")
        return dict(decoded)
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
        except TypeError:
            dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, Mapping):
        return dict(attributes)
    fields = (
        "choices", "message", "role", "content", "tool_calls", "id", "type",
        "function", "arguments",
    )
    extracted = {
        field: getattr(value, field)
        for field in fields
        if hasattr(value, field)
    }
    if extracted:
        return extracted
    raise TypeError(f"{label} must be an SDK object, mapping, or JSON string.")


def normalize_completion_response(response: Any) -> CompletionResponse:
    """Extract assistant content and tool calls from SDK, mapping, or JSON payloads."""
    if isinstance(response, CompletionResponse):
        return response
    payload = _as_mapping(response, "LLM completion response")
    if "error" in payload and "choices" not in payload:
        raise RuntimeError(f"LLM provider returned an error: {payload['error']}")
    choices = payload.get("choices")
    if choices is not None:
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or not choices
        ):
            raise ValueError("LLM completion response has no choices.")
        choice = _as_mapping(choices[0], "LLM completion choice")
        if "message" not in choice:
            raise ValueError("LLM completion choice has no assistant message.")
        message = _as_mapping(choice["message"], "LLM assistant message")
    elif "message" in payload and not any(
        key in payload for key in ("role", "content", "tool_calls")
    ):
        message = _as_mapping(payload["message"], "LLM assistant message")
    else:
        message = payload

    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise TypeError("Assistant message content must be a string or None.")

    raw_tool_calls = message.get("tool_calls") or []
    if not isinstance(raw_tool_calls, Sequence) or isinstance(raw_tool_calls, (str, bytes)):
        raise TypeError("Assistant tool_calls must be a list.")
    tool_calls: list[dict[str, Any]] = []
    for raw_call in raw_tool_calls:
        tool_call = _as_mapping(raw_call, "Assistant tool call")
        function = _as_mapping(tool_call.get("function"), "Assistant tool function")
        call_id = tool_call.get("id")
        name = function.get("name")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Assistant tool call is missing its id.")
        if not isinstance(name, str) or not name:
            raise ValueError("Assistant tool function is missing its name.")
        arguments = function.get("arguments", "{}")
        if arguments is None:
            arguments = "{}"
        elif isinstance(arguments, Mapping):
            arguments = json.dumps(arguments, ensure_ascii=False)
        elif not isinstance(arguments, str):
            raise TypeError("Assistant tool arguments must be a JSON string or object.")
        tool_calls.append(
            {
                **tool_call,
                "id": call_id,
                "function": {**function, "arguments": arguments},
            }
        )
    return CompletionResponse(content=content, tool_calls=tool_calls, raw=response)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _json_compatible(model_dump(exclude_none=False))
        except TypeError:
            return _json_compatible(model_dump())
    return str(value)


def _model_for_endpoint(model: str, endpoint: str) -> str:
    if endpoint.rstrip("/") == "https://models.inference.ai.azure.com":
        return model.removeprefix("openai/")
    return model


def _status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _is_tool_use_failed(error: Exception) -> bool:
    if _status_code(error) != 400:
        return False
    response = getattr(error, "response", None)
    body = getattr(response, "text", None) or getattr(error, "body", None)
    return "tool_use_failed" in f"{body or ''} {error}".lower()


def _should_fail_over(error: Exception) -> bool:
    status = _status_code(error)
    return status is None or status == 404 or status >= 500


def _format_request_failure(endpoint: str, error: Exception) -> str:
    request = getattr(error, "request", None)
    response = getattr(error, "response", None)
    request = request or getattr(response, "request", None)
    url = str(getattr(request, "url", endpoint))
    status = _status_code(error)
    body = getattr(response, "text", None)
    detail = str(body).strip() if body else str(error).strip()
    cause = error.__cause__
    if cause and str(cause).strip() and str(cause).strip() not in detail:
        detail = f"{detail} ({type(cause).__name__}: {cause})"
    prefix = f"HTTP {status} " if status is not None else f"{type(error).__name__} "
    return f"{prefix}at {url}: {detail or type(error).__name__}"


async def diagnose_providers(timeout: float = 4.0) -> list[dict[str, Any]]:
    """Probe configured provider endpoints without exposing credential values."""
    user_config = load_user_config()
    diagnostics: list[dict[str, Any]] = []
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
    ) as client:
        for name, config in PROVIDERS.items():
            key_names = config.key_envs or ((config.key_env,) if config.key_env else ())
            available_key = next(
                (os.getenv(key_name) for key_name in key_names if os.getenv(key_name)),
                None,
            ) or provider_api_key(name, user_config)
            endpoints = (config.base_url, *config.fallback_base_urls)
            checks: list[str] = []
            reachable = False
            for endpoint in endpoints:
                headers = (
                    {"Authorization": f"Bearer {available_key}"}
                    if available_key
                    else {}
                )
                try:
                    response = await client.get(endpoint, headers=headers)
                    checks.append(f"{endpoint}: HTTP {response.status_code}")
                    reachable = True
                    if response.status_code < 500:
                        break
                except httpx.HTTPError as error:
                    checks.append(f"{endpoint}: {type(error).__name__}: {error}")
            diagnostics.append(
                {
                    "provider": name,
                    "key_env": ", ".join(key_names) if key_names else None,
                    "credential_available": bool(available_key),
                    "endpoint": " | ".join(checks),
                    "endpoint_status": "reachable" if reachable else "unreachable",
                }
            )
    return diagnostics

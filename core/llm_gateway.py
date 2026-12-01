"""Provider-neutral asynchronous LLM routing and diagnostics."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI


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
        "gpt-4o-mini",
        "gpt-4o",
        fallback_base_urls=("https://models.inference.ai.azure.com",),
        key_envs=("GITHUB_MODELS_TOKEN", "GITHUB_TOKEN"),
    ),
    "gemini": Provider(
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "gemini-2.0-flash-lite",
        "gemini-2.5-pro",
    ),
    "groq": Provider(
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
    ),
    "openrouter": Provider(
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "openrouter/free",
        "anthropic/claude-sonnet-4",
    ),
    "ollama": Provider(
        "http://localhost:11434/v1",
        None,
        "qwen2.5:3b",
        "qwen2.5-coder:7b",
        local=True,
    ),
}


class GatewayError(RuntimeError):
    """An LLM provider failure with endpoint and underlying response details."""

    def __init__(
        self,
        provider: str,
        failures: list[tuple[str, Exception]],
    ) -> None:
        self.provider = provider
        self.failures = failures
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
        self.provider = self._select_provider(provider)
        provider_config = PROVIDERS[self.provider]
        key_names = provider_config.key_envs or (
            (provider_config.key_env,) if provider_config.key_env else ()
        )
        self.api_key = api_key or next(
            (os.getenv(name) for name in key_names if os.getenv(name)),
            None,
        )
        if client is None and not self.api_key and not provider_config.local:
            names = " or ".join(key_names) or "an API key"
            raise RuntimeError(f"Set {names} or provide an API key to use {self.provider}.")
        self.base_url = (
            base_url
            or os.getenv("AFSHA_BASE_URL")
            or provider_config.base_url
        )
        self._fallback_urls = (
            provider_config.fallback_base_urls
            if self.provider == "github" and base_url is None and not os.getenv("AFSHA_BASE_URL")
            else ()
        )
        self._injected_client = client is not None
        self.client = client or self._new_client(self.base_url)
        self.model = model or os.getenv("AFSHA_MODEL")
        self.router = router or ModelRouter()
        if router is None or self.router.fast_model is None or self.router.heavy_model is None:
            self.router.configure(self.provider)

    @staticmethod
    def _select_provider(provider: str | None) -> str:
        selected = (provider or os.getenv("AFSHA_PROVIDER") or "").strip().lower()
        if selected == "github_models":
            selected = "github"
        if selected:
            if selected not in PROVIDERS:
                supported = ", ".join(PROVIDERS)
                raise ValueError(f"Unknown provider {selected!r}. Choose from: {supported}.")
            return selected
        for name, config in PROVIDERS.items():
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
        )

    def select_model(self, prompt: str) -> str:
        """Return the explicit model override or the selected route."""
        return self.model or self.router.route(prompt)

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> Any:
        """Request a chat completion and surface actionable provider diagnostics."""
        prompt = "\n".join(
            str(message.get("content", ""))
            for message in reversed(messages)
            if message.get("role") == "user"
        )
        request: dict[str, Any] = {
            "model": model or self.select_model(prompt),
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
        for index, (endpoint, client) in enumerate(attempts):
            try:
                result = await client.chat.completions.create(**request)
                if index:
                    self.base_url = endpoint
                    self.client = client
                    self._fallback_urls = tuple(
                        url for url, _ in attempts[index + 1 :]
                    )
                return result
            except Exception as error:
                failures.append((endpoint, error))
                if index + 1 >= len(attempts) or not _should_fail_over(error):
                    break
        raise GatewayError(self.provider, failures) from failures[-1][1]


def _status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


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
            )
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

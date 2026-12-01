"""Provider-neutral asynchronous LLM routing."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None
    fast_model: str
    heavy_model: str
    local: bool = False


PROVIDERS: dict[str, Provider] = {
    "github": Provider(
        "https://models.inference.ai.azure.com",
        "GITHUB_TOKEN",
        "gpt-4o-mini",
        "gpt-4o",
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
        key = api_key or (
            os.getenv(provider_config.key_env) if provider_config.key_env else None
        )
        if client is None and not key and not provider_config.local:
            raise RuntimeError(
                f"Set {provider_config.key_env} or provide an API key to use {self.provider}."
            )
        self.client = client or AsyncOpenAI(
            api_key=key or "ollama",
            base_url=base_url or os.getenv("AFSHA_BASE_URL") or provider_config.base_url,
            default_headers=self._headers() if self.provider == "openrouter" else None,
        )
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
            if config.key_env and os.getenv(config.key_env):
                return name
        return "ollama"

    @staticmethod
    def _headers() -> dict[str, str]:
        headers = {"X-Title": os.getenv("AFSHA_APP_NAME", "Afsha")}
        if os.getenv("AFSHA_SITE_URL"):
            headers["HTTP-Referer"] = os.environ["AFSHA_SITE_URL"]
        return headers

    def select_model(self, prompt: str) -> str:
        """Return the explicit model override or the selected route."""
        return self.model or self.router.route(prompt)

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> Any:
        """Request a chat completion, optionally including OpenAI function tools."""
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
        return await self.client.chat.completions.create(**request)

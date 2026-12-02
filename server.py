"""Loopback-only FastAPI dashboard and developer API."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from collections.abc import AsyncGenerator
from typing import Any
from uuid import UUID, uuid4

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, SecretStr

from core.engine import AgentEngine
from core.llm_gateway import GatewayError, LLMGateway, PROVIDERS
from core.memory import MemoryStore
from core.skill_registry import load_skills, registry
from core.swarm import AgentSwarm, should_auto_swarm
from skills.browser_agent import browser_session

WEB_ROOT = Path(__file__).resolve().parent / "web"
MAX_SESSIONS = 128
MAX_HISTORY_MESSAGES = 20

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    yield
    await browser_session.close()


app = FastAPI(
    title="Afsha Developer API",
    version="0.3.0",
    lifespan=lifespan,
)
_sessions: dict[str, list[dict[str, str]]] = {}
_session_locks: dict[str, asyncio.Lock] = {}
load_skills()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    session_id: UUID | None = None
    provider: str = "auto"
    model: str | None = Field(default=None, max_length=200)
    api_key: SecretStr | None = None


@app.get("/")
async def dashboard() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api/skills")
async def list_skills() -> list[dict[str, Any]]:
    return [
        {
            "name": skill.name,
            "description": skill.description,
            "parameters": skill.parameters,
        }
        for skill in registry
    ]


@app.get("/api/providers")
async def list_providers() -> dict[str, Any]:
    return {
        "default": LLMGateway._select_provider(None),
        "providers": list(PROVIDERS),
    }


@app.get("/api/browser/latest")
async def browser_latest() -> dict[str, Any]:
    """Return current browser status and a URL for its latest screenshot."""
    return await browser_session.status()


@app.get("/api/browser/screenshot")
async def browser_screenshot() -> FileResponse:
    if not browser_session.screenshot_path.is_file():
        raise HTTPException(status_code=404, detail="No browser screenshot is available.")
    return FileResponse(
        browser_session.screenshot_path,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    prompt = request.message.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="Message cannot be blank.")
    session_id = str(request.session_id or uuid4())
    if session_id not in _sessions and len(_sessions) >= MAX_SESSIONS:
        oldest = next(iter(_sessions))
        _sessions.pop(oldest, None)
        _session_locks.pop(oldest, None)
    try:
        memory_store = MemoryStore()
        history = _sessions.get(session_id)
        if history is None:
            history = []
            _sessions[session_id] = history
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Persistent conversation memory unavailable: {error}",
        ) from error
    lock = _session_locks.setdefault(session_id, asyncio.Lock())
    provider = (
        LLMGateway._select_provider(None)
        if request.provider == "auto"
        else request.provider
    )
    api_key = request.api_key.get_secret_value() if request.api_key else None
    if api_key and request.provider == "auto" and provider == "ollama":
        raise HTTPException(
            status_code=400,
            detail="Select a hosted provider before supplying a BYOK API key.",
        )
    try:
        gateway = LLMGateway(
            provider=provider,
            model=request.model,
            api_key=api_key,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    tools_called: list[str] = []

    def report_tool(name: str, _: dict[str, Any]) -> None:
        tools_called.append(name)

    async with lock:
        try:
            history[:] = memory_store.recent_conversation(limit=12)
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(
                status_code=500,
                detail=f"Persistent conversation memory unavailable: {error}",
            ) from error
        await browser_session.set_active(True)
        try:
            if should_auto_swarm(prompt):
                answer = await AgentSwarm(gateway).run(
                    prompt,
                    history=history,
                    on_tool_call=report_tool,
                )
            else:
                answer = await AgentEngine(gateway).run(
                    prompt,
                    history=history,
                    on_tool_call=report_tool,
                )
        except (GatewayError, RuntimeError) as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        finally:
            try:
                await gateway.client.close()
            finally:
                await browser_session.set_active(False)
        try:
            memory_store.archive_exchange(prompt, answer)
        except (OSError, sqlite3.Error, ValueError) as error:
            raise HTTPException(
                status_code=500,
                detail=f"Could not archive this conversation: {error}",
            ) from error
        history.extend(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        )
        del history[:-MAX_HISTORY_MESSAGES]
    return {
        "session_id": session_id,
        "answer": answer,
        "tools_called": tools_called,
    }


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()

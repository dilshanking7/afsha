from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest
import httpx

from core.memory import MemoryStore
from core.skill_registry import SkillRegistry, load_skills, registry
from skills.git_pro import _require_write_authorization, git_rollback, git_smart_commit
from skills.mcp_bridge import MCPBridge, _HTTPTransport, _validate_mcp_url
from skills import web_research
from skills.web_research import _extract_text, _validate_public_url


def test_memory_persists_and_filters_records(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.save("The API uses a modular gateway.", "architecture")
    store.save("Prefer short answers.", "preference")

    recalled = MemoryStore(tmp_path / "memory.sqlite3").recall(
        query="modular",
        category="architecture",
    )

    assert len(recalled) == 1
    assert recalled[0]["content"] == "The API uses a modular gateway."
    assert recalled[0]["category"] == "architecture"


def test_conversation_archive_persists_redacts_searches_and_forgets(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.archive_exchange(
        "Open Chrome with api_key=private-value",
        "Chrome was opened.",
    )
    store.archive_exchange("Create the browser project folder.", "Folder created.")

    reopened = MemoryStore(tmp_path / "memory.sqlite3")
    recent = reopened.recent_conversation(limit=1)
    matches = reopened.search_conversation_history("Chrome browser")

    assert recent == [
        {"role": "user", "content": "Create the browser project folder."},
        {"role": "assistant", "content": "Folder created."},
    ]
    assert len(matches) == 2
    assert matches[-1]["user_message"] == "Open Chrome with [REDACTED]"
    assert "private-value" not in str(matches)
    assert reopened.forget_conversation_history("Chrome") == 1
    assert len(reopened.search_conversation_history()) == 1
    assert reopened.forget_conversation_history() == 1
    assert reopened.search_conversation_history() == []


def test_conversation_archive_prunes_oldest_exchanges(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")

    for index in range(501):
        store.archive_exchange(f"Request archive{index:04}", f"Response {index}")

    assert store.search_conversation_history("archive0000") == []
    assert len(store.search_conversation_history("archive0001")) == 1
    assert len(store.search_conversation_history("archive0500")) == 1


def test_phase_two_skills_are_discovered() -> None:
    load_skills()

    assert {
        "save_memory",
        "recall_memory",
        "search_history",
        "web_search",
        "fetch_webpage",
        "git_status_diff",
        "git_smart_commit",
        "git_rollback",
    }.issubset(registry.names())


def test_memory_rejects_empty_content_and_unbounded_limits(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.sqlite3")

    with pytest.raises(ValueError, match="cannot be empty"):
        store.save(" ")
    with pytest.raises(ValueError, match="between 1 and 50"):
        store.recall(limit=100)


def test_web_url_validation_blocks_local_network() -> None:
    for validator in (_validate_public_url, _validate_mcp_url):
        with pytest.raises(ValueError, match="public|private|HTTPS|http"):
            validator("http://127.0.0.1:8000/admin")


def test_page_extraction_removes_script_and_collapses_layout() -> None:
    text = _extract_text(
        "<html><body><h1>Title</h1><p>Hello <b>world</b></p>"
        "<script>secret()</script></body></html>",
        "text/html",
    )

    assert text == "Title\nHello world"
    assert "secret" not in text


def test_page_extraction_truncates_clean_text_to_2500_characters() -> None:
    assert len(_extract_text("x" * 4_000, "text/plain")) == 2_500


def test_web_search_defaults_to_three_results(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDDGS:
        def __init__(self, timeout: float) -> None:
            pass

        def text(self, query: str, max_results: int) -> list[dict[str, str]]:
            assert max_results == 3
            return []

    monkeypatch.setattr(web_research, "DDGS", FakeDDGS)

    assert web_research.web_search("short query") == []


def test_web_search_normalizes_free_search_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDDGS:
        def __init__(self, timeout: float) -> None:
            assert timeout > 0

        def text(self, query: str, max_results: int) -> list[dict[str, str]]:
            assert query == "latest docs"
            assert max_results == 2
            return [{"title": "Docs", "href": "https://example.test", "body": "Snippet"}]

    monkeypatch.setattr(web_research, "DDGS", FakeDDGS)

    assert web_research.web_search(" latest docs ", 2) == [
        {
            "title": "Docs",
            "url": "https://example.test",
            "snippet": "Snippet",
        }
    ]


def test_git_mutations_require_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFSHA_ALLOW_GIT_WRITE", raising=False)

    with pytest.raises(PermissionError, match="AFSHA_ALLOW_GIT_WRITE"):
        _require_write_authorization(confirmed=True)

    monkeypatch.setenv("AFSHA_ALLOW_GIT_WRITE", "1")
    with pytest.raises(PermissionError, match="confirm=true"):
        _require_write_authorization(confirmed=False)


def test_mcp_server_requires_explicit_trust(tmp_path: Path) -> None:
    config_path = tmp_path / "mcp_servers.json"
    config_path.write_text(
        json.dumps(
            {
                "servers": {
                    "untrusted": {
                        "enabled": True,
                        "trusted": False,
                        "transport": "stdio",
                        "command": "does-not-run",
                        "allowed_tools": ["example"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    bridge = MCPBridge(SkillRegistry(), config_path)

    with pytest.raises(PermissionError, match="marked trusted"):
        asyncio.run(bridge.load_config())


def test_mcp_http_stream_response_is_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "mcp-session-id": "session-1",
            },
            text='event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"tools":[]}}\n\n',
        )

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "skills.mcp_bridge.httpx.AsyncClient",
        lambda **kwargs: original_client(
            transport=httpx.MockTransport(handler),
            **kwargs,
        ),
    )
    transport = _HTTPTransport("https://mcp.example.test/mcp", {})

    async def verify() -> None:
        assert await transport.request("tools/list") == {"tools": []}
        assert transport.session_id == "session-1"
        await transport.close()

    asyncio.run(verify())


def test_mcp_stdio_tool_is_loaded_only_from_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_file = tmp_path / "server.py"
    server_file.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    message = json.loads(line)\n"
        "    method = message['method']\n"
        "    if method == 'notifications/initialized':\n"
        "        continue\n"
        "    if method == 'initialize':\n"
        "        result = {'protocolVersion': '2025-03-26', 'capabilities': {}, 'serverInfo': {'name': 'test', 'version': '1'}}\n"
        "    elif method == 'tools/list':\n"
        "        result = {'tools': [{'name': 'echo', 'description': 'Echo text', 'inputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}]}\n"
        "    elif method == 'tools/call':\n"
        "        result = {'content': [{'type': 'text', 'text': message['params']['arguments']['text']}]}\n"
        "    else:\n"
        "        result = {}\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result}), flush=True)\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "mcp_servers.json"
    config_path.write_text(
        json.dumps(
            {
                "servers": {
                    "demo": {
                        "enabled": True,
                        "trusted": True,
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(server_file)],
                        "cwd": str(tmp_path),
                        "allowed_tools": ["echo"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    skills = SkillRegistry()
    bridge = MCPBridge(skills, config_path)

    async def verify() -> None:
        assert await bridge.load_config() == ["mcp_demo_echo"]
        result = await skills.execute("mcp_demo_echo", {"text": "hello"})
        assert result["content"][0]["text"] == "hello"
        await bridge.close()

    asyncio.run(verify())
    assert "mcp_demo_echo" not in skills


def test_git_commit_and_rollback_preserve_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Afsha Test"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "afsha@example.invalid"],
        cwd=tmp_path,
        check=True,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AFSHA_ALLOW_GIT_WRITE", "1")
    (tmp_path / "note.txt").write_text("first\n", encoding="utf-8")

    first_commit = git_smart_commit(
        "Add note",
        branch_name="phase2-test",
        paths=["note.txt"],
        confirm=True,
    )
    (tmp_path / "note.txt").write_text("second\n", encoding="utf-8")
    subprocess.run(["git", "add", "note.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Update note"], cwd=tmp_path, check=True)
    second_commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert first_commit
    assert git_rollback(second_commit, confirm=True).startswith("Created revert")
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "first\n"

"""Explicitly configured MCP server connector for Afsha skills."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.skill_registry import SkillRegistry, registry

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_TIMEOUT_SECONDS = 20
MAX_MCP_LINE_BYTES = 2_000_000


class _StdioTransport:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        self.request_id = 0
        self.lock = asyncio.Lock()

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        async with self.lock:
            if self.process.returncode is not None or not self.process.stdin or not self.process.stdout:
                raise RuntimeError("MCP stdio server is not running.")
            self.request_id += 1
            request_id = self.request_id
            request = {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params or {},
            }
            self.process.stdin.write(
                json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n"
            )
            await asyncio.wait_for(self.process.stdin.drain(), MCP_TIMEOUT_SECONDS)
            while True:
                line = await asyncio.wait_for(
                    self.process.stdout.readline(),
                    MCP_TIMEOUT_SECONDS,
                )
                if not line:
                    raise RuntimeError("MCP stdio server closed its output stream.")
                if len(line) > MAX_MCP_LINE_BYTES:
                    raise RuntimeError("MCP server response exceeded the size limit.")
                message = json.loads(line)
                if message.get("id") != request_id:
                    continue
                if "error" in message:
                    raise RuntimeError(f"MCP {method} failed: {message['error']}")
                return message.get("result")

    async def notify(self, method: str) -> None:
        if self.process.returncode is not None or not self.process.stdin:
            raise RuntimeError("MCP stdio server is not running.")
        message = {"jsonrpc": "2.0", "method": method, "params": {}}
        self.process.stdin.write(
            json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n"
        )
        await asyncio.wait_for(self.process.stdin.drain(), MCP_TIMEOUT_SECONDS)

    async def close(self) -> None:
        if self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 2)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()


class _HTTPTransport:
    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.url = url
        self.headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
            **headers,
        }
        self.client = httpx.AsyncClient(
            timeout=MCP_TIMEOUT_SECONDS,
            follow_redirects=False,
        )
        self.request_id = 0
        self.session_id: str | None = None

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.request_id += 1
        request_id = self.request_id
        headers = dict(self.headers)
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        async with self.client.stream(
            "POST",
            self.url,
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params or {},
            },
        ) as response:
            if response.status_code not in {200, 202}:
                body = await _read_http_body(response)
                raise RuntimeError(
                    f"MCP HTTP {response.status_code} at {self.url}: {body[:1000]}"
                )
            self.session_id = response.headers.get("mcp-session-id", self.session_id)
            content_type = response.headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                async for message in _event_messages(response):
                    if message.get("id") == request_id:
                        return _jsonrpc_result(message, method)
                return None
            body = await _read_http_body(response)
            if not body:
                return None
            return _jsonrpc_result(json.loads(body), method)

    async def notify(self, method: str) -> None:
        headers = dict(self.headers)
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        response = await self.client.post(
            self.url,
            headers=headers,
            json={"jsonrpc": "2.0", "method": method, "params": {}},
        )
        if response.status_code not in {200, 202, 204}:
            raise RuntimeError(
                f"MCP notification HTTP {response.status_code} at {self.url}: "
                f"{response.text[:1000]}"
            )

    async def close(self) -> None:
        await self.client.aclose()


async def _read_http_body(response: httpx.Response) -> str:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > MAX_MCP_LINE_BYTES:
            raise RuntimeError("MCP HTTP response exceeded the size limit.")
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")


async def _event_messages(response: httpx.Response):
    payload: list[str] = []
    async for line in response.aiter_lines():
        if len(line) > MAX_MCP_LINE_BYTES:
            raise RuntimeError("MCP event exceeded the size limit.")
        if line.startswith("data:"):
            payload.append(line[5:].lstrip())
        elif not line and payload:
            message = json.loads("\n".join(payload))
            if isinstance(message, dict):
                yield message
            payload.clear()
    if payload:
        message = json.loads("\n".join(payload))
        if isinstance(message, dict):
            yield message


def _jsonrpc_result(message: dict[str, Any], method: str) -> Any:
    if "error" in message:
        raise RuntimeError(f"MCP {method} failed: {message['error']}")
    return message.get("result")


class MCPBridge:
    """Load allowlisted tools from explicitly trusted MCP servers."""

    def __init__(
        self,
        skills: SkillRegistry = registry,
        config_path: str | Path | None = None,
    ) -> None:
        self.skills = skills
        self.config_path = Path(config_path or "mcp_servers.json").resolve()
        self.transports: dict[str, _StdioTransport | _HTTPTransport] = {}
        self.registered_names: set[str] = set()

    async def load_config(self) -> list[str]:
        if not self.config_path.is_file():
            raise FileNotFoundError(f"MCP config not found: {self.config_path}")
        try:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid MCP configuration: {error}") from error
        servers = config.get("servers") if isinstance(config, dict) else None
        if not isinstance(servers, dict):
            raise ValueError("MCP configuration must contain a 'servers' object.")
        loaded: list[str] = []
        for server_name, server_config in servers.items():
            if not isinstance(server_name, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,40}", server_name
            ):
                raise ValueError(f"Invalid MCP server name: {server_name!r}")
            if not isinstance(server_config, dict):
                raise ValueError(f"MCP server {server_name!r} must be an object.")
            if not server_config.get("enabled", False):
                continue
            if server_config.get("trusted") is not True:
                raise PermissionError(
                    f"MCP server {server_name!r} must be marked trusted after review."
                )
            if server_name in self.transports:
                continue
            allowed_tools = server_config.get("allowed_tools")
            if (
                not isinstance(allowed_tools, list)
                or not allowed_tools
                or any(not isinstance(tool, str) for tool in allowed_tools)
            ):
                raise ValueError(
                    f"MCP server {server_name!r} requires a non-empty allowed_tools list."
                )
            transport = await self._create_transport(server_config)
            server_loaded: list[str] = []
            try:
                await transport.request(
                    "initialize",
                    {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "Afsha", "version": "0.1.0"},
                    },
                )
                await transport.notify("notifications/initialized")
                tools = await transport.request("tools/list", {})
                available = tools.get("tools", []) if isinstance(tools, dict) else []
                by_name = {
                    item.get("name"): item for item in available
                    if isinstance(item, dict) and isinstance(item.get("name"), str)
                }
                missing = sorted(set(allowed_tools) - set(by_name))
                if missing:
                    raise ValueError(
                        f"MCP server {server_name!r} lacks allowlisted tools: {', '.join(missing)}"
                    )
                for tool_name in allowed_tools:
                    tool = by_name[tool_name]
                    name = _skill_name(server_name, tool_name)
                    schema = tool.get("inputSchema", {"type": "object", "properties": {}})
                    if not isinstance(schema, dict):
                        raise ValueError(f"MCP tool {tool_name!r} has an invalid input schema.")

                    invoke = _tool_handler(transport, tool_name)
                    self.skills.register_external(
                        name=name,
                        description=str(tool.get("description") or tool_name),
                        parameters=schema,
                        function=invoke,
                    )
                    self.registered_names.add(name)
                    server_loaded.append(name)
                    loaded.append(name)
                self.transports[server_name] = transport
            except Exception:
                for name in server_loaded:
                    self.skills.unregister(name)
                    self.registered_names.discard(name)
                await transport.close()
                raise
        return loaded

    async def _create_transport(
        self,
        config: dict[str, Any],
    ) -> _StdioTransport | _HTTPTransport:
        transport_kind = config.get("transport", "stdio")
        if transport_kind == "stdio":
            command = config.get("command")
            arguments = config.get("args", [])
            if not isinstance(command, str) or not command:
                raise ValueError("An MCP stdio server requires a command.")
            if not isinstance(arguments, list) or any(
                not isinstance(argument, str) for argument in arguments
            ):
                raise ValueError("MCP command args must be a list of strings.")
            environment = os.environ.copy()
            env_from = config.get("env_from", {})
            if not isinstance(env_from, dict):
                raise ValueError("MCP env_from must map process variables to environment names.")
            for target, source in env_from.items():
                if not isinstance(target, str) or not isinstance(source, str):
                    raise ValueError("MCP environment variable mappings must be strings.")
                if source not in os.environ:
                    raise ValueError(f"Required MCP environment variable {source!r} is unset.")
                environment[target] = os.environ[source]
            working_dir = Path(config.get("cwd", Path.cwd())).expanduser().resolve()
            try:
                working_dir.relative_to(Path.cwd().resolve())
            except ValueError as error:
                raise ValueError("MCP stdio working directory must remain in the workspace.") from error
            executable = shutil.which(command, path=environment.get("PATH"))
            if executable is None and not Path(command).is_file():
                raise FileNotFoundError(f"MCP server command was not found: {command}")
            process = await asyncio.create_subprocess_exec(
                command,
                *arguments,
                cwd=working_dir,
                env=environment,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            return _StdioTransport(process)
        if transport_kind in {"http", "streamable-http"}:
            url = config.get("url")
            if not isinstance(url, str):
                raise ValueError("An MCP HTTP server requires a URL.")
            _validate_mcp_url(url)
            headers_env = config.get("headers_env", {})
            if not isinstance(headers_env, dict):
                raise ValueError("MCP headers_env must map HTTP headers to environment names.")
            headers: dict[str, str] = {}
            for header, variable in headers_env.items():
                if not isinstance(header, str) or not isinstance(variable, str):
                    raise ValueError("MCP HTTP header mappings must be strings.")
                if variable not in os.environ:
                    raise ValueError(f"Required MCP environment variable {variable!r} is unset.")
                headers[header] = os.environ[variable]
            return _HTTPTransport(url, headers)
        raise ValueError(f"Unsupported MCP transport: {transport_kind!r}")

    async def close(self) -> None:
        for transport in self.transports.values():
            await transport.close()
        self.transports.clear()
        for name in self.registered_names:
            self.skills.unregister(name)
        self.registered_names.clear()


def _tool_handler(
    transport: _StdioTransport | _HTTPTransport,
    tool_name: str,
):
    async def invoke(**arguments: Any) -> Any:
        result = await transport.request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )
        if isinstance(result, dict) and result.get("isError"):
            raise RuntimeError(
                f"MCP tool {tool_name!r} returned an error: {result.get('content', '')}"
            )
        return result

    return invoke


def _skill_name(server_name: str, tool_name: str) -> str:
    candidate = re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp_{server_name}_{tool_name}")
    if len(candidate) > 64:
        suffix = hashlib.sha256(candidate.encode()).hexdigest()[:8]
        candidate = f"{candidate[:55]}_{suffix}"
    return candidate


def _validate_mcp_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("MCP HTTP endpoints must use HTTPS and include a hostname.")
    if parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError("MCP endpoint URLs cannot contain credentials or custom ports.")
    hostname = parsed.hostname.rstrip(".").lower()
    try:
        addresses = {
            ipaddress.ip_address(info[4][0].split("%", 1)[0])
            for info in socket.getaddrinfo(hostname, 443)
        }
    except (OSError, ValueError) as error:
        raise ValueError(f"Unable to resolve MCP endpoint {hostname!r}: {error}") from error
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("MCP HTTP endpoints must resolve exclusively to public IP addresses.")

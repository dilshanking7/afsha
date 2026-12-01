"""Afsha interactive command-line interface."""

from __future__ import annotations

import asyncio
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Prompt

from core.engine import AgentEngine
from core.llm_gateway import (
    GatewayError,
    LLMGateway,
    PROVIDERS,
    diagnose_providers,
)
from core.memory import recall_memory
from core.skill_registry import load_skills, registry
from core.swarm import AgentSwarm
from skills.mcp_bridge import MCPBridge

app = typer.Typer(help="Afsha — modular AI agent.", no_args_is_help=False)
console = Console()


def _engine(
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> AgentEngine:
    return AgentEngine(LLMGateway(api_key=api_key, model=model, provider=provider))


@app.callback(invoke_without_command=True)
def main(
    context: typer.Context,
    provider: Optional[str] = typer.Option(
        None, "--provider", help="Provider: github, gemini, groq, openrouter, or ollama."
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Use a specific model."),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", help="Provider API key; environment variables are also supported."
    ),
) -> None:
    """Start an interactive session, or use one of the subcommands."""
    if context.invoked_subcommand is not None:
        return
    try:
        agent = _engine(provider=provider, model=model, api_key=api_key)
    except (RuntimeError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error
    asyncio.run(_start_interactive(agent))


async def _start_interactive(agent: AgentEngine) -> None:
    model = await agent.gateway.resolve_model("")
    console.print(
        f"[bold cyan]Afsha[/bold cyan] — {agent.gateway.provider} "
        f"({model}); type [bold]help[/bold] or [bold]exit[/bold]."
    )
    await _interactive(agent)


async def _interactive(agent: AgentEngine, load_mcp: bool = False) -> None:
    bridge = MCPBridge()
    debug_enabled = False
    agent.gateway.set_debug_callback(None)
    if load_mcp:
        try:
            loaded = await bridge.load_config()
            console.print(f"Loaded MCP tools: {', '.join(loaded) if loaded else 'none'}")
        except Exception as error:
            console.print(f"[red]MCP load error: {error}[/red]")
    while True:
        try:
            prompt = Prompt.ask("[green]You[/green]")
            command = prompt.strip()
            lowered = command.lower()
            if lowered in {"exit", "quit"}:
                break
            if lowered == "help":
                console.print(
                    "[cyan]/provider NAME[/cyan] switch provider; "
                    "[cyan]/model NAME[/cyan] select a model; "
                    "[cyan]/auto[/cyan] restore routing; "
                    "[cyan]/skills[/cyan] list tools; "
                    "[cyan]/memory [QUERY][/cyan] recall memories; "
                    "[cyan]/models[/cyan] list live models for the active provider; "
                    "[cyan]/mcp load[/cyan] load trusted MCP tools; "
                    "[cyan]/doctor[/cyan] check provider connectivity; "
                    "[cyan]/debug on|off|toggle[/cyan] show gateway request diagnostics; "
                    "[cyan]/swarm TASK[/cyan] run architect/coder/reviewer."
                )
                continue
            if lowered == "/skills":
                _print_skills()
                continue
            if lowered.startswith("/memory"):
                query = command.partition(" ")[2].strip()
                _print_memories(query)
                continue
            if lowered == "/doctor":
                await _print_doctor()
                continue
            if lowered == "/models":
                await _print_models(agent.gateway)
                continue
            if lowered == "/debug":
                console.print(
                    "Gateway debug is "
                    f"{'on' if debug_enabled else 'off'}; "
                    "use /debug on, /debug off, or /debug toggle."
                )
                continue
            if lowered.startswith("/debug "):
                setting = lowered.partition(" ")[2].strip()
                enabled = debug_enabled
                if setting == "toggle":
                    enabled = not enabled
                elif setting in {"on", "off"}:
                    enabled = setting == "on"
                else:
                    console.print("Usage: /debug on|off|toggle")
                    continue
                agent.gateway.set_debug_callback(_print_gateway_debug if enabled else None)
                debug_enabled = enabled
                console.print(f"Gateway debug {'enabled' if enabled else 'disabled'}.")
                continue
            if lowered == "/mcp load":
                try:
                    loaded = await bridge.load_config()
                    console.print(
                        f"Loaded MCP tools: {', '.join(loaded) if loaded else 'none'}"
                    )
                except Exception as error:
                    console.print(f"[red]MCP load error: {error}[/red]")
                continue
            if lowered == "/swarm":
                console.print("Usage: /swarm <task>")
                continue
            if lowered.startswith("/swarm "):
                task = command.partition(" ")[2].strip()
                if not task:
                    console.print("Usage: /swarm <task>")
                    continue
                swarm = AgentSwarm(agent.gateway, agent.skills)
                result = await swarm.run(
                    task,
                    on_tool_call=_tool_progress,
                    on_tool_error=_tool_warning,
                    on_role_start=lambda role: console.print(
                        f"[bold blue]Swarm role: {role}[/bold blue]"
                    ),
                )
                console.print(f"[bold magenta]Swarm result[/bold magenta] {result}")
                continue
            if lowered == "/auto":
                agent.gateway.model = None
                console.print(
                    f"Automatic routing enabled for [cyan]{agent.gateway.provider}[/cyan]."
                )
                continue
            if lowered.startswith("/model "):
                agent.gateway.model = command.partition(" ")[2].strip() or None
                console.print(
                    "Automatic routing enabled."
                    if agent.gateway.model is None
                    else f"Model set to [cyan]{agent.gateway.model}[/cyan]."
                )
                continue
            if lowered.startswith("/provider"):
                requested = command.partition(" ")[2].strip().lower()
                if not requested:
                    requested = Prompt.ask(
                        "Provider", choices=list(PROVIDERS), default=agent.gateway.provider
                    )
                try:
                    agent = _engine(provider=requested)
                except (RuntimeError, ValueError) as error:
                    console.print(f"[red]{error}[/red]")
                    continue
                agent.gateway.set_debug_callback(
                    _print_gateway_debug if debug_enabled else None
                )
                model = await agent.gateway.resolve_model("")
                console.print(
                    f"Switched to [cyan]{agent.gateway.provider}[/cyan] "
                    f"({model})."
                )
                continue
            response = await agent.run(
                prompt,
                on_tool_call=_tool_progress,
                on_tool_error=_tool_warning,
            )
            console.print(f"[bold magenta]Afsha[/bold magenta] {response}")
        except Exception as error:
            console.print(f"[red]Afsha error: {error}[/red]")
    await bridge.close()


def _tool_progress(name: str, arguments: dict[str, object]) -> None:
    preview: list[str] = []
    for key, value in arguments.items():
        if any(secret in key.lower() for secret in ("key", "token", "password", "secret")):
            rendered = "'<redacted>'"
        elif key in {"content", "command"}:
            rendered = "'<omitted>'"
        else:
            rendered = repr(value)
            if len(rendered) > 100:
                rendered = rendered[:97] + "..."
        preview.append(f"{key}={rendered}")
    console.print(
        f"[cyan]⚙️ Calling tool: {name}({', '.join(preview)})[/cyan]"
    )


def _print_gateway_debug(details: str) -> None:
    console.print(details, markup=False)


def _tool_warning(name: str, error: str) -> None:
    console.print(
        f"⚠️ Tool warning: {name}: {error}",
        markup=False,
        style="yellow",
    )


@app.command("skills")
def show_skills() -> None:
    """List skills currently available to the agent."""
    load_skills()
    _print_skills()


def _print_skills() -> None:
    if not registry.names():
        console.print("No skills loaded.")
        return
    for skill in registry:
        console.print(f"[cyan]{skill.name}[/cyan] — {skill.description}")


def _print_memories(query: str = "") -> None:
    memories = recall_memory(query=query, limit=20)
    if not memories:
        console.print("No matching memories.")
        return
    for memory in memories:
        console.print(
            f"[cyan]#{memory['id']} · {memory['category']}[/cyan] "
            f"{memory['content']} [dim]{memory['created_at']}[/dim]"
        )


async def _print_doctor() -> None:
    for item in await diagnose_providers():
        key_status = (
            "not required"
            if item["key_env"] is None
            else "available" if item["credential_available"] else "missing"
        )
        console.print(
            f"[cyan]{item['provider']}[/cyan] {item['key_env'] or 'credential'}: "
            f"{key_status} · {item['endpoint']} · {item['endpoint_status']}"
        )


async def _print_models(gateway: LLMGateway) -> None:
    models = await gateway.list_models()
    console.print(f"Available models for [cyan]{gateway.provider}[/cyan]:")
    if not models:
        console.print("No models were returned by the provider.")
        return
    for model in models:
        console.print(f"[cyan]{model}[/cyan]")


@app.command("models")
def show_models() -> None:
    """Fetch and list models from the active provider."""
    try:
        gateway = LLMGateway()
    except (RuntimeError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error

    async def list_and_close() -> None:
        try:
            await _print_models(gateway)
        finally:
            await gateway.client.close()

    try:
        asyncio.run(list_and_close())
    except GatewayError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error


@app.command("providers")
def show_providers() -> None:
    """List supported LLM providers and their environment variables."""
    for name, config in PROVIDERS.items():
        credential = config.key_env or "none (local)"
        console.print(f"[cyan]{name}[/cyan] — {credential}")


@app.command("memory")
def show_memory(query: str = typer.Option("", "--query", "-q", help="Filter saved memories.")) -> None:
    """List persistent project memories."""
    _print_memories(query)


@app.command("doctor")
def doctor() -> None:
    """Check provider credentials and endpoint reachability."""
    asyncio.run(_print_doctor())


@app.command("mcp")
def mcp_session() -> None:
    """Start an interactive session and load explicitly trusted MCP servers."""
    try:
        agent = _engine()
    except (RuntimeError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error
    console.print(
        f"[bold cyan]Afsha[/bold cyan] — {agent.gateway.provider}; "
        "MCP servers are loaded only if enabled and trusted in mcp_servers.json."
    )
    asyncio.run(_interactive(agent, load_mcp=True))


def main_entry() -> None:
    app()


if __name__ == "__main__":
    main_entry()

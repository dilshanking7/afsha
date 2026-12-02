"""Afsha interactive command-line interface."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import uuid
from typing import Optional

import typer
from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from core.engine import AgentEngine
from core.lessons import is_user_correction, record_lesson
from core.llm_gateway import (
    GatewayError,
    LLMGateway,
    PROVIDERS,
    diagnose_providers,
)
from core.memory import recall_memory
from core.skill_learner import list_learned_skills
from core.security_scope import (
    configure_security_scope,
    read_security_audit,
    revoke_security_scope,
    security_scope_status,
)
from core.skill_registry import load_skills, registry
from core.swarm import AgentSwarm
from core.user_config import (
    load_user_config,
    provider_api_key,
    save_user_config,
    user_config_path,
    validate_api_key,
)
from core.voice import VoiceEngine, VoiceUnavailableError
from skills.mcp_bridge import MCPBridge

app = typer.Typer(help="Afsha — modular AI agent.", no_args_is_help=False)
console = Console()
APP_VERSION = "0.2.0"
_BANNER_GLYPHS = {
    "A": (" # ", "# #", "###", "# #", "# #"),
    "E": ("###", "#  ", "## ", "#  ", "###"),
    "F": ("###", "#  ", "## ", "#  ", "#  "),
    "G": ("###", "#  ", "# #", "# #", "###"),
    "H": ("# #", "# #", "###", "# #", "# #"),
    "N": ("# #", "###", "###", "###", "# #"),
    "S": ("###", "#  ", "###", "  #", "###"),
    "T": ("###", " # ", " # ", " # ", " # "),
    " ": ("   ", "   ", "   ", "   ", "   "),
}
_BANNER_GRADIENT = ("bright_cyan", "cyan", "blue", "magenta", "bright_magenta")
_TOOL_CATEGORIES = (
    "file",
    "browser",
    "desktop",
    "web",
    "git",
    "memory",
    "security",
    "mcp",
    "swarm",
    "other",
)
_FILE_TOOLS = {
    "read_file",
    "write_file",
    "list_dir",
    "create_folder",
    "search_files",
    "run_shell",
}
_MAX_CONVERSATION_TURNS = 12
_DESKTOP_TOOLS = {
    "open_app_or_file",
    "list_open_windows",
    "manage_window",
    "desktop_type_or_shortcut",
}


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
    voice: bool = typer.Option(
        False,
        "--voice",
        help="Start in voice-input mode and speak assistant responses.",
    ),
) -> None:
    """Start an interactive session, or use one of the subcommands."""
    if context.invoked_subcommand is not None:
        return
    try:
        if (
            provider is None
            and model is None
            and api_key is None
            and load_user_config().get("provider") is None
        ):
            _first_run_setup()
        agent = _engine(provider=provider, model=model, api_key=api_key)
    except (OSError, RuntimeError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error
    asyncio.run(_start_interactive(agent, voice_mode=voice))


def _first_run_setup() -> None:
    console.print("[bold cyan]Afsha first-run setup[/bold cyan]")
    config = load_user_config()
    detected = LLMGateway._select_provider(None)
    provider = Prompt.ask(
        "Default provider",
        choices=list(PROVIDERS),
        default=detected,
    )
    saved_key = provider_api_key(provider, config)
    provider_config = PROVIDERS[provider]
    key_names = provider_config.key_envs or (
        (provider_config.key_env,) if provider_config.key_env else ()
    )
    environment_key = next(
        (os.getenv(name) for name in key_names if os.getenv(name)),
        None,
    )
    api_key = saved_key or environment_key
    store_key = bool(api_key and saved_key)
    if not provider_config.local and not api_key:
        api_key = validate_api_key(
            Prompt.ask(f"{provider} API key", password=True)
        )
        store_key = True
    elif environment_key and not saved_key:
        store_key = Confirm.ask(
            "Save the current environment API key in the owner-only Afsha config?",
            default=False,
        )
    model = Prompt.ask("Default model (leave blank for automatic)", default="")
    save_user_config(
        provider,
        model or None,
        {provider: api_key} if api_key and store_key else None,
    )
    console.print(f"User preferences saved to {user_config_path()}.")


def _print_startup_banner() -> None:
    rows = [
        " ".join(_BANNER_GLYPHS[letter][row] for letter in "AFSHA AGENT")
        for row in range(5)
    ]
    for row in rows:
        line = Text()
        for index, character in enumerate(row):
            gradient_index = round(
                index * (len(_BANNER_GRADIENT) - 1) / max(len(row) - 1, 1)
            )
            line.append(character, style=f"bold {_BANNER_GRADIENT[gradient_index]}")
        console.print(line)


def _tool_category(name: str) -> str:
    if name in _FILE_TOOLS:
        return "file"
    if name.startswith("browser_"):
        return "browser"
    if name in _DESKTOP_TOOLS:
        return "desktop"
    if name in {"web_search", "fetch_webpage"}:
        return "web"
    if name.startswith("git_"):
        return "git"
    if name in {
        "save_memory",
        "recall_memory",
        "learn_skill",
        "record_lesson",
        "update_user_profile",
    }:
        return "memory"
    if name.startswith("security_") or name in {
        "local_hardening_audit",
        "offline_file_inspect",
    }:
        return "security"
    if name.startswith("mcp_"):
        return "mcp"
    return "other"


def _module_skill_name(module_name: str) -> str:
    prefix = "_afsha_skill_"
    if module_name.startswith(prefix):
        return module_name[len(prefix) :].rsplit("_", 1)[0]
    return module_name


def _print_startup_dashboard(
    agent: AgentEngine,
    model: str,
    session_id: str,
    *,
    show_banner: bool = True,
    voice_enabled: bool = False,
    voice_name: str = "jarvis-british-male",
) -> None:
    if show_banner:
        console.print()
        _print_startup_banner()

    tools = list(agent.skills)
    grouped: dict[str, list[str]] = {category: [] for category in _TOOL_CATEGORIES}
    for skill in tools:
        grouped[_tool_category(skill.name)].append(skill.name)
    grouped["swarm"].append("/swarm <task>")
    skill_modules = {_module_skill_name(skill.function.__module__) for skill in tools}
    learned_count = len(list_learned_skills())

    identity = Table.grid(padding=(0, 1))
    identity.add_column()
    identity.add_row(
        Text(
            "       /\\\n"
            "      /__\\\n"
            "     /|AF|\\\n"
            "     \\|__|/\n"
            "       ||",
            style="bold bright_cyan",
        )
    )
    identity.add_row(Text(f"Provider  {agent.gateway.provider}/{model}", style="cyan"))
    identity.add_row(Text(f"Workspace {_shorten_path(os.getcwd(), 40)}", style="white"))
    identity.add_row(Text(f"Session   {session_id}", style="dim"))
    identity.add_row(
        Text(
            f"Voice     {'ON' if voice_enabled else 'OFF'} · {voice_name}",
            style="green" if voice_enabled else "dim",
        )
    )

    tools_table = Table(
        box=None,
        show_header=False,
        expand=True,
        padding=(0, 1),
    )
    tools_table.add_column("Category", style="bold cyan", no_wrap=True)
    tools_table.add_column("Tools", overflow="fold")
    for category in _TOOL_CATEGORIES:
        names = sorted(grouped[category])
        tools_table.add_row(
            Text(category),
            Text(", ".join(names) if names else "—", style="white" if names else "dim"),
        )
    tools_table.add_row(
        Text(""),
        Text(
            f"{len(tools)} tools · {len(skill_modules)} "
            f"{'skill' if len(skill_modules) == 1 else 'skills'} · "
            f"{learned_count} learned · /help for commands",
            style="dim",
        ),
    )

    left = Panel(identity, title="Afsha", box=box.ROUNDED, border_style="cyan")
    right = Panel(
        tools_table,
        title="Available Tools & Skills",
        box=box.ROUNDED,
        border_style="magenta",
    )
    width = console.width
    content = (
        Columns([left, right], equal=False, expand=True, padding=1)
        if width >= 100
        else Group(left, right)
    )
    title = (
        f"Afsha Agent v{APP_VERSION} · active · "
        f"{agent.gateway.provider}/{model} · session {session_id}"
    )
    console.print(
        Panel(
            content,
            title=title,
            box=box.ROUNDED,
            border_style="bright_cyan",
            padding=(1, 1),
        )
    )
    console.print("[dim]Type /help to view commands, or exit to leave the session.[/dim]")


def _shorten_path(path: str, max_chars: int) -> str:
    if len(path) <= max_chars:
        return path
    return "..." + path[-max_chars + 3 :]


async def _start_interactive(agent: AgentEngine, voice_mode: bool = False) -> None:
    model = await agent.gateway.resolve_model("")
    await _interactive(
        agent,
        model=model,
        session_id=uuid.uuid4().hex[:8],
        voice_mode=voice_mode,
    )


async def _interactive(
    agent: AgentEngine,
    load_mcp: bool = False,
    model: str | None = None,
    session_id: str | None = None,
    voice_mode: bool = False,
) -> None:
    bridge = MCPBridge()
    voice_engine = VoiceEngine(provider=agent.gateway.provider)
    voice_enabled = voice_mode
    debug_enabled = False
    agent.gateway.set_debug_callback(None)
    if load_mcp:
        try:
            loaded = await bridge.load_config()
            console.print(f"Loaded MCP tools: {', '.join(loaded) if loaded else 'none'}")
        except Exception as error:
            console.print(f"[red]MCP load error: {error}[/red]")
    if model is None:
        resolver = getattr(agent.gateway, "resolve_model", None)
        model = await resolver("") if resolver else agent.gateway.select_model("")
    session_id = session_id or uuid.uuid4().hex[:8]
    _print_startup_dashboard(
        agent,
        model,
        session_id,
        voice_enabled=voice_enabled,
        voice_name=voice_engine.voice_name,
    )
    last_prompt: str | None = None
    last_response: str | None = None
    conversation_history: list[dict[str, str]] = []
    while True:
        try:
            if voice_mode:
                try:
                    prompt = await voice_engine.listen(agent.gateway)
                except VoiceUnavailableError as error:
                    console.print(f"[yellow]Voice input unavailable: {error}[/yellow]")
                    voice_mode = False
                    continue
                console.print(f"[green]You (voice)[/green] {prompt}")
            else:
                prompt = Prompt.ask("[green]You[/green]")
            command = prompt.strip()
            lowered = command.lower()
            if lowered in {"exit", "quit"}:
                break
            if lowered in {"help", "/help"}:
                console.print(
                    "[cyan]/provider NAME[/cyan] switch provider; "
                    "[cyan]/model NAME[/cyan] select a model; "
                    "[cyan]/auto[/cyan] restore routing; "
                    "[cyan]/skills[/cyan] list tools; "
                    "[cyan]/memory [QUERY][/cyan] recall memories; "
                    "[cyan]/models[/cyan] list live models for the active provider; "
                    "[cyan]/mcp load[/cyan] load trusted MCP tools; "
                    "[cyan]/voice on|off|list|select NAME[/cyan] control speech; "
                    "[cyan]/listen[/cyan] record and transcribe a voice prompt; "
                    "[cyan]/learned[/cyan] list saved learned skills; "
                    "[cyan]/doctor[/cyan] check provider connectivity; "
                    "[cyan]/security[/cyan] show authorization scope; "
                    "[cyan]/security audit[/cyan] show recent security events; "
                    "[cyan]/config save[/cyan] save provider, model, and API key globally; "
                    "[cyan]/debug on|off|toggle[/cyan] show gateway request diagnostics; "
                    "[cyan]/swarm TASK[/cyan] run architect/coder/reviewer."
                )
                continue
            if lowered.startswith("/voice"):
                _, _, selection = command.partition(" ")
                setting, _, name = selection.strip().partition(" ")
                setting = setting.casefold()
                if setting == "on":
                    voice_enabled = True
                    _print_startup_dashboard(
                        agent,
                        model,
                        session_id,
                        show_banner=False,
                        voice_enabled=voice_enabled,
                        voice_name=voice_engine.voice_name,
                    )
                    console.print("Voice output enabled.")
                elif setting == "off":
                    voice_enabled = False
                    voice_mode = False
                    _print_startup_dashboard(
                        agent,
                        model,
                        session_id,
                        show_banner=False,
                        voice_enabled=voice_enabled,
                        voice_name=voice_engine.voice_name,
                    )
                    console.print("Voice input and output disabled.")
                elif setting == "list":
                    for preset in voice_engine.presets():
                        marker = " (selected)" if preset["name"] == voice_engine.voice_name else ""
                        console.print(
                            f"[cyan]{preset['name']}[/cyan] — {preset['label']} "
                            f"· {preset['edge_voice']}{marker}"
                        )
                elif setting == "select" and name.strip():
                    try:
                        voice_engine.select(name.strip(), provider=agent.gateway.provider)
                        _print_startup_dashboard(
                            agent,
                            model,
                            session_id,
                            show_banner=False,
                            voice_enabled=voice_enabled,
                            voice_name=voice_engine.voice_name,
                        )
                        backend = await voice_engine.preview()
                        console.print(f"Voice sample played with {backend}.")
                    except (OSError, RuntimeError, ValueError) as error:
                        console.print(f"[yellow]Voice selection/preview: {error}[/yellow]")
                else:
                    console.print("Usage: /voice on|off|list|select <name>")
                continue
            if lowered == "/listen":
                try:
                    prompt = await voice_engine.listen(agent.gateway)
                except VoiceUnavailableError as error:
                    console.print(f"[yellow]Voice input unavailable: {error}[/yellow]")
                    continue
                console.print(f"[green]You (voice)[/green] {prompt}")
                command = prompt.strip()
                lowered = command.lower()
                if not command:
                    continue
                if lowered in {"exit", "quit"}:
                    break
            if lowered == "/skills":
                _print_skills()
                continue
            if lowered == "/learned":
                _print_learned_skills()
                continue
            if lowered.startswith("/memory"):
                query = command.partition(" ")[2].strip()
                _print_memories(query)
                continue
            if lowered == "/doctor":
                await _print_doctor()
                continue
            if lowered == "/config":
                _print_config_status()
                continue
            if lowered == "/config save":
                _save_current_config(agent)
                continue
            if lowered in {"/security", "/security status"}:
                _print_security_status()
                continue
            if lowered == "/security audit":
                _print_security_audit()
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
                    on_tool_approval=_tool_approval,
                    on_role_start=lambda role: console.print(
                        f"[bold blue]Swarm role: {role}[/bold blue]"
                    ),
                )
                console.print(f"[bold magenta]Swarm result[/bold magenta] {result}")
                continue
            if lowered == "/auto":
                agent.gateway.model = None
                model = await agent.gateway.resolve_model("")
                _print_startup_dashboard(
                    agent,
                    model,
                    session_id,
                    show_banner=False,
                    voice_enabled=voice_enabled,
                    voice_name=voice_engine.voice_name,
                )
                console.print(
                    f"Automatic routing enabled for [cyan]{agent.gateway.provider}[/cyan]."
                )
                continue
            if lowered.startswith("/model "):
                agent.gateway.model = command.partition(" ")[2].strip() or None
                model = (
                    agent.gateway.model
                    if agent.gateway.model
                    else await agent.gateway.resolve_model("")
                )
                _print_startup_dashboard(
                    agent,
                    model,
                    session_id,
                    show_banner=False,
                    voice_enabled=voice_enabled,
                    voice_name=voice_engine.voice_name,
                )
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
                voice_engine.provider = agent.gateway.provider
                model = await agent.gateway.resolve_model("")
                _print_startup_dashboard(
                    agent,
                    model,
                    session_id,
                    show_banner=False,
                    voice_enabled=voice_enabled,
                    voice_name=voice_engine.voice_name,
                )
                console.print(
                    f"Switched to [cyan]{agent.gateway.provider}[/cyan] "
                    f"({model})."
                )
                continue
            if last_prompt and last_response and is_user_correction(prompt):
                try:
                    record_lesson(
                        context=last_prompt,
                        mistake=last_response,
                        fix=prompt,
                    )
                    console.print("[dim]Correction saved to the learning journal.[/dim]")
                except (OSError, RuntimeError, sqlite3.Error, ValueError) as error:
                    console.print(f"[yellow]Could not save correction: {error}[/yellow]")
            response = await agent.run(
                prompt,
                history=conversation_history,
                on_tool_call=_tool_progress,
                on_tool_error=_tool_warning,
                on_tool_approval=_tool_approval,
            )
            console.print(f"[bold magenta]Afsha[/bold magenta] {response}")
            conversation_history.extend(
                (
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                )
            )
            del conversation_history[:-2 * _MAX_CONVERSATION_TURNS]
            last_prompt = prompt
            last_response = response
            if voice_enabled:
                try:
                    backend = await voice_engine.speak(response)
                    console.print(f"[dim]Voice response played with {backend}.[/dim]")
                except VoiceUnavailableError as error:
                    console.print(f"[yellow]Voice output unavailable: {error}[/yellow]")
        except Exception as error:
            console.print(f"[red]Afsha error: {error}[/red]")
    await bridge.close()


def _tool_progress(name: str, arguments: dict[str, object]) -> None:
    preview: list[str] = []
    for key, value in arguments.items():
        if any(secret in key.lower() for secret in ("key", "token", "password", "secret")):
            rendered = "'<redacted>'"
        elif key in {
            "content",
            "command",
            "text",
            "context",
            "steps_markdown",
            "fact",
            "mistake",
            "fix",
        } or (name == "open_app_or_file" and key == "target") or (
            name == "manage_window" and key == "title_query"
        ):
            rendered = "'<omitted>'"
        else:
            rendered = repr(value)
            if len(rendered) > 100:
                rendered = rendered[:97] + "..."
        preview.append(f"{key}={rendered}")
    console.print(
        f"⚙️ Calling tool: {name}({', '.join(preview)})",
        markup=False,
        style="cyan",
    )


def _tool_approval(name: str, arguments: dict[str, object]) -> bool:
    if name == "desktop_type_or_shortcut":
        action = "typing text into" if arguments.get("text") else "sending keys to"
        prompt = f"Approve {action} the active desktop window?"
    elif name == "manage_window" and arguments.get("action") == "close":
        prompt = "Approve closing the selected desktop window?"
    else:
        return False
    return Confirm.ask(prompt, default=False)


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


@app.command("learned")
def show_learned_skills() -> None:
    """List private Markdown procedures learned from previous tasks."""
    _print_learned_skills()


def _print_learned_skills() -> None:
    learned = list_learned_skills()
    if not learned:
        console.print("No learned skills yet.")
        return
    table = Table(title="Learned Skills", box=box.ROUNDED)
    table.add_column("Name", style="cyan")
    table.add_column("Triggers")
    for skill in learned:
        table.add_row(str(skill["name"]), ", ".join(skill["triggers"]))
    console.print(table)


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


def _print_security_status() -> None:
    status = security_scope_status()
    if not status["active"]:
        console.print(
            "No active security authorization scope. Configure exact authorized "
            "hostnames with `python cli.py security-scope --help`."
        )
        return
    console.print(
        f"Authorized hostnames: {', '.join(status['domains'])}\n"
        f"Expires: {status['expires_at']}"
    )


def _print_config_status() -> None:
    config = load_user_config()
    providers_with_keys = sorted(config["api_keys"])
    console.print(
        f"Global config: {user_config_path()}\n"
        f"Default provider: {config['provider'] or 'auto'}\n"
        f"Default model: {config['model'] or 'automatic'}\n"
        f"Saved API keys: {', '.join(providers_with_keys) or 'none'}\n"
        "Use /config save to save the current provider settings."
    )


def _save_current_config(agent: AgentEngine) -> None:
    api_keys = (
        {agent.gateway.provider: agent.gateway.api_key}
        if agent.gateway.api_key and not PROVIDERS[agent.gateway.provider].local
        else None
    )
    path = save_user_config(
        agent.gateway.provider,
        agent.gateway.model,
        api_keys,
    )
    console.print(f"Provider preferences saved securely to {path}.")


def _print_security_audit(limit: int = 50) -> None:
    records = read_security_audit(limit)
    if not records:
        console.print("No security audit events recorded.")
        return
    for record in records:
        console.print(
            f"[cyan]{record.get('timestamp', '')} · {record.get('action', '')} · "
            f"{record.get('status', '')}[/cyan] {record.get('target', '')} "
            f"{record.get('details', '')}"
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


@app.command("security-scope")
def setup_security_scope(
    domain: list[str] = typer.Option(
        ...,
        "--domain",
        help="Exact authorized DNS hostname; repeat the option for multiple hosts.",
    ),
    expires_at: str = typer.Option(
        ...,
        "--expires-at",
        help="ISO-8601 expiry with timezone, e.g. 2026-12-02T18:00:00Z (max 30 days).",
    ),
    authorization_reference: str = typer.Option(
        ...,
        "--authorization-reference",
        help="Short internal approval or change-ticket reference; no sensitive text.",
    ),
    confirm_authorized: bool = typer.Option(
        False,
        "--confirm-authorized",
        help="Confirm you are authorized to assess every exact hostname listed.",
    ),
) -> None:
    """Configure the explicit, expiring scope for read-only public-web checks."""
    try:
        scope = configure_security_scope(
            domains=domain,
            expires_at=expires_at,
            authorization_reference=authorization_reference,
            confirmed=confirm_authorized,
        )
    except (OSError, PermissionError, RuntimeError, ValueError) as error:
        console.print(f"[red]Security scope error: {error}[/red]")
        raise typer.Exit(1) from error
    console.print(
        f"Security scope saved for {', '.join(scope['domains'])}; "
        f"expires {scope['expires_at']}."
    )


@app.command("security-audit")
def show_security_audit(
    limit: int = typer.Option(50, "--limit", min=1, max=200),
) -> None:
    """Show recent local security-tool audit records."""
    _print_security_audit(limit)


@app.command("security-revoke")
def revoke_security_scope_command(
    confirm_revocation: bool = typer.Option(
        False,
        "--confirm-revocation",
        help="Immediately remove the active host authorization scope.",
    ),
) -> None:
    """Immediately revoke the configured online security-check scope."""
    try:
        revoke_security_scope(confirmed=confirm_revocation)
    except (OSError, PermissionError, RuntimeError, ValueError) as error:
        console.print(f"[red]Security scope error: {error}[/red]")
        raise typer.Exit(1) from error
    console.print("Security authorization scope revoked.")


@app.command("web")
def launch_web(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port", min=1, max=65535),
) -> None:
    """Launch the FastAPI dashboard and live browser console."""
    import uvicorn

    from server import app as web_app

    console.print(f"Afsha web console: http://{host}:{port}")
    uvicorn.run(web_app, host=host, port=port, log_level="info")


@app.command("swarm")
def run_swarm(
    task: str = typer.Argument(..., help="Task for the Architect/Coder/Reviewer swarm."),
    provider: Optional[str] = typer.Option(None, "--provider"),
    model: Optional[str] = typer.Option(None, "--model"),
) -> None:
    """Run one bounded Architect, Coder, and Reviewer task."""
    try:
        agent = _engine(provider=provider, model=model)
    except (RuntimeError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error

    async def execute() -> None:
        try:
            result = await AgentSwarm(agent.gateway, agent.skills).run(
                task,
                on_tool_call=_tool_progress,
                on_tool_error=_tool_warning,
                on_tool_approval=_tool_approval,
                on_role_start=lambda role: console.print(
                    f"[bold blue]Swarm role: {role}[/bold blue]"
                ),
            )
            console.print(f"[bold magenta]Swarm result[/bold magenta] {result}")
        finally:
            await agent.gateway.client.close()

    try:
        asyncio.run(execute())
    except (GatewayError, RuntimeError, ValueError) as error:
        console.print(f"[red]Afsha error: {error}[/red]")
        raise typer.Exit(1) from error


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

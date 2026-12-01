"""Afsha interactive command-line interface."""

from __future__ import annotations

import asyncio
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Prompt

from core.engine import AgentEngine
from core.llm_gateway import LLMGateway, ModelRouter, PROVIDERS
from core.skill_registry import load_skills, registry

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
    console.print(
        f"[bold cyan]Afsha[/bold cyan] — {agent.gateway.provider} "
        f"({agent.gateway.select_model('')}); type [bold]help[/bold] or [bold]exit[/bold]."
    )
    while True:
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
                "[cyan]/skills[/cyan] list tools."
            )
            continue
        if lowered == "/skills":
            _print_skills()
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
            console.print(
                f"Switched to [cyan]{agent.gateway.provider}[/cyan] "
                f"({agent.gateway.select_model('')})."
            )
            continue
        try:
            response = asyncio.run(agent.run(prompt))
        except Exception as error:
            console.print(f"[red]Afsha error: {error}[/red]")
            continue
        console.print(f"[bold magenta]Afsha[/bold magenta] {response}")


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


@app.command("models")
def show_models() -> None:
    """Show the router's fast and complex-task model choices."""
    provider = LLMGateway._select_provider(None)
    router = ModelRouter()
    router.configure(provider)
    console.print(f"Provider: [cyan]{provider}[/cyan]")
    console.print(f"Fast/default: [cyan]{router.fast_model}[/cyan]")
    console.print(f"Complex/coding: [cyan]{router.heavy_model}[/cyan]")


@app.command("providers")
def show_providers() -> None:
    """List supported LLM providers and their environment variables."""
    for name, config in PROVIDERS.items():
        credential = config.key_env or "none (local)"
        console.print(f"[cyan]{name}[/cyan] — {credential}")


def main_entry() -> None:
    app()


if __name__ == "__main__":
    main_entry()

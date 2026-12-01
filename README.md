# Afsha

Afsha is a modular Python agent framework with provider routing, registered
skills, persistent project memory, live web research, and optional MCP tools.

## Install and run

```bash
python -m pip install -r requirements.txt
python cli.py
```

Set a provider credential in the environment, or use local Ollama. GitHub Models
accepts an existing `GITHUB_MODELS_TOKEN` or `GITHUB_TOKEN`. Gemini, Groq, and
OpenRouter use `GEMINI_API_KEY`, `GROQ_API_KEY`, and `OPENROUTER_API_KEY`.
Provider and model overrides are available with `--provider` and `--model`.

The interactive CLI supports `/skills`, `/memory [QUERY]`, `/doctor`, and
`/swarm <task>`. Tool execution displays progress as tools run. The swarm
processes tasks through Architect, Coder, and Reviewer roles.

## Web dashboard and API

```bash
python server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The dashboard lists loaded
skills and accepts a provider-specific BYOK key or the server's default
provider. Keys are sent only with the chat request and are not persisted.
The API also exposes `/api/skills`, `/api/providers`, and `/api/chat`; interactive
API docs are at `/docs`.

The server binds to loopback by default. Keep it local unless you add an
appropriate authentication and deployment boundary.

## Extending Afsha

Add typed skills under `skills/` with `@register_skill`. Project memory lives in
the ignored `.afsha_memory/` directory. MCP settings belong in the ignored
`mcp_servers.json`; explicitly enable and trust each reviewed server and
allowlist its tools before using `/mcp load`.

Run the test suite with:

```bash
pytest
```

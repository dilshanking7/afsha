# Afsha

Afsha is a modular Python agent framework with provider routing, registered
skills, persistent project memory, live web research, and optional MCP tools.

## Install and run

```bash
python -m pip install -r requirements.txt
playwright install chromium
python cli.py
```

Set `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY` to have Afsha
auto-select that provider (in that priority order); with no hosted key it uses
local Ollama. GitHub Models is not auto-selected. Provider and model overrides
are available with `--provider` and `--model`.

The interactive CLI supports `/skills`, `/memory [QUERY]`, `/models`, `/doctor`,
and `/swarm <task>`. `/models` fetches the live model IDs available from the
active provider; `python cli.py models` does the same. Groq dynamically prefers
available `openai/gpt-oss-120b` / `openai/gpt-oss-20b`, then Qwen or Llama
variants; Gemini prefers `gemini-2.5-flash`, and OpenRouter prefers `:free`
models.
Tool execution displays progress as tools run. The swarm processes tasks
through Architect, Coder, and Reviewer roles.

Web search defaults to three results, extracted webpage text is limited to
2,500 characters, and each tool result sent back to the model is limited to
3,000 characters; older tool results are compacted to keep context bounded.

## Browser automation

The registered browser skills share a persistent Chromium page for navigation,
clicking, typing, scrolling, and reading pages. Browser automation defaults to
headless mode; set `AFSHA_BROWSER_HEADLESS=false` before starting Afsha to show
the browser window on a local desktop. Only public HTTP(S) destinations are
allowed. Each action saves its latest screenshot and a bounded action history
under `.afsha_memory/`.

The web console includes a collapsible **Live Browser View** that polls browser
status and the latest screenshot while an agent request is active. Install the
Chromium browser binary with `playwright install chromium` after installing the
Python requirements. On Linux systems missing browser libraries, run
`playwright install-deps chromium` with the required system permissions.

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

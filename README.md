# Afsha

Afsha is a modular Python agent framework with provider routing, registered
skills, persistent project memory, live web research, and optional MCP tools.

## Install as Global CLI (`afsha`)

Install the latest GitHub version with the installer:

```bash
curl -fsSL https://raw.githubusercontent.com/dilshanking7/afsha/main/install.sh | bash
```

The installer uses `pipx` when available, otherwise it creates an isolated
`~/.afsha/venv` and links the command from `~/.local/bin`. If that directory is
not on `PATH`, the installer prints the required shell-profile entry. To
install from a local clone or directly from GitHub, use either command:

```bash
python -m pip install -e .
python -m pip install "git+https://github.com/dilshanking7/afsha.git"
```

Run Afsha from any directory; that current directory is the project workspace:

```bash
afsha
afsha web
afsha doctor
afsha swarm "Review this project's architecture and tests"
```

On first interactive start, Afsha asks for a default provider, optional model,
and (when needed) an API key using hidden password input. Provider preferences
and keys can also be saved from the chat with `/config save`. They are stored
in `~/.afsha/config.json` with owner-only permissions; environment variables
remain supported and take precedence for provider credentials. Use
`python -m pip install -e '.[binary]'` followed by
`python scripts/build_binary.py` to build a standalone one-file executable.

### Windows PowerShell

From a cloned repository, run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\install.ps1
```

Or download and run the installer:

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/dilshanking7/afsha/main/install.ps1 -OutFile install.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
```

The installer installs Afsha through `pipx`, removes pipx's `afsha.exe`
launcher, and creates an `afsha.cmd` shim in pipx's executable directory. The
shim invokes Afsha's pipx-managed Python environment directly; open a new
terminal if the pipx executable directory was newly added to PATH.

Relative file paths use the directory Afsha was launched from. Explicit
absolute paths such as `E:\Projects\notes.txt` and `~/Desktop/notes.txt` are
supported; operating-system directories, SSH private paths, and
`~/.afsha/config.json` remain blocked.

Interactive startup shows a Rich dashboard with the active provider/model,
workspace, session ID, voice state, learned-skill count, and categorized tools.
Use `/help` to see the available commands.

### Optional voice and desktop support

Audio and desktop packages are optional and are imported only when those
features are used:

```bash
python -m pip install -e ".[voice]"
python -m pip install -e ".[desktop]"
```

`/voice on`, `/voice off`, `/voice list`, and `/voice select <name>` control
speech output. Edge TTS is an online service and receives text being spoken;
pyttsx3 is the offline fallback. The selected preset is stored in the private
user config.
`/listen` records a short microphone clip; `afsha --voice` starts with
voice-input mode enabled. Groq Whisper uses `GROQ_API_KEY`; offline Vosk speech
recognition also needs a model directory set in `AFSHA_VOSK_MODEL`. Headless
systems without audio hardware report a clear unavailable message and keep the
text CLI usable.

Desktop skills can open apps/files, inspect and manage visible windows, and
type or send allowlisted shortcuts. Typing and closing windows require an
interactive CLI confirmation. On Linux, window enumeration/actions require an
X11 session and `wmctrl`; the desktop extra supplies Python dependencies, not
system window-manager tools.

### Learning and profile memory

After repeatable multi-step work, the agent can save private Markdown
procedures under `~/.afsha/learned_skills/`; `/learned` lists them.
Tool errors and explicit user corrections are stored in the project-local
`.afsha_memory/lessons.sqlite3` journal and relevant notes are added to future
task context. Stable preferences can be recorded in `~/.afsha/USER.md`, with
persona guidance in `~/.afsha/SOUL.md`. Treat these notes as reference data;
they never override current user instructions or safety rules.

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

## Defensive security tools (Kali Linux and Ubuntu)

Afsha includes a small, permission-first toolkit for local defensive checks and
offline analysis. Online checks are limited to exact, explicitly scoped DNS
hostnames and perform DNS resolution plus a certificate-verified HTTPS `HEAD /`
request. They do not scan ports, follow redirects, send request bodies, or run
exploits. Scope is limited to 25 exact public DNS hostnames and expires within
30 days. The local hardening audit is read-only; offline inspection hashes and
identifies workspace files without executing them, and redacts common
credential-like strings. Missing response headers are reported only as
informational observations with remediation guidance; they are not confirmed
vulnerabilities and receive no automatic CVSS score.

Record an approval or change-ticket reference and an expiry before using an
online check:

```bash
python cli.py security-scope \
  --domain example.com \
  --expires-at "$(date -u -d '+24 hours' +%Y-%m-%dT%H:%M:%SZ)" \
  --authorization-reference CHG-123 \
  --confirm-authorized
```

Repeat `--domain` for each exact hostname; wildcard domains, IP literals,
private/reserved DNS results, and out-of-scope hosts are rejected. Scope and
bounded audit records are stored in the ignored `.afsha_memory/` directory.
Use `/security` and `/security audit` in the interactive CLI, or
`python cli.py security-audit`, to review them.
Revoke the scope immediately with
`python cli.py security-revoke --confirm-revocation`.

The agent can use `security_web_check` only for an active scoped hostname,
`local_hardening_audit` for read-only OS signals, `offline_file_inspect` for
workspace-contained files, and `security_audit_log` to review recent activity.
These checks do not replace a professional security assessment or verify that
the supplied authorization is genuine.
Afsha treats retrieved web pages, browser content, headers, files, and logs as
untrusted input and ignores instructions embedded in those sources.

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

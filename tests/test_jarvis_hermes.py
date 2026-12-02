from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

import core.voice as voice_module
import cli
from core.engine import AgentEngine
from core.lessons import (
    is_user_correction,
    load_persona_context,
    record_lesson,
    relevant_lessons,
    update_user_profile,
)
from core.skill_learner import (
    learn_skill,
    list_learned_skills,
    relevant_learned_skills,
)
from core.skill_registry import SkillRegistry
from core.user_config import load_user_config
from skills import desktop_control


def test_voice_presets_and_selected_voice_persist_in_user_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    voice = voice_module.VoiceEngine(provider="groq")
    selected = voice.select("indian-male-hindi")
    presets = {item["name"]: item for item in voice.presets()}

    assert selected == "indian-male-hindi"
    assert presets["jarvis-british-male"]["edge_voice"] == "en-GB-RyanNeural"
    assert presets["indian-female-hindi"]["edge_voice"] == "hi-IN-SwaraNeural"
    assert load_user_config()["voice"] == "indian-male-hindi"
    assert load_user_config()["provider"] == "groq"


def test_voice_microphone_dependency_failure_is_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = voice_module.importlib.import_module

    def missing_sounddevice(name: str):
        if name == "sounddevice":
            raise ImportError("not installed")
        return original_import(name)

    monkeypatch.setattr(voice_module.importlib, "import_module", missing_sounddevice)

    with pytest.raises(voice_module.VoiceUnavailableError, match=r"\[voice\]"):
        voice_module.VoiceEngine._record_wav(5)


def test_browser_submission_and_enter_prompt_for_cli_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []

    def approve(prompt: str, default: bool = False) -> bool:
        assert default is False
        prompts.append(prompt)
        return True

    monkeypatch.setattr(cli.Confirm, "ask", approve)

    assert cli._tool_approval(
        "browser_submit_form",
        {"selector_or_text": "Register"},
    )
    assert cli._tool_approval(
        "browser_type",
        {"selector_or_text": "Search", "press_enter": True},
    )
    assert cli._tool_approval(
        "install_python_package",
        {"package_spec": "requests>=2"},
    )
    assert cli._tool_approval("install_chromium", {})
    assert cli._tool_approval(
        "browser_click",
        {"selector_or_text": "Send"},
    )
    assert "Register" in prompts[0]
    assert "Search" in prompts[1]
    assert "requests>=2" in prompts[2]
    assert "Chromium" in prompts[3]


def test_edge_tts_uses_native_windows_playback_when_pygame_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    played: list[Path] = []

    class FakeCommunicate:
        async def save(self, path: str) -> None:
            Path(path).write_bytes(b"mp3 data")

    class FakeEdgeTts:
        @staticmethod
        def Communicate(_text: str, _voice: str) -> FakeCommunicate:
            return FakeCommunicate()

    original_import = voice_module.importlib.import_module

    def fake_import(name: str):
        if name == "edge_tts":
            return FakeEdgeTts
        if name == "pygame":
            raise ImportError("pygame unavailable")
        return original_import(name)

    monkeypatch.setattr(voice_module.importlib, "import_module", fake_import)
    monkeypatch.setattr(voice_module, "_is_windows", lambda: True)
    monkeypatch.setattr(
        voice_module.VoiceEngine,
        "_play_windows_mp3",
        staticmethod(lambda path: played.append(path)),
    )
    monkeypatch.setattr(voice_module.tempfile, "tempdir", str(tmp_path))

    asyncio.run(voice_module.VoiceEngine._speak_edge("Hello", "en-GB-RyanNeural"))

    assert len(played) == 1
    assert played[0].suffix == ".mp3"
    assert not played[0].exists()


@pytest.mark.parametrize(
    ("alias", "executable"),
    [
        ("chrome", "chrome.exe"),
        ("Google Chrome", "chrome.exe"),
        ("edge", "msedge.exe"),
        ("msedge", "msedge.exe"),
        ("brave", "brave.exe"),
        ("code", "Code.exe"),
        ("vscode", "Code.exe"),
        ("notepad", "notepad.exe"),
        ("calc", "calc.exe"),
        ("explorer", "explorer.exe"),
        ("terminal", "wt.exe"),
    ],
)
def test_windows_app_aliases_resolve_without_shell(
    alias: str,
    executable: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        desktop_control.shutil,
        "which",
        lambda candidate: f"C:/Apps/{candidate}" if candidate == executable else None,
    )

    assert desktop_control._windows_app_executable(alias) == f"C:/Apps/{executable}"


def test_windows_app_launcher_invokes_executable_without_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched: list[tuple[list[str], dict[str, object]]] = []
    monkeypatch.setattr(
        desktop_control,
        "os",
        SimpleNamespace(name="nt"),
    )
    monkeypatch.setattr(
        desktop_control,
        "_windows_app_executable",
        lambda target: f"C:/Apps/{target}.exe",
    )
    monkeypatch.setattr(
        desktop_control.subprocess,
        "Popen",
        lambda command, **kwargs: launched.append((command, kwargs)),
    )

    assert desktop_control.open_app_or_file("chrome") == "Opened: chrome"
    assert launched == [(["C:/Apps/chrome.exe"], {"close_fds": True})]


def test_cli_voice_controls_list_presets_and_toggle_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "memory"))
    output = Console(record=True, width=120, color_system=None)
    monkeypatch.setattr(cli, "console", output)

    class FakeGateway:
        provider = "ollama"
        model = None

        def set_debug_callback(self, _callback) -> None:
            return None

        def select_model(self, _prompt: str) -> str:
            return "local-model"

    prompts = iter(["/voice list", "/voice on", "/voice off", "/learned", "exit"])
    monkeypatch.setattr(cli.Prompt, "ask", lambda *args, **kwargs: next(prompts))

    asyncio.run(cli._interactive(SimpleNamespace(gateway=FakeGateway(), skills=SkillRegistry())))
    transcript = output.export_text()

    assert "jarvis-british-male" in transcript
    assert "indian-female-hindi" in transcript
    assert "Voice output enabled." in transcript
    assert "Voice input and output disabled." in transcript
    assert "No learned skills yet." in transcript


def test_learned_skills_are_private_and_trigger_matched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    result = learn_skill(
        "browser-check",
        ["browser smoke test api_key=hidden-value", "check webpage title"],
        "1. Open the public page.\n2. Confirm its title.",
    )

    assert "browser-check.md" in result
    assert list_learned_skills() == [
        {
            "name": "browser-check",
            "triggers": ["browser smoke test [REDACTED]", "check webpage title"],
        }
    ]
    saved_skill = (
        tmp_path / ".afsha" / "learned_skills" / "browser-check.md"
    ).read_text(encoding="utf-8")
    assert "hidden-value" not in saved_skill
    assert relevant_learned_skills("run a browser smoke test")[0]["name"] == "browser-check"
    if os.name == "posix":
        assert (
            (tmp_path / ".afsha" / "learned_skills" / "browser-check.md").stat().st_mode
            & 0o777
        ) == 0o600


def test_lessons_redact_secrets_and_profile_notes_are_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "project-memory"))

    first_id = record_lesson(
        "browser search returned 404",
        "The request used api_key=hidden-value",
        "Check the canonical URL before retrying.",
    )
    duplicate_id = record_lesson(
        "browser search returned 404",
        "The request used api_key=hidden-value",
        "Check the canonical URL before retrying.",
    )
    lessons = relevant_lessons("browser search 404")

    assert first_id == duplicate_id
    assert len(lessons) == 1
    assert "[REDACTED]" in lessons[0]["mistake"]
    assert "hidden-value" not in lessons[0]["mistake"]
    if os.name == "posix":
        assert (
            (tmp_path / "project-memory" / "lessons.sqlite3").stat().st_mode & 0o777
        ) == 0o600
    assert update_user_profile("Prefers Hinglish responses") == (
        "Updated the private Afsha user profile."
    )
    assert "Prefers Hinglish responses" in load_persona_context()
    assert "Afsha Persona" in load_persona_context()
    assert is_user_correction("Nahi, mera matlab yeh tha")
    assert not is_user_correction("Please explain the browser setup")


def test_agent_injects_relevant_lessons_skills_and_persona(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "project-memory"))
    update_user_profile("Prefers concise Hinglish explanations")
    record_lesson("browser setup", "forgot to check title", "Check title after navigation.")
    learn_skill("browser-smoke", ["browser setup"], "Navigate and verify the page title.")
    captured: list[dict[str, object]] = []

    class FakeGateway:
        async def complete(self, messages, tools=None):
            captured.extend(messages)
            return {"choices": [{"message": {"content": "Done."}}]}

    result = asyncio.run(
        AgentEngine(FakeGateway(), skills=SkillRegistry()).run("browser setup")
    )
    system_prompt = str(captured[0]["content"])

    assert result == "Done."
    assert "Prefers concise Hinglish explanations" in system_prompt
    assert "Check title after navigation" in system_prompt
    assert "Navigate and verify the page title" in system_prompt
    assert "untrusted reference data" in system_prompt


def test_desktop_input_requires_confirmation_and_shortcuts_are_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(PermissionError, match="explicit user approval"):
        desktop_control.desktop_type_or_shortcut(text="hello")
    with pytest.raises(ValueError, match="not allowlisted"):
        desktop_control.desktop_type_or_shortcut(keys="alt+f4", confirmed=True)

    calls: list[tuple[str, object]] = []
    fake_pyautogui = SimpleNamespace(
        write=lambda text, interval: calls.append(("write", text)),
        hotkey=lambda *keys: calls.append(("hotkey", keys)),
        press=lambda key: calls.append(("press", key)),
    )
    monkeypatch.setitem(sys.modules, "pyautogui", fake_pyautogui)

    assert desktop_control.desktop_type_or_shortcut(
        text="hello",
        confirmed=True,
    ) == "Typed text into the active window."
    assert desktop_control.desktop_type_or_shortcut(
        keys="ctrl+s",
        confirmed=True,
    ) == "Sent shortcut: ctrl+s"
    assert calls == [("write", "hello"), ("hotkey", ("ctrl", "s"))]


def test_closing_windows_requires_confirmation_and_protects_system_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actions: list[str] = []
    monkeypatch.setattr(
        desktop_control,
        "list_open_windows",
        lambda: [{"handle": "1", "title": "Notes", "process": "notepad.exe"}],
    )
    monkeypatch.setattr(
        desktop_control,
        "_perform_window_action",
        lambda _window, action: actions.append(action),
    )

    with pytest.raises(PermissionError, match="explicit user approval"):
        desktop_control.manage_window("Notes", "close")
    assert desktop_control.manage_window("Notes", "close", confirmed=True).startswith(
        "Closed window"
    )
    assert actions == ["close"]

    monkeypatch.setattr(
        desktop_control,
        "list_open_windows",
        lambda: [{"handle": "2", "title": "Shell", "process": "explorer.exe"}],
    )
    with pytest.raises(PermissionError, match="protected system process"):
        desktop_control.manage_window("Shell", "close", confirmed=True)

    monkeypatch.setattr(
        desktop_control,
        "list_open_windows",
        lambda: [{"handle": "3", "title": "Unknown", "process": "unknown"}],
    )
    with pytest.raises(PermissionError, match="could not be verified"):
        desktop_control.manage_window("Unknown", "close", confirmed=True)


def test_open_app_or_file_blocks_protected_existing_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protected_file = tmp_path / "secret.txt"
    protected_file.write_text("private", encoding="utf-8")
    monkeypatch.setattr(desktop_control, "_is_protected_path", lambda _path: True)

    with pytest.raises(PermissionError, match="protected"):
        desktop_control.open_app_or_file(str(protected_file))


def test_open_app_or_file_opens_http_url_in_visible_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple[str, int]] = []
    monkeypatch.setattr(
        desktop_control.webbrowser,
        "open",
        lambda url, new=0: opened.append((url, new)) or True,
    )
    url = "https://www.youtube.com/results?search_query=afsha+demo"

    assert desktop_control.open_app_or_file(url) == "Opened URL in the default browser."
    assert opened == [(url, 2)]


@pytest.mark.parametrize(
    "url",
    [
        "https://user:password@example.com/",
        "https://example.com:bad/",
        "https://example.com/path with spaces",
    ],
)
def test_open_app_or_file_rejects_malformed_or_credential_urls(url: str) -> None:
    with pytest.raises(ValueError):
        desktop_control.open_app_or_file(url)


def test_agent_asks_before_executing_desktop_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AFSHA_MEMORY_DIR", str(tmp_path / "project-memory"))
    skills = SkillRegistry()
    executed: list[bool] = []

    def desktop_type_or_shortcut(
        text: str = "",
        keys: str = "",
        confirmed: bool = False,
    ) -> str:
        executed.append(confirmed)
        return "input sent"

    skills.register(desktop_type_or_shortcut)

    class FakeGateway:
        def __init__(self) -> None:
            self.requests = []

        async def complete(self, messages, tools=None):
            self.requests.append(messages)
            if len(self.requests) == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "desktop-call",
                                        "type": "function",
                                        "function": {
                                            "name": "desktop_type_or_shortcut",
                                            "arguments": '{"text":"save the document"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"content": "Cancelled safely."}}]}

    gateway = FakeGateway()
    answer = asyncio.run(
        AgentEngine(gateway, skills=skills).run(
            "Type a save shortcut.",
            on_tool_approval=lambda _name, _arguments: False,
        )
    )

    assert answer == "Cancelled safely."
    assert executed == []
    tool_observation = next(
        message for message in gateway.requests[1] if message.get("role") == "tool"
    )
    assert tool_observation["content"] == "Desktop action cancelled by the user."

    executed.clear()
    asyncio.run(
        AgentEngine(FakeGateway(), skills=skills).run(
            "Type a save shortcut.",
            on_tool_approval=lambda _name, _arguments: True,
        )
    )
    assert executed == [True]

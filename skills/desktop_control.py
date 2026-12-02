"""Explicitly requested, bounded desktop and window controls."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from core.skill_registry import register_skill
from skills.base_tools import _is_protected_path

_CRITICAL_PROCESSES = {
    "csrss.exe",
    "explorer.exe",
    "finder",
    "gnome-shell",
    "dock",
    "kernel_task",
    "kwin",
    "launchd",
    "loginwindow",
    "lsass.exe",
    "registry",
    "services.exe",
    "smss.exe",
    "system",
    "system events",
    "systemd",
    "plasmashell",
    "wininit.exe",
    "winlogon.exe",
    "windowserver",
}
_SAFE_SHORTCUTS: dict[str, tuple[str, ...]] = {
    "ctrl+a": ("ctrl", "a"),
    "ctrl+c": ("ctrl", "c"),
    "ctrl+f": ("ctrl", "f"),
    "ctrl+p": ("ctrl", "p"),
    "ctrl+s": ("ctrl", "s"),
    "ctrl+v": ("ctrl", "v"),
    "ctrl+y": ("ctrl", "y"),
    "ctrl+z": ("ctrl", "z"),
    "alt+tab": ("alt", "tab"),
    "media_play_pause": ("playpause",),
    "volume_up": ("volumeup",),
    "volume_down": ("volumedown",),
    "volume_mute": ("volumemute",),
}
_WINDOWS_APP_ALIASES = {
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "msedge": "msedge.exe",
    "brave": "brave.exe",
    "code": "Code.exe",
    "vscode": "Code.exe",
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "terminal": "wt.exe",
}
_WINDOWS_APP_INSTALLS: dict[str, tuple[tuple[str, str], ...]] = {
    "chrome.exe": (
        ("ProgramFiles", r"Google\Chrome\Application\chrome.exe"),
        ("ProgramFiles(x86)", r"Google\Chrome\Application\chrome.exe"),
        ("LOCALAPPDATA", r"Google\Chrome\Application\chrome.exe"),
    ),
    "msedge.exe": (
        ("ProgramFiles", r"Microsoft\Edge\Application\msedge.exe"),
        ("ProgramFiles(x86)", r"Microsoft\Edge\Application\msedge.exe"),
        ("LOCALAPPDATA", r"Microsoft\Edge\Application\msedge.exe"),
    ),
    "brave.exe": (
        ("ProgramFiles", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
        ("ProgramFiles(x86)", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
        ("LOCALAPPDATA", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
    ),
    "Code.exe": (
        ("ProgramFiles", r"Microsoft VS Code\Code.exe"),
        ("LOCALAPPDATA", r"Programs\Microsoft VS Code\Code.exe"),
    ),
    "notepad.exe": (("SystemRoot", r"System32\notepad.exe"),),
    "calc.exe": (("SystemRoot", r"System32\calc.exe"),),
    "explorer.exe": (("SystemRoot", "explorer.exe"),),
    "wt.exe": (("LOCALAPPDATA", r"Microsoft\WindowsApps\wt.exe"),),
}
_APPLE_SCRIPT_WINDOWS = """
on run argv
    set targetQuery to item 1 of argv
    tell application "System Events"
        set resultText to ""
        repeat with appProcess in (application processes whose background only is false)
            set processName to name of appProcess
            try
                repeat with appWindow in windows of appProcess
                    set windowTitle to name of appWindow
                    if windowTitle is not "" then
                        set resultText to resultText & processName & tab & windowTitle & linefeed
                    end if
                end repeat
            end try
        end repeat
        return resultText
    end tell
end run
"""
_APPLE_SCRIPT_ACTION = """
on run argv
    set targetQuery to item 1 of argv
    set requestedAction to item 2 of argv
    tell application "System Events"
        repeat with appProcess in (application processes whose background only is false)
            try
                repeat with appWindow in windows of appProcess
                    if (name of appWindow as text) contains targetQuery then
                        set frontmost of appProcess to true
                        if requestedAction is "minimize" then
                            set miniaturized of appWindow to true
                        else if requestedAction is "maximize" then
                            set zoomed of appWindow to true
                        else if requestedAction is "close" then
                            keystroke "w" using {command down}
                        end if
                        return "ok"
                    end if
                end repeat
            end try
        end repeat
    end tell
    error "No matching desktop window was found."
end run
"""


@register_skill
def open_app_or_file(target: str) -> str:
    """Open a specifically requested application or file with the system default.

    Args:
        target: Application name or file/folder path to open.
    """
    value = target.strip()
    if not value or len(value) > 2_048 or "\x00" in value:
        raise ValueError("Target must be a non-empty app name or path up to 2,048 characters.")
    if value.casefold().startswith(("http://", "https://")):
        parsed_url = urlsplit(value)
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.password is not None
            or any(character.isspace() or ord(character) < 32 for character in value)
        ):
            raise ValueError("Only valid HTTP(S) URLs without embedded credentials can be opened.")
        try:
            parsed_url.port
        except ValueError as error:
            raise ValueError("The URL contains an invalid port.") from error
        if not webbrowser.open(value, new=2):
            raise RuntimeError("The URL could not be opened in the default browser.")
        return "Opened URL in the default browser."
    path = Path(value).expanduser()
    if path.exists():
        resolved_path = path.resolve()
        if _is_protected_path(resolved_path):
            raise PermissionError(
                "Opening protected operating-system or credential paths is blocked."
            )
        if os.name == "nt":
            getattr(os, "startfile")(str(resolved_path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved_path)], close_fds=True)
        else:
            opener = shutil.which("xdg-open")
            if not opener:
                raise RuntimeError("xdg-open is required to open files on Linux.")
            subprocess.Popen([opener, str(resolved_path)], close_fds=True)
    elif os.name == "nt":
        subprocess.Popen([_windows_app_executable(value)], close_fds=True)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-a", value], close_fds=True)
    else:
        executable = shutil.which(value)
        if not executable:
            raise FileNotFoundError(f"Application was not found on PATH: {value}")
        subprocess.Popen([executable], close_fds=True)
    return f"Opened: {value}"


def _windows_app_executable(target: str) -> str:
    """Resolve a known Windows app alias without invoking a command shell."""
    executable = _WINDOWS_APP_ALIASES.get(target.casefold())
    if executable is None:
        return target
    located = shutil.which(executable)
    if located:
        return located
    for environment_name, relative_path in _WINDOWS_APP_INSTALLS.get(executable, ()):
        base_path = os.environ.get(environment_name)
        if base_path:
            candidate = Path(base_path) / relative_path
            if candidate.is_file():
                return str(candidate)
    raise FileNotFoundError(f"Windows application was not found: {target}")


@register_skill
def list_open_windows() -> list[dict[str, str]]:
    """List visible desktop window titles and their owning process names."""
    if os.name == "nt":
        return _windows_windows()
    if sys.platform == "darwin":
        return _mac_windows()
    if sys.platform.startswith("linux"):
        return _linux_windows()
    raise RuntimeError(f"Desktop window listing is unsupported on {sys.platform}.")


@register_skill
def manage_window(
    title_query: str,
    action: Literal["focus", "minimize", "maximize", "close"],
    confirmed: bool = False,
) -> str:
    """Focus, minimize, maximize, or safely close one uniquely matched window.

    Args:
        title_query: Case-insensitive substring identifying exactly one window.
        action: Window action; closing requires explicit user approval.
        confirmed: Set only after the interactive CLI explicitly approves closing.
    """
    query = title_query.strip()
    if not query or len(query) > 200:
        raise ValueError("Window title query must be 1-200 characters.")
    if action not in {"focus", "minimize", "maximize", "close"}:
        raise ValueError(f"Unsupported window action: {action}")
    windows = list_open_windows()
    matches = [
        window
        for window in windows
        if query.casefold() in window["title"].casefold()
    ]
    if not matches:
        raise LookupError(f"No open window matched {query!r}.")
    if len(matches) > 1:
        titles = ", ".join(window["title"] for window in matches[:5])
        raise ValueError(f"Window query is ambiguous; refine it. Matches: {titles}")
    window = matches[0]
    process_name = window["process"].casefold()
    if process_name in _CRITICAL_PROCESSES:
        raise PermissionError(f"Window belongs to a protected system process: {process_name}")
    if action == "close" and process_name == "unknown":
        raise PermissionError("Cannot safely close a window whose process could not be verified.")
    if action == "close" and not confirmed:
        raise PermissionError("Closing a desktop window requires explicit user approval.")
    _perform_window_action(window, action)
    past_tense = {
        "focus": "Focused",
        "minimize": "Minimized",
        "maximize": "Maximized",
        "close": "Closed",
    }[action]
    return f"{past_tense} window {window['title']!r} ({window['process']})."


@register_skill
def desktop_type_or_shortcut(
    text: str = "",
    keys: str = "",
    confirmed: bool = False,
) -> str:
    """Type into the active window or send an approved keyboard/media shortcut.

    Args:
        text: Text to type; leave empty when sending a shortcut.
        keys: Allowlisted shortcut such as ctrl+s, alt+tab, volume_up, or media_play_pause.
        confirmed: Set only after the interactive CLI explicitly approves desktop input.
    """
    if not confirmed:
        raise PermissionError("Desktop input requires explicit user approval.")
    if bool(text) == bool(keys.strip()):
        raise ValueError("Provide either text or one shortcut, but not both.")
    if text:
        if len(text) > 2_000 or "\x00" in text:
            raise ValueError("Desktop text must be 2,000 characters or fewer.")
    normalized_keys = keys.strip().casefold()
    shortcut = _SAFE_SHORTCUTS.get(normalized_keys) if normalized_keys else None
    if keys and shortcut is None:
        raise ValueError(
            f"Shortcut is not allowlisted. Allowed: {', '.join(_SAFE_SHORTCUTS)}"
        )
    try:
        pyautogui = __import__("pyautogui")
    except ImportError as error:
        raise RuntimeError("Desktop typing requires Afsha's [desktop] extra.") from error
    if text:
        _type_text(pyautogui, text)
        return "Typed text into the active window."
    if shortcut is None:
        raise ValueError("Shortcut is required.")
    if len(shortcut) == 1:
        pyautogui.press(shortcut[0])
    else:
        pyautogui.hotkey(*shortcut)
    return f"Sent shortcut: {normalized_keys}"


def _process_name(process_id: int) -> str:
    try:
        psutil = __import__("psutil")
    except ImportError as error:
        raise RuntimeError("Window process names require Afsha's [desktop] extra.") from error
    try:
        return psutil.Process(process_id).name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return "unknown"


def _windows_windows() -> list[dict[str, str]]:
    user32 = ctypes.windll.user32
    windows: list[dict[str, str]] = []
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def visit(handle: int, _context: int) -> bool:
        if not user32.IsWindowVisible(handle):
            return True
        length = user32.GetWindowTextLengthW(handle)
        if length <= 0:
            return True
        title_buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(handle, title_buffer, length + 1)
        process_id = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(process_id))
        windows.append(
            {
                "handle": str(handle),
                "title": title_buffer.value,
                "process": _process_name(process_id.value),
            }
        )
        return len(windows) < 200

    user32.EnumWindows(callback_type(visit), 0)
    return windows


def _linux_windows() -> list[dict[str, str]]:
    wmctrl = shutil.which("wmctrl")
    if not wmctrl:
        raise RuntimeError(
            "Window listing on Linux requires wmctrl and an active X11 session."
        )
    result = subprocess.run(
        [wmctrl, "-lp"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    windows: list[dict[str, str]] = []
    for line in result.stdout.splitlines()[:200]:
        fields = line.split(None, 4)
        if len(fields) == 5:
            try:
                process_id = int(fields[2])
            except ValueError:
                continue
            windows.append(
                {
                    "handle": fields[0],
                    "title": fields[4],
                    "process": _process_name(process_id),
                }
            )
    return windows


def _mac_windows() -> list[dict[str, str]]:
    osascript = shutil.which("osascript")
    if not osascript:
        raise RuntimeError("Window listing on macOS requires osascript.")
    result = subprocess.run(
        [osascript, "-e", _APPLE_SCRIPT_WINDOWS],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    windows = []
    for line in result.stdout.splitlines()[:200]:
        process, separator, title = line.partition("\t")
        if separator and title:
            windows.append({"handle": title, "title": title, "process": process})
    return windows


def _perform_window_action(
    window: dict[str, str],
    action: Literal["focus", "minimize", "maximize", "close"],
) -> None:
    if os.name == "nt":
        user32 = ctypes.windll.user32
        handle = int(window["handle"])
        if action == "focus":
            user32.ShowWindow(handle, 9)
            if not user32.SetForegroundWindow(handle):
                raise RuntimeError("Windows denied the request to focus that window.")
        elif action == "minimize":
            user32.ShowWindow(handle, 6)
        elif action == "maximize":
            user32.ShowWindow(handle, 3)
        else:
            user32.PostMessageW(handle, 0x0010, 0, 0)
        return
    if sys.platform.startswith("linux"):
        wmctrl = shutil.which("wmctrl")
        if not wmctrl:
            raise RuntimeError("Window actions on Linux require wmctrl and an active X11 session.")
        commands = {
            "focus": [wmctrl, "-ia", window["handle"]],
            "minimize": [wmctrl, "-ir", window["handle"], "-b", "add,hidden"],
            "maximize": [
                wmctrl,
                "-ir",
                window["handle"],
                "-b",
                "add,maximized_vert,maximized_horz",
            ],
            "close": [wmctrl, "-ic", window["handle"]],
        }
        subprocess.run(commands[action], check=True, capture_output=True, timeout=5)
        return
    if sys.platform == "darwin":
        osascript = shutil.which("osascript")
        if not osascript:
            raise RuntimeError("Window actions on macOS require osascript.")
        subprocess.run(
            [osascript, "-e", _APPLE_SCRIPT_ACTION, window["title"], action],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return
    raise RuntimeError(f"Desktop window actions are unsupported on {sys.platform}.")


def _type_text(pyautogui: Any, text: str) -> None:
    if text.isascii():
        pyautogui.write(text, interval=0.01)
        return
    try:
        pyperclip = __import__("pyperclip")
    except ImportError as error:
        raise RuntimeError(
            "Non-ASCII desktop typing requires pyperclip; install Afsha's [desktop] extra."
        ) from error
    original_clipboard = pyperclip.paste()
    try:
        pyperclip.copy(text)
        pyautogui.hotkey("command" if sys.platform == "darwin" else "ctrl", "v")
    finally:
        pyperclip.copy(original_clipboard)

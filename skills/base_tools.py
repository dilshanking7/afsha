"""Workspace-scoped filesystem and command-line skills."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
import re

from core.skill_registry import register_skill

MAX_OUTPUT_CHARS = 20_000
COMMAND_TIMEOUT_SECONDS = 30
_BLOCKED_COMMANDS = {
    "bash", "chmod", "chown", "cmd", "dd", "env", "mkfs", "mount", "mv",
    "node", "perl", "php", "poweroff", "powershell", "python", "python3",
    "reboot", "rm", "rmdir", "ruby", "sh", "shutdown", "sudo", "umount",
}
_BLOCKED_NETWORK_COMMANDS = {
    "curl", "nc", "ncat", "netcat", "scp", "sftp", "ssh", "telnet", "wget",
}
_SAFE_COMMANDS = {
    "cat", "find", "git", "grep", "head", "ls", "pwd", "pytest", "rg", "tail", "wc",
}
_SAFE_GIT_COMMANDS = {
    "branch", "diff", "log", "ls-files", "remote", "rev-parse", "show", "status",
}


def _workspace_root() -> Path:
    return Path.cwd().resolve()


def _workspace_path(path: str) -> Path:
    candidate = (_workspace_root() / path).resolve()
    try:
        candidate.relative_to(_workspace_root())
    except ValueError as error:
        raise ValueError("Path must remain inside the current workspace.") from error
    return candidate


@register_skill
def read_file(path: str) -> str:
    """Read a UTF-8 text file inside the current workspace.

    Args:
        path: Workspace-relative path of the file to read.
    """
    return _workspace_path(path).read_text(encoding="utf-8")


@register_skill
def write_file(path: str, content: str) -> str:
    """Write UTF-8 text to a file inside the current workspace.

    Args:
        path: Workspace-relative path of the file to write.
        content: Complete text content to write.
    """
    target = _workspace_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {target.relative_to(_workspace_root())}."


@register_skill
def list_dir(path: str = ".") -> list[str]:
    """List names in a workspace directory.

    Args:
        path: Workspace-relative directory path; defaults to the workspace root.
    """
    target = _workspace_path(path)
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    return sorted(entry.name + ("/" if entry.is_dir() else "") for entry in target.iterdir())


@register_skill
def run_shell(command: str | list[str]) -> dict[str, str | int]:
    """Run one non-destructive local command in the workspace without a shell.

    Args:
        command: A command string or argument array; shell operators are not supported.
    """
    if isinstance(command, list):
        if any(not isinstance(argument, str) for argument in command):
            raise TypeError("Command argument arrays may contain only strings.")
        command = shlex.join(command)
    elif not isinstance(command, str):
        raise TypeError("Command must be a string or a list of strings.")
    if any(ord(character) < 32 and character not in "\t" for character in command):
        raise ValueError("Control characters and multiline commands are not allowed.")
    try:
        arguments = shlex.split(command)
    except ValueError as error:
        raise ValueError(f"Invalid command syntax: {error}") from error
    if not arguments:
        raise ValueError("Command cannot be empty.")
    if re.search(r"&&|\|\||[;|&<>]", command):
        raise ValueError("Shell operators are not allowed; run one command at a time.")
    executable = Path(arguments[0]).name.lower()
    if executable in _BLOCKED_COMMANDS:
        raise ValueError(f"Command is blocked because it can modify or destroy the system: {executable}")
    if executable in _BLOCKED_NETWORK_COMMANDS:
        raise ValueError(f"Network command is blocked: {executable}")
    if executable not in _SAFE_COMMANDS:
        raise ValueError(f"Command is not on the safe allowlist: {executable}")
    if executable == "git" and (
        len(arguments) < 2 or arguments[1] not in _SAFE_GIT_COMMANDS
    ):
        raise ValueError(f"Git subcommand is not allowed: {arguments[1] if len(arguments) > 1 else ''}")
    if executable == "find" and any(
        argument in {"-delete", "-exec", "-execdir"} for argument in arguments
    ):
        raise ValueError("find mutation and execution actions are blocked.")
    if any(argument.startswith("/") or ".." in Path(argument).parts for argument in arguments[1:]):
        raise ValueError("Command arguments must not refer outside the current workspace.")
    if executable == "git" and arguments[1] == "remote" and len(arguments) > 2:
        raise ValueError("Only git remote -v is allowed.")
    if executable == "git" and arguments[1] == "branch" and any(
        argument.startswith("-") and argument not in {"-a", "-r", "--show-current"}
        for argument in arguments[2:]
    ):
        raise ValueError("Only read-only git branch options are allowed.")

    result = subprocess.run(
        arguments,
        cwd=_workspace_root(),
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout[:MAX_OUTPUT_CHARS],
        "stderr": result.stderr[:MAX_OUTPUT_CHARS],
    }

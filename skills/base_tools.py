"""Workspace-scoped filesystem and command-line skills."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path, PureWindowsPath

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


def _is_protected_windows_path(path: str) -> bool:
    normalized = path.replace("/", "\\")
    if normalized.startswith(("\\\\.\\", "\\\\?\\")):
        return True
    candidate = PureWindowsPath(normalized)
    if candidate.drive.startswith("\\\\"):
        return True
    parts = [part.casefold() for part in candidate.parts]
    blocked_root_names = {
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
    }
    if len(parts) > 1 and parts[1] in blocked_root_names:
        return True
    if ".ssh" in parts:
        return True
    return any(
        parts[index : index + 2] == [".afsha", "config.json"]
        for index in range(len(parts) - 1)
    )


def _is_protected_path(path: Path) -> bool:
    rendered = str(path)
    if re.match(r"^(?:[A-Za-z]:[\\/]|\\\\)", rendered):
        return _is_protected_windows_path(rendered)
    if any(
        path == Path(root) or Path(root) in path.parents
        for root in (
            "/etc",
            "/usr",
            "/bin",
            "/sbin",
            "/boot",
            "/dev",
            "/proc",
            "/sys",
            "/root",
        )
    ):
        return True
    parts = path.parts
    if ".ssh" in parts:
        return True
    return any(
        parts[index : index + 2] == (".afsha", "config.json")
        for index in range(len(parts) - 1)
    )


def _workspace_path(path: str) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Path must be a non-empty string.")
    normalized = os.path.expanduser(path.strip())
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", normalized):
        raise ValueError("Windows drive paths can only be accessed on Windows.")
    requested = Path(normalized)
    root = _workspace_root()
    candidate = (requested if requested.is_absolute() else root / requested).resolve()
    if not requested.is_absolute():
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "Relative paths must remain inside the current workspace."
            ) from error
    if _is_protected_path(candidate):
        raise PermissionError(
            "Access to protected operating-system or credential paths is blocked."
        )
    return candidate


@register_skill
def read_file(path: str) -> str:
    """Read a UTF-8 text file in the workspace or at an explicitly requested path.

    Args:
        path: Workspace-relative or explicit absolute path of the file to read.
    """
    return _workspace_path(path).read_text(encoding="utf-8")


@register_skill
def write_file(path: str, content: str) -> str:
    """Write UTF-8 text in the workspace or to an explicitly requested path.

    Args:
        path: Workspace-relative or explicit absolute path of the file to write.
        content: Complete text content to write.
    """
    target = _workspace_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    root = _workspace_root()
    display_path = target.relative_to(root) if target.is_relative_to(root) else target
    return f"Wrote {len(content)} characters to {display_path}."


@register_skill
def create_folder(path: str) -> str:
    """Create a folder in the workspace or at an explicitly requested absolute path.

    Args:
        path: Workspace-relative or explicit absolute path of the folder to create.
    """
    target = _workspace_path(path)
    target.mkdir(parents=True, exist_ok=True)
    return f"Folder ready: {target}"


@register_skill
def list_dir(path: str = ".") -> list[str]:
    """List names in the workspace or an explicitly requested directory.

    Args:
        path: Workspace-relative or explicit absolute directory path; empty uses the workspace.
    """
    if path == "":
        path = "."
    target = _workspace_path(path)
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    return sorted(entry.name + ("/" if entry.is_dir() else "") for entry in target.iterdir())


@register_skill
def project_overview(path: str = ".") -> dict[str, object]:
    """Summarize a project directory with bounded file and Python module information.

    Args:
        path: Workspace-relative or explicit absolute project directory.
    """
    target = _workspace_path(path or ".")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path or '.'}")

    directories: list[str] = []
    files: list[str] = []
    modules: list[dict[str, object]] = []
    ignored = {".git", ".venv", "node_modules", ".afsha_memory", "__pycache__", "dist", "build"}

    for entry in sorted(target.iterdir(), key=lambda item: item.name.casefold())[:200]:
        if entry.name in ignored:
            continue
        if entry.is_dir():
            directories.append(entry.name + "/")

    python_files: list[Path] = []
    for current, dirnames, filenames in os.walk(target, followlinks=False):
        dirnames[:] = [
            name for name in dirnames
            if name not in ignored and not (Path(current) / name).is_symlink()
        ]
        for filename in filenames:
            candidate = Path(current) / filename
            if filename.endswith(".py"):
                python_files.append(candidate)
        if len(python_files) >= 40:
            break

    for entry in sorted(python_files, key=lambda item: str(item).casefold())[:40]:
        if entry.is_symlink() or not entry.is_file() or _is_protected_path(entry.resolve()):
            continue
        try:
            lines = entry.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        symbols: list[str] = []
        imports: list[str] = []
        for line in lines[:500]:
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                imports.append(stripped[:160])
            elif re.match(r"^(?:async def|def|class) [A-Za-z_]", stripped):
                symbols.append(stripped[:160])
        modules.append(
            {
                "path": entry.relative_to(target).as_posix(),
                "imports": imports[:12],
                "symbols": symbols[:20],
            }
        )

    for entry in sorted(target.iterdir(), key=lambda item: item.name.casefold())[:200]:
        if entry.name not in ignored and entry.is_file():
            files.append(entry.name)
    return {
        "root": str(target),
        "directories": directories,
        "files": files,
        "python_modules": modules,
    }


@register_skill
def search_files(query: str, path: str = ".") -> list[str]:
    """Find file names or UTF-8 text contents containing a query.

    Args:
        query: Case-insensitive text to find in file names or contents.
        path: Workspace-relative or explicit absolute directory to search.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    target = _workspace_path(path or ".")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    search_term = query.casefold()
    matches: list[str] = []
    for current, directories, filenames in os.walk(target, followlinks=False):
        current_path = Path(current)
        directories[:] = [
            name
            for name in directories
            if not (current_path / name).is_symlink()
            and not _is_protected_path((current_path / name).resolve())
        ]
        for filename in filenames:
            candidate = current_path / filename
            if (
                candidate.is_symlink()
                or not candidate.is_file()
                or _is_protected_path(candidate.resolve())
            ):
                continue
            found = search_term in filename.casefold()
            if not found:
                try:
                    with candidate.open(encoding="utf-8") as file:
                        found = any(search_term in line.casefold() for line in file)
                except UnicodeDecodeError:
                    continue
            if found:
                matches.append(candidate.relative_to(target).as_posix())
    return sorted(matches)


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

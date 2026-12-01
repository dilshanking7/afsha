"""Workspace-bounded Git inspection and explicitly authorized changes."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from core.skill_registry import register_skill

MAX_DIFF_CHARS = 20_000
COMMAND_TIMEOUT = 30


def _git(arguments: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *arguments],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT,
        check=False,
    )
    if check and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"git {' '.join(arguments[:2])} failed: {detail}")
    return result


def _require_write_authorization(confirmed: bool) -> None:
    if os.getenv("AFSHA_ALLOW_GIT_WRITE") != "1":
        raise PermissionError("Set AFSHA_ALLOW_GIT_WRITE=1 to enable Git mutations.")
    if not confirmed:
        raise PermissionError("Set confirm=true after reviewing the proposed Git operation.")


def _workspace_paths(paths: list[str]) -> list[str]:
    root = Path.cwd().resolve()
    validated: list[str] = []
    for path in paths:
        candidate = Path(path)
        if candidate.is_absolute():
            raise ValueError("Git paths must be workspace-relative.")
        resolved = (root / candidate).resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as error:
            raise ValueError("Git paths must remain inside the current workspace.") from error
        validated.append(relative.as_posix())
    return validated


@register_skill
def git_status_diff() -> dict[str, str]:
    """Summarize the current branch, working tree, and tracked-file diff.

    Returns the short status and bounded unstaged and staged patches.
    """
    status = _git(["status", "--short", "--branch"])
    unstaged = _git(["diff", "--no-ext-diff", "--"])
    staged = _git(["diff", "--cached", "--no-ext-diff", "--"])
    return {
        "status": status.stdout[:MAX_DIFF_CHARS],
        "unstaged_diff": unstaged.stdout[:MAX_DIFF_CHARS],
        "staged_diff": staged.stdout[:MAX_DIFF_CHARS],
    }


@register_skill
def git_smart_commit(
    message: str,
    branch_name: str | None = None,
    paths: list[str] | None = None,
    confirm: bool = False,
) -> str:
    """Optionally create a branch and commit reviewed, explicitly staged changes.

    Args:
        message: A concise commit message.
        branch_name: Optional new branch name to create before committing.
        paths: Optional workspace-relative paths to stage; otherwise commit the index.
        confirm: Must be true and AFSHA_ALLOW_GIT_WRITE=1 must be set.
    """
    _require_write_authorization(confirm)
    if not message.strip() or len(message) > 200:
        raise ValueError("Commit message must contain 1 through 200 characters.")
    if paths:
        validated_paths = _workspace_paths(paths)
        _git(["add", "--", *validated_paths])
    staged = _git(["diff", "--cached", "--quiet"], check=False)
    if staged.returncode == 0:
        raise ValueError("There are no staged changes to commit.")
    if staged.returncode != 1:
        raise RuntimeError("Unable to determine staged Git changes.")
    staged_paths = _git(["diff", "--cached", "--name-only", "-z"]).stdout.split("\0")
    sensitive_names = {".env", "mcp_servers.json"}
    sensitive_suffixes = {".pem", ".key", ".p12", ".pfx"}
    for path in filter(None, staged_paths):
        candidate = Path(path)
        if (
            candidate.name in sensitive_names
            or candidate.name.startswith(".env.") and candidate.name != ".env.example"
            or ".afsha_memory" in candidate.parts
            or candidate.suffix.lower() in sensitive_suffixes
        ):
            raise PermissionError(f"Refusing to commit a sensitive path: {path}")
    if branch_name:
        if branch_name.startswith("-"):
            raise ValueError("Invalid branch name.")
        _git(["check-ref-format", "--branch", branch_name])
        _git(["switch", "-c", branch_name])
    _git(["commit", "-m", message.strip()])
    return _git(["rev-parse", "--short", "HEAD"]).stdout.strip()


@register_skill
def git_rollback(commit: str, confirm: bool = False) -> str:
    """Safely undo one existing commit by creating a new revert commit.

    Args:
        commit: The full or abbreviated hexadecimal commit hash to revert.
        confirm: Must be true and AFSHA_ALLOW_GIT_WRITE=1 must be set.
    """
    _require_write_authorization(confirm)
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
        raise ValueError("Provide a 7-to-40 character hexadecimal commit hash.")
    status = _git(["status", "--porcelain"])
    if status.stdout.strip():
        raise RuntimeError("Git rollback requires a clean working tree.")
    resolved = _git(["rev-parse", "--verify", f"{commit}^{{commit}}"]).stdout.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", resolved):
        raise RuntimeError("Git could not resolve the requested commit.")
    ancestry = _git(["merge-base", "--is-ancestor", resolved, "HEAD"], check=False)
    if ancestry.returncode:
        raise ValueError("Only commits in the current branch history can be reverted.")
    parents = _git(["rev-list", "--parents", "-n", "1", resolved]).stdout.split()
    if len(parents) != 2:
        raise ValueError("Merge commits are not supported by the safe rollback skill.")
    _git(["revert", "--no-edit", resolved])
    return f"Created revert commit for {resolved[:12]}."

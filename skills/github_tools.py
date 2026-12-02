"""Explicit, confirmation-gated GitHub repository creation tools."""

from __future__ import annotations

import re
import subprocess

from core.skill_registry import register_skill

MAX_NAME_LENGTH = 100
COMMAND_TIMEOUT_SECONDS = 60


def _validate_repo_name(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", name.strip()):
        raise ValueError(
            "Repository name must contain only letters, digits, dots, underscores, and hyphens."
        )
    normalized = name.strip()
    if len(normalized) > MAX_NAME_LENGTH:
        raise ValueError("Repository name must be 100 characters or fewer.")
    return normalized


@register_skill
def github_create_repo(
    name: str,
    private: bool = False,
    description: str = "",
    confirmed: bool = False,
) -> dict[str, object]:
    """Create a GitHub repository under the authenticated account after approval.

    Args:
        name: Repository name, such as afsha2.
        private: Whether to create a private repository.
        description: Optional repository description.
        confirmed: Set only after the user approves repository creation.
    """
    normalized_name = _validate_repo_name(name)
    if not confirmed:
        raise PermissionError("GitHub repository creation requires explicit user approval.")
    if len(description) > 500:
        raise ValueError("Repository description must be 500 characters or fewer.")

    check = subprocess.run(
        ["gh", "auth", "status"],
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )
    if check.returncode != 0:
        raise RuntimeError("GitHub CLI is not authenticated. Run gh auth login before creating a repo.")

    view = subprocess.run(
        ["gh", "repo", "view", f"dilshanking7/{normalized_name}", "--json", "url"],
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )
    if view.returncode == 0:
        raise FileExistsError(f"Repository dilshanking7/{normalized_name} already exists.")

    command = [
        "gh",
        "repo",
        "create",
        f"dilshanking7/{normalized_name}",
        "--private" if private else "--public",
    ]
    if description.strip():
        command.extend(["--description", description.strip()])

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise RuntimeError(details[-4_000:] or "GitHub repository creation failed.")

    url = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    return {
        "name": normalized_name,
        "owner": "dilshanking7",
        "private": private,
        "url": url,
    }

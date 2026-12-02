"""Check official Afsha releases and update the active Python environment."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import httpx

LATEST_RELEASE_URL = "https://api.github.com/repos/dilshanking7/afsha/releases/latest"
LATEST_COMMIT_URL = "https://api.github.com/repos/dilshanking7/afsha/commits/main"
SOURCE_URL = "git+https://github.com/dilshanking7/afsha.git"
UPDATE_TIMEOUT_SECONDS = 900
MAX_UPDATE_OUTPUT_CHARS = 4_000


def _version_parts(value: str) -> tuple[int, ...] | None:
    match = re.fullmatch(r"v?(\d+(?:\.\d+)*)(?:[-+].*)?", value.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _installed_commit() -> str | None:
    try:
        direct_url = distribution("afsha").read_text("direct_url.json")
        if direct_url:
            details = json.loads(direct_url)
            commit = details.get("vcs_info", {}).get("commit_id")
            if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit):
                return commit
    except (PackageNotFoundError, json.JSONDecodeError, AttributeError, TypeError):
        pass

    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", commit) else None


async def check_for_update(current_version: str, timeout: float = 2.0) -> str | None:
    """Return a newer official release tag, or None when none can be confirmed."""
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Afsha-update-check",
            },
        ) as client:
            response = await client.get(LATEST_RELEASE_URL)
            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError:
                    return None
                if not isinstance(payload, dict) or not isinstance(payload.get("tag_name"), str):
                    return None
                latest = payload["tag_name"]
                installed_parts = _version_parts(current_version)
                latest_parts = _version_parts(latest)
                if installed_parts is None or latest_parts is None:
                    return None
                width = max(len(installed_parts), len(latest_parts))
                installed_parts += (0,) * (width - len(installed_parts))
                latest_parts += (0,) * (width - len(latest_parts))
                return latest if latest_parts > installed_parts else None

            response = await client.get(LATEST_COMMIT_URL)
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("sha"), str):
        return None
    latest_commit = payload["sha"]
    installed_commit = _installed_commit()
    if (
        installed_commit
        and re.fullmatch(r"[0-9a-f]{40}", latest_commit)
        and latest_commit != installed_commit
    ):
        return f"main@{latest_commit[:12]}"
    return None


def install_afsha_update(confirmed: bool = False) -> str:
    """Upgrade Afsha from its official GitHub repository after confirmation."""
    if confirmed is not True:
        raise PermissionError("Updating Afsha requires explicit user confirmation.")
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--disable-pip-version-check",
                "--no-input",
                SOURCE_URL,
            ],
            capture_output=True,
            text=True,
            timeout=UPDATE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(
            f"Afsha update exceeded {UPDATE_TIMEOUT_SECONDS} seconds."
        ) from error
    output = "\n".join(
        part.strip() for part in (result.stdout, result.stderr) if part.strip()
    )
    if result.returncode != 0:
        raise RuntimeError(output[-MAX_UPDATE_OUTPUT_CHARS:] or "pip update failed.")
    return output[-MAX_UPDATE_OUTPUT_CHARS:] or "Afsha update installed. Restart Afsha to use it."
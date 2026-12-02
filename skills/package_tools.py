"""Bounded package installation skills."""

from __future__ import annotations

import re
import subprocess
import sys

from core.skill_registry import register_skill

_PACKAGE_SPEC = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
    r"(?:\[[A-Za-z0-9][A-Za-z0-9._,-]{0,127}\])?"
    r"(?:\s*(?:===|==|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9][A-Za-z0-9.*+!-]{0,63})?$"
)
INSTALL_TIMEOUT_SECONDS = 180
MAX_INSTALL_OUTPUT_CHARS = 4_000


@register_skill
def install_python_package(package_spec: str, confirmed: bool = False) -> str:
    """Install a Python package from PyPI using binary wheels after approval.

    Args:
        package_spec: Package name with an optional version constraint, such as "requests>=2".
        confirmed: Set only after interactive user approval.
    """
    if confirmed is not True:
        raise PermissionError("Installing a Python package requires explicit user approval.")
    if (
        not isinstance(package_spec, str)
        or len(package_spec) > 256
        or not _PACKAGE_SPEC.fullmatch(package_spec.strip())
    ):
        raise ValueError(
            "Use a PyPI package name with an optional version constraint; URLs, paths, "
            "and pip options are not allowed."
        )

    normalized_spec = package_spec.strip()
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--isolated",
        "--only-binary=:all:",
        "--disable-pip-version-check",
        "--no-input",
        "--index-url",
        "https://pypi.org/simple",
        normalized_spec,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=INSTALL_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(
            f"Package installation exceeded {INSTALL_TIMEOUT_SECONDS} seconds."
        ) from error

    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    if result.returncode != 0:
        details = output[-MAX_INSTALL_OUTPUT_CHARS:]
        raise RuntimeError(
            f"Could not install {normalized_spec} from PyPI. "
            f"{details or 'pip returned a non-zero exit status.'}"
        )
    details = output[-MAX_INSTALL_OUTPUT_CHARS:]
    return f"Installed {normalized_spec} in Afsha's Python environment.\n{details}".strip()
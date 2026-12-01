"""Explicit, expiring authorization scopes and bounded security audit logs."""

from __future__ import annotations

import ipaddress
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

MAX_SCOPE_DAYS = 30
MAX_SCOPE_HOSTS = 25
MAX_AUDIT_BYTES = 1_000_000
MAX_AUDIT_EVENTS = 1_000
_DOMAIN_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")


def _safe_field(value: str, limit: int) -> str:
    return re.sub(r"[\x00-\x1f\x7f]", " ", str(value))[:limit]


def _memory_directory() -> Path:
    root = Path.cwd().resolve()
    directory = (root / ".afsha_memory").resolve()
    try:
        directory.relative_to(root)
    except ValueError as error:
        raise ValueError("Security data directory must stay inside the workspace.") from error
    return directory


def scope_file_path() -> Path:
    return _memory_directory() / "security_scope.json"


def audit_file_path() -> Path:
    return _memory_directory() / "security_audit.jsonl"


def normalize_hostname(hostname: str) -> str:
    if not isinstance(hostname, str) or not hostname or len(hostname) > 253:
        raise ValueError("Provide a valid exact DNS hostname.")
    if any(character in hostname for character in "/\\:@?#[]*"):
        raise ValueError("Use an exact hostname only; URLs, ports, IPs, and wildcards are not allowed.")
    normalized = hostname.rstrip(".").encode("idna").decode("ascii").lower()
    labels = normalized.split(".")
    try:
        ipaddress.ip_address(normalized)
    except ValueError:
        pass
    else:
        raise ValueError("IP addresses are not accepted; configure exact DNS hostnames.")
    if (
        len(labels) < 2
        or len(normalized) > 253
        or any(not _DOMAIN_LABEL.fullmatch(label) for label in labels)
        or normalized in {"localhost", "localhost.localdomain"}
    ):
        raise ValueError("Provide an exact public DNS hostname, not a local name.")
    return normalized


def _parse_expiry(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("expires_at must be an ISO-8601 datetime with a timezone.")
    try:
        expiry = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("expires_at must be an ISO-8601 datetime with a timezone.") from error
    if expiry.tzinfo is None:
        raise ValueError("expires_at must include a timezone, such as +00:00 or Z.")
    return expiry.astimezone(timezone.utc)


def _read_scope() -> dict[str, Any]:
    path = scope_file_path()
    if path.is_symlink():
        raise PermissionError("Security scope file must not be a symbolic link.")
    try:
        scope = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise PermissionError(
            "No authorization scope is configured. Use `python cli.py security-scope` "
            "with exact domains, an expiry, and explicit confirmation."
        ) from error
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to read security authorization scope: {error}") from error
    if not isinstance(scope, dict) or not isinstance(scope.get("domains"), list):
        raise RuntimeError("Security authorization scope file has an invalid format.")
    return scope


def configure_security_scope(
    domains: list[str],
    expires_at: str,
    authorization_reference: str,
    confirmed: bool,
) -> dict[str, Any]:
    """Persist an explicit exact-host allowlist with a maximum 30-day expiry."""
    if not confirmed:
        raise PermissionError("Explicit --confirm-authorized confirmation is required.")
    if not isinstance(domains, list) or not domains or len(domains) > MAX_SCOPE_HOSTS:
        raise ValueError(f"Provide between 1 and {MAX_SCOPE_HOSTS} exact hostnames.")
    normalized_domains = sorted({normalize_hostname(host) for host in domains})
    expiry = _parse_expiry(expires_at)
    now = datetime.now(timezone.utc)
    if expiry <= now:
        raise ValueError("Authorization scope expiry must be in the future.")
    if expiry > now + timedelta(days=MAX_SCOPE_DAYS):
        raise ValueError(f"Authorization scope cannot exceed {MAX_SCOPE_DAYS} days.")
    reference = re.sub(r"\s+", " ", authorization_reference.strip())
    if not 3 <= len(reference) <= 128 or any(ord(char) < 32 for char in reference):
        raise ValueError("Provide a short authorization or change-ticket reference.")

    scope = {
        "domains": normalized_domains,
        "expires_at": expiry.isoformat(),
        "authorization_reference": reference,
        "configured_at": now.isoformat(),
    }
    path = scope_file_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    if path.is_symlink() or temporary_path.is_symlink():
        raise PermissionError("Security scope files must not be symbolic links.")
    descriptor = os.open(
        temporary_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(scope, file, ensure_ascii=True, indent=2)
        file.write("\n")
    os.replace(temporary_path, path)
    audit_security_event(
        "configure_scope",
        ",".join(normalized_domains),
        "confirmed",
        f"reference={reference}; expires={expiry.isoformat()}",
    )
    return scope


def revoke_security_scope(confirmed: bool) -> None:
    """Immediately remove the active scope after explicit operator confirmation."""
    if not confirmed:
        raise PermissionError("Explicit --confirm-revocation confirmation is required.")
    path = scope_file_path()
    path.unlink(missing_ok=True)
    audit_security_event("revoke_scope", "all configured hosts", "confirmed")


def require_authorized_host(hostname: str) -> str:
    """Return a normalized hostname only when an active exact-host scope allows it."""
    normalized = normalize_hostname(hostname)
    scope = _read_scope()
    domains = {normalize_hostname(host) for host in scope["domains"]}
    expiry = _parse_expiry(scope.get("expires_at", ""))
    if datetime.now(timezone.utc) >= expiry:
        raise PermissionError("Authorization scope has expired; configure a new scope.")
    if normalized not in domains:
        raise PermissionError(
            f"{normalized} is outside the exact-host authorization scope."
        )
    return normalized


def security_scope_status() -> dict[str, Any]:
    """Return current scope status without exposing the authorization reference."""
    try:
        scope = _read_scope()
    except PermissionError:
        return {"active": False, "domains": [], "expires_at": None}
    expiry = _parse_expiry(scope.get("expires_at", ""))
    domains = [normalize_hostname(host) for host in scope["domains"]]
    return {
        "active": datetime.now(timezone.utc) < expiry,
        "domains": domains,
        "expires_at": expiry.isoformat(),
    }


def audit_security_event(
    action: str,
    target: str,
    status: str,
    details: str = "",
) -> None:
    """Append a bounded event record without storing credentials or request bodies."""
    path = audit_file_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise PermissionError("Security audit log must not be a symbolic link.")
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": _safe_field(action, 64),
        "target": _safe_field(target, 253),
        "status": _safe_field(status, 32),
        "details": _safe_field(details, 500),
    }
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    if hasattr(os, "fchmod"):
        os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=True) + "\n")
    if path.stat().st_size <= MAX_AUDIT_BYTES:
        return
    lines = path.read_text(encoding="utf-8").splitlines()[-MAX_AUDIT_EVENTS:]
    temporary_path = path.with_suffix(".jsonl.tmp")
    if temporary_path.is_symlink():
        raise PermissionError("Security audit temporary file must not be a symbolic link.")
    descriptor = os.open(
        temporary_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    os.replace(temporary_path, path)


def read_security_audit(limit: int = 50) -> list[dict[str, Any]]:
    """Read recent, bounded audit records."""
    if not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200.")
    path = audit_file_path()
    if path.is_symlink():
        raise PermissionError("Security audit log must not be a symbolic link.")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    except FileNotFoundError:
        return []
    except OSError as error:
        raise RuntimeError(f"Unable to read security audit log: {error}") from error
    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records

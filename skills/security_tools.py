"""Permission-scoped, read-only security checks for local Linux systems and files."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import platform
import re
import shutil
import socket
import ssl
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.security_scope import (
    audit_security_event,
    read_security_audit,
    require_authorized_host,
    security_scope_status,
)
from core.skill_registry import register_skill

MAX_FILE_BYTES = 8_000_000
MAX_STRINGS = 40
MAX_HTTP_HEADER_BYTES = 16_384
_SAFE_HEADERS = {
    "content-security-policy",
    "strict-transport-security",
    "x-content-type-options",
    "x-frame-options",
}
_ELF_MACHINES = {
    3: "x86",
    8: "mips",
    20: "powerpc",
    21: "powerpc64",
    40: "arm",
    62: "x86_64",
    183: "aarch64",
    243: "riscv",
}
_PE_MACHINES = {
    0x014C: "x86",
    0x01C0: "arm",
    0x8664: "x86_64",
    0xAA64: "aarch64",
}
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Za-z0-9_-]*(?:api[_-]?key|access[_-]?token|token|password|secret|authorization))"
    r"(\s*[:=]\s*)(\S+)"
)
_SECRET_TOKEN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|"
    r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
)


def _resolve_public_addresses(
    hostname: str,
) -> list[tuple[int, tuple[Any, ...], str]]:
    try:
        results = socket.getaddrinfo(
            hostname,
            443,
            type=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
        )
    except OSError as error:
        raise RuntimeError(f"DNS resolution failed: {error}") from error
    resolved: dict[str, tuple[int, tuple[Any, ...], str]] = {}
    for family, _, _, _, sockaddr in results:
        address_text = str(sockaddr[0]).split("%", 1)[0]
        try:
            address = ipaddress.ip_address(address_text)
        except ValueError as error:
            raise RuntimeError("DNS returned an invalid IP address.") from error
        if not address.is_global:
            raise PermissionError(
                f"DNS resolved {hostname} to a non-public address; check was blocked."
            )
        resolved[address.compressed] = (family, sockaddr, address.compressed)
    if not resolved:
        raise RuntimeError("DNS returned no addresses.")
    return list(resolved.values())[:16]


def _https_head(
    hostname: str,
    family: int,
    sockaddr: tuple[Any, ...],
) -> dict[str, Any]:
    raw_socket = socket.socket(family, socket.SOCK_STREAM)
    raw_socket.settimeout(4.0)
    try:
        raw_socket.connect(sockaddr)
        with ssl.create_default_context().wrap_socket(
            raw_socket,
            server_hostname=hostname,
        ) as connection:
            request = (
                f"HEAD / HTTP/1.1\r\n"
                f"Host: {hostname}\r\n"
                "User-Agent: Afsha-ReadOnly-Security-Check/1.0\r\n"
                "Accept: */*\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            connection.sendall(request)
            response = bytearray()
            while len(response) < MAX_HTTP_HEADER_BYTES:
                chunk = connection.recv(
                    min(4096, MAX_HTTP_HEADER_BYTES - len(response))
                )
                if not chunk:
                    break
                response.extend(chunk)
                if b"\r\n\r\n" in response:
                    break
            header_bytes = bytes(response).split(b"\r\n\r\n", 1)[0]
            lines = header_bytes.decode("iso-8859-1").split("\r\n")
            status_parts = lines[0].split(" ", 2)
            if len(status_parts) < 2 or not status_parts[1].isdigit():
                raise RuntimeError("The web server returned an invalid HTTP status line.")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                name, separator, value = line.partition(":")
                key = name.strip().lower()
                if separator and key in _SAFE_HEADERS:
                    headers[key] = value.strip()[:500]
            certificate = connection.getpeercert()
            certificate_expiry = certificate.get("notAfter")
            return {
                "http_status": int(status_parts[1]),
                "tls_version": connection.version(),
                "cipher": connection.cipher()[0] if connection.cipher() else None,
                "certificate_not_after": certificate_expiry,
                "security_headers": headers,
                "security_headers_present": sorted(headers),
            }
    finally:
        raw_socket.close()


def _header_observations(headers: dict[str, str]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    checks = [
        (
            "strict-transport-security",
            "HSTS header not observed",
            "Enable HSTS only after confirming the site and intended subdomains are HTTPS-only.",
        ),
        (
            "content-security-policy",
            "Content Security Policy not observed",
            "Define a restrictive Content-Security-Policy based on the application's required resources.",
        ),
        (
            "x-content-type-options",
            "X-Content-Type-Options not observed",
            "Consider sending X-Content-Type-Options: nosniff for relevant responses.",
        ),
    ]
    for header, name, remediation in checks:
        if header not in headers:
            observations.append(
                {
                    "name": name,
                    "severity": "informational",
                    "cvss": None,
                    "status": "passive observation; not a confirmed vulnerability",
                    "evidence": f"HTTPS HEAD / response did not include {header}.",
                    "remediation": remediation,
                }
            )
    csp = headers.get("content-security-policy", "").lower()
    if "x-frame-options" not in headers and "frame-ancestors" not in csp:
        observations.append(
            {
                "name": "Framing protection not observed",
                "severity": "informational",
                "cvss": None,
                "status": "passive observation; not a confirmed vulnerability",
                "evidence": (
                    "HTTPS HEAD / response included neither X-Frame-Options nor a "
                    "Content-Security-Policy frame-ancestors directive."
                ),
                "remediation": (
                    "Set an appropriate CSP frame-ancestors directive; use "
                    "X-Frame-Options where legacy clients must be supported."
                ),
            }
        )
    return observations


def _workspace_file(path: str) -> Path:
    root = Path.cwd().resolve()
    target = (root / path).resolve(strict=True)
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError("Offline inspection is limited to files inside the workspace.") from error
    if not target.is_file():
        raise ValueError(f"Not a regular file: {path}")
    return target


def _redact_string(value: str) -> str:
    value = _SECRET_ASSIGNMENT.sub(r"\1\2[REDACTED]", value)
    return _SECRET_TOKEN.sub("[REDACTED]", value)


def _file_metadata(data: bytes) -> tuple[str, str]:
    if data.startswith(b"\x7fELF"):
        if len(data) < 20:
            return "ELF", "unknown"
        byte_order = "little" if data[5] == 1 else "big" if data[5] == 2 else ""
        if not byte_order:
            return "ELF", "unknown"
        machine = int.from_bytes(data[18:20], byte_order)
        architecture = _ELF_MACHINES.get(machine, f"ELF machine {machine}")
        return "ELF 64-bit" if data[4] == 2 else "ELF 32-bit", architecture
    if data.startswith(b"MZ"):
        if len(data) >= 0x40:
            pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
            if pe_offset + 6 <= len(data) and data[pe_offset : pe_offset + 4] == b"PE\0\0":
                machine = struct.unpack_from("<H", data, pe_offset + 4)[0]
                return "PE executable", _PE_MACHINES.get(
                    machine,
                    f"PE machine 0x{machine:04x}",
                )
        return "DOS/PE-style executable", "unknown"
    if data.startswith(b"PK\x03\x04"):
        return "ZIP archive", "not applicable"
    if b"\x00" not in data[:4096]:
        return "text or source file", "not applicable"
    return "binary data", "unknown"


@register_skill
def security_web_check(hostname: str) -> dict[str, Any]:
    """Run a read-only DNS, TLS, and HTTPS HEAD check on an explicitly scoped host.

    Args:
        hostname: Exact DNS hostname included in the active authorization scope.
    """
    try:
        host = require_authorized_host(hostname)
    except (PermissionError, ValueError, RuntimeError) as error:
        audit_security_event("web_check", str(hostname), "rejected", str(error))
        raise

    try:
        addresses = _resolve_public_addresses(host)
        failures: list[str] = []
        response: dict[str, Any] | None = None
        for family, sockaddr, _ in addresses[:3]:
            try:
                response = _https_head(host, family, sockaddr)
                break
            except (OSError, ssl.SSLError, RuntimeError) as error:
                failures.append(f"{type(error).__name__}: {error}")
        if response is None:
            raise RuntimeError(
                "HTTPS check failed for all attempted public addresses: "
                + "; ".join(failures)
            )
        result = {
            "hostname": host,
            "resolved_public_ips": [address for _, _, address in addresses],
            **response,
            "observations": _header_observations(response["security_headers"]),
            "assessment_limitations": [
                "Only DNS and one HTTPS HEAD / request were checked.",
                "No crawling, port scanning, exploit testing, or vulnerability confirmation was performed.",
                "Header absence on this response may not represent other routes or methods.",
            ],
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "request": "HEAD / over verified HTTPS; redirects are not followed",
        }
    except PermissionError as error:
        audit_security_event("web_check", host, "blocked", str(error))
        raise
    except (OSError, ssl.SSLError, RuntimeError) as error:
        audit_security_event("web_check", host, "failed", str(error))
        raise RuntimeError(f"Read-only security check failed: {error}") from error
    audit_security_event(
        "web_check",
        host,
        "complete",
        f"status={result['http_status']}; tls={result['tls_version']}",
    )
    return result


@register_skill
def local_hardening_audit() -> dict[str, Any]:
    """Report read-only Linux host-hardening signals without changing the system."""
    checks: list[dict[str, str]] = []
    system = platform.system()
    checks.append(
        {
            "check": "operating_system",
            "status": "info",
            "details": f"{system} {platform.release()}",
        }
    )
    if system == "Linux":
        try:
            release = platform.freedesktop_os_release()
            checks.append(
                {
                    "check": "distribution",
                    "status": "info",
                    "details": f"{release.get('NAME', 'Linux')} {release.get('VERSION_ID', '')}".strip(),
                }
            )
        except (OSError, ValueError):
            checks.append(
                {
                    "check": "distribution",
                    "status": "unknown",
                    "details": "OS release metadata is unavailable.",
                }
            )
        aslr_path = Path("/proc/sys/kernel/randomize_va_space")
        try:
            aslr = aslr_path.read_text(encoding="ascii").strip()
            checks.append(
                {
                    "check": "address_space_randomization",
                    "status": "pass" if aslr == "2" else "review",
                    "details": f"kernel setting is {aslr}; expected 2 for full randomization",
                }
            )
        except OSError:
            checks.append(
                {
                    "check": "address_space_randomization",
                    "status": "unknown",
                    "details": "Kernel setting is unavailable.",
                }
            )
        apparmor_path = Path("/sys/module/apparmor/parameters/enabled")
        try:
            apparmor = apparmor_path.read_text(encoding="ascii").strip()
            checks.append(
                {
                    "check": "apparmor",
                    "status": "pass" if apparmor.upper() == "Y" else "review",
                    "details": f"kernel reports AppArmor enabled={apparmor}",
                }
            )
        except OSError:
            checks.append(
                {
                    "check": "apparmor",
                    "status": "unknown",
                    "details": "AppArmor status is unavailable.",
                }
            )
        if hasattr(os, "geteuid"):
            is_root = os.geteuid() == 0
            checks.append(
                {
                    "check": "least_privilege",
                    "status": "review" if is_root else "pass",
                    "details": "Afsha is running as root." if is_root else "Afsha is not running as root.",
                }
            )
        ufw = shutil.which("ufw")
        if ufw is None:
            checks.append(
                {
                    "check": "ufw_firewall",
                    "status": "unknown",
                    "details": "UFW is not installed; firewall state was not inferred.",
                }
            )
        else:
            try:
                result = subprocess.run(
                    [ufw, "status"],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    check=False,
                )
                first_line = result.stdout.splitlines()[0].strip() if result.stdout else ""
                active = first_line.lower() == "status: active"
                known = first_line.lower() in {"status: active", "status: inactive"}
                checks.append(
                    {
                        "check": "ufw_firewall",
                        "status": "pass" if active else "review" if known else "unknown",
                        "details": first_line or result.stderr.strip()[:300] or "UFW returned no status.",
                    }
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                checks.append(
                    {
                        "check": "ufw_firewall",
                        "status": "unknown",
                        "details": f"Unable to read UFW status: {error}",
                    }
                )
    else:
        checks.append(
            {
                "check": "linux_hardening",
                "status": "not_applicable",
                "details": "Linux-specific checks were skipped.",
            }
        )
    report = {
        "read_only": True,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }
    audit_security_event(
        "local_hardening_audit",
        system,
        "complete",
        f"checks={len(checks)}",
    )
    return report


@register_skill
def offline_file_inspect(path: str) -> dict[str, Any]:
    """Hash and inspect metadata and printable strings without executing a workspace file.

    Args:
        path: Workspace-relative path to a file for offline static inspection.
    """
    target = _workspace_file(path)
    if target.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds the {MAX_FILE_BYTES}-byte inspection limit.")
    with target.open("rb") as file:
        data = file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds the {MAX_FILE_BYTES}-byte inspection limit.")
    size = len(data)
    file_type, architecture = _file_metadata(data)
    strings = [
        _redact_string(match.decode("ascii", errors="replace")[:200])
        for match in re.findall(rb"[\x20-\x7e]{4,}", data)
    ][:MAX_STRINGS]
    result = {
        "path": str(target.relative_to(Path.cwd().resolve())),
        "size_bytes": size,
        "sha256": hashlib.sha256(data).hexdigest(),
        "file_type": file_type,
        "architecture": architecture,
        "printable_strings": strings,
        "executed": False,
    }
    audit_security_event(
        "offline_file_inspect",
        result["path"],
        "complete",
        f"type={file_type}; bytes={size}",
    )
    return result


@register_skill
def security_audit_log(limit: int = 50) -> list[dict[str, Any]]:
    """Read recent bounded records from the local security audit log.

    Args:
        limit: Number of recent records to return, from 1 through 200.
    """
    return read_security_audit(limit)


@register_skill
def security_scope() -> dict[str, Any]:
    """Show whether a user-configured authorization scope is active."""
    return security_scope_status()

"""Read-only local storage analysis tools."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path, PureWindowsPath

from core.skill_registry import register_skill

MAX_ENTRIES = 250_000
SCAN_TIMEOUT_SECONDS = 90
MAX_RESULTS = 50
_SKIPPED_WINDOWS_DIRS = {
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "$recycle.bin",
    "system volume information",
}


def _human_size(size: int) -> str:
    value = float(max(size, 0))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def _validate_storage_path(path: str) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("A storage path is required.")
    candidate = Path(path.strip()).expanduser()
    if not candidate.is_absolute():
        raise ValueError("Storage paths must be explicit absolute paths.")
    if os.name == "nt":
        pure = PureWindowsPath(str(candidate))
        if pure.parts and pure.parts[0].startswith("\\\\"):
            raise PermissionError("Extended Windows device paths are blocked.")
    return candidate.resolve()


def _directory_size(root: Path, deadline: float) -> tuple[int, int, bool]:
    total = 0
    count = 0
    timed_out = False
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        if time.monotonic() >= deadline:
            timed_out = True
            break
        current_path = Path(current)
        dirnames[:] = [
            name
            for name in dirnames
            if name.casefold() not in _SKIPPED_WINDOWS_DIRS
            and not (current_path / name).is_symlink()
        ]
        for filename in filenames:
            count += 1
            if count > MAX_ENTRIES:
                timed_out = True
                break
            try:
                total += (current_path / filename).stat(follow_symlinks=False).st_size
            except (OSError, PermissionError):
                continue
        if timed_out:
            break
    return total, count, timed_out


@register_skill
def disk_usage(path: str, limit: int = 20) -> dict[str, object]:
    """Analyze local disk usage read-only and rank top folders and files.

    Args:
        path: Explicit absolute directory, such as C:\\ or C:\\Users\\HP.
        limit: Maximum number of folders/files to return, from 1 to 50.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_RESULTS:
        raise ValueError("Limit must be an integer from 1 to 50.")
    root = _validate_storage_path(path)
    if not root.exists():
        raise FileNotFoundError(f"Storage path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Storage path is not a directory: {root}")

    deadline = time.monotonic() + SCAN_TIMEOUT_SECONDS
    folders: list[dict[str, object]] = []
    top_files: list[dict[str, object]] = []
    timed_out = False
    entries_seen = 0

    for child in sorted(root.iterdir(), key=lambda item: item.name.casefold())[:MAX_RESULTS]:
        if child.name.casefold() in _SKIPPED_WINDOWS_DIRS:
            continue
        if child.is_symlink():
            continue
        if child.is_dir():
            size, count, child_timed_out = _directory_size(child, deadline)
            timed_out = timed_out or child_timed_out
            folders.append({"name": child.name, "size": size, "display_size": _human_size(size), "files": count})
        elif child.is_file():
            try:
                size = child.stat(follow_symlinks=False).st_size
            except (OSError, PermissionError):
                continue
            top_files.append({"name": child.name, "size": size, "display_size": _human_size(size)})
        entries_seen += 1
        if time.monotonic() >= deadline:
            timed_out = True
            break

    folders.sort(key=lambda item: int(item["size"]), reverse=True)
    top_files.sort(key=lambda item: int(item["size"]), reverse=True)

    total = shutil.disk_usage(str(root))
    return {
        "path": str(root),
        "platform": sys.platform,
        "drive_total": total.total,
        "drive_free": total.free,
        "drive_used": total.used,
        "drive_total_display": _human_size(total.total),
        "drive_free_display": _human_size(total.free),
        "drive_used_display": _human_size(total.used),
        "top_folders": folders[:limit],
        "top_files": top_files[:limit],
        "entries_seen": entries_seen,
        "timed_out": timed_out,
        "deleted_anything": False,
    }

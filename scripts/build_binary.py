"""Build a one-file Afsha executable with PyInstaller."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path


def main() -> int:
    if find_spec("PyInstaller") is None:
        print(
            "PyInstaller is not installed. Run: "
            f"{sys.executable} -m pip install -e '.[binary]'",
            file=sys.stderr,
        )
        return 1

    root = Path(__file__).resolve().parents[1]
    web_root = root / "web"
    if not (root / "cli.py").is_file() or not (web_root / "index.html").is_file():
        raise FileNotFoundError("Afsha CLI or web UI files are missing from the repository.")
    if not Path(sys.executable).is_file():
        raise FileNotFoundError(f"Python executable was not found: {sys.executable}")

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--noconfirm",
        "--clean",
        "--name",
        "afsha",
        "--specpath",
        str(root / "build" / "pyinstaller"),
        "--workpath",
        str(root / "build" / "pyinstaller" / "work"),
        "--distpath",
        str(root / "dist"),
        "--collect-all",
        "core",
        "--collect-all",
        "skills",
        "--collect-all",
        "playwright",
        "--add-data",
        f"{web_root}{os.pathsep}web",
        str(root / "cli.py"),
    ]
    subprocess.run(command, cwd=root, check=True)
    print(f"Built {root / 'dist' / ('afsha.exe' if os.name == 'nt' else 'afsha')}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())

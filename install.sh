#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="git+https://github.com/dilshanking7/afsha.git"
BIN_DIR="${PIPX_BIN_DIR:-$HOME/.local/bin}"

if command -v pipx >/dev/null 2>&1; then
    pipx install --force "$REPOSITORY"
    PIPX_VENV_DIR="$(pipx environment --value PIPX_LOCAL_VENVS)"
    AFSHA_PYTHON="$PIPX_VENV_DIR/afsha/bin/python"
    if [[ -z "${PIPX_BIN_DIR:-}" ]]; then
        BIN_DIR="$(pipx environment --value PIPX_BIN_DIR)"
    fi
else
    PYTHON_BIN="${PYTHON:-python3}"
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        printf 'Python executable not found: %s\n' "$PYTHON_BIN" >&2
        exit 1
    fi
    VENV_DIR="$HOME/.afsha/venv"
    mkdir -p "$HOME/.afsha" "$BIN_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/python" -m pip install --upgrade "$REPOSITORY"
    AFSHA_PYTHON="$VENV_DIR/bin/python"
    ln -sfn "$VENV_DIR/bin/afsha" "$BIN_DIR/afsha"
fi

"$AFSHA_PYTHON" -m playwright install chromium

if command -v afsha >/dev/null 2>&1; then
    printf 'Afsha installed: %s\n' "$(command -v afsha)"
    afsha --help
elif [[ -x "$BIN_DIR/afsha" ]]; then
    printf 'Afsha installed at %s/afsha, but that directory is not on PATH.\n' "$BIN_DIR"
    printf 'Add this to your shell profile: export PATH="%s:$PATH"\n' "$BIN_DIR"
else
    printf 'Afsha installation finished, but its executable was not found.\n' >&2
    exit 1
fi

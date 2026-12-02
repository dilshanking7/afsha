from __future__ import annotations

from types import SimpleNamespace

import pytest

from skills import github_tools, storage_tools


def test_github_create_repo_requires_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_run(*_args, **_kwargs):
        pytest.fail("GitHub CLI must not run without approval")

    monkeypatch.setattr(github_tools.subprocess, "run", unexpected_run)

    with pytest.raises(PermissionError, match="explicit user approval"):
        github_tools.github_create_repo("afsha2")


def test_github_create_repo_is_public_or_private_and_authenticated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs) -> SimpleNamespace:
        calls.append(command)
        if command[1:3] == ["auth", "status"]:
            return SimpleNamespace(returncode=0, stdout="Logged in", stderr="")
        if command[1:3] == ["repo", "view"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="Not found")
        return SimpleNamespace(returncode=0, stdout="https://github.com/dilshanking7/afsha2", stderr="")

    monkeypatch.setattr(github_tools.subprocess, "run", fake_run)

    result = github_tools.github_create_repo("afsha2", private=True, confirmed=True)

    assert result == {
        "name": "afsha2",
        "owner": "dilshanking7",
        "private": True,
        "url": "https://github.com/dilshanking7/afsha2",
    }
    create_command = next(command for command in calls if command[1:3] == ["repo", "create"])
    assert "--private" in create_command


def test_disk_usage_requires_absolute_path() -> None:
    with pytest.raises(ValueError, match="explicit absolute"):
        storage_tools.disk_usage(".")


def test_disk_usage_is_read_only(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage_tools.sys, "platform", "linux")
    (tmp_path / "small.txt").write_bytes(b"a" * 20)
    (tmp_path / "large.bin").write_bytes(b"b" * 200)

    result = storage_tools.disk_usage(str(tmp_path), limit=10)

    assert result["deleted_anything"] is False
    assert result["top_files"][0]["name"] == "large.bin"
    assert (tmp_path / "large.bin").exists()

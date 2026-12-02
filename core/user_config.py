"""Private per-user provider credentials and default preferences."""

from __future__ import annotations

import json
import os
import re
import stat
import ipaddress
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

_PROVIDERS = {"github", "gemini", "groq", "openrouter", "ollama", "custom"}
_MAX_KEY_LENGTH = 8_192
_MAX_MODEL_LENGTH = 200
_VOICE_PATTERN = re.compile(r"^[a-z0-9-]{2,64}$")


def user_config_path() -> Path:
    """Return the global per-user config path."""
    return Path.home() / ".afsha" / "config.json"


def validate_custom_base_url(value: str) -> str:
    """Allow HTTPS endpoints or HTTP loopback endpoints for local model servers."""
    if not isinstance(value, str) or not value or len(value) > 2_048:
        raise ValueError("Custom provider URL must be a non-empty URL up to 2,048 characters.")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise ValueError("Custom provider URL cannot contain whitespace or control characters.")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port
    except ValueError as error:
        raise ValueError("Custom provider URL is malformed.") from error
    if (
        not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Custom provider URL must not contain credentials, query, or fragment data.")
    local_host = hostname.casefold().rstrip(".") == "localhost"
    try:
        local_host = local_host or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        pass
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local_host):
        raise ValueError("Use HTTPS for remote providers; HTTP is allowed only for loopback hosts.")
    return value.rstrip("/")


def load_user_config() -> dict[str, Any]:
    """Load validated global preferences without exposing credential values."""
    path = user_config_path()
    if path.parent.is_symlink() or path.is_symlink():
        raise PermissionError("Afsha config must not be a symbolic link.")
    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {
            "provider": None,
            "model": None,
            "api_keys": {},
            "voice": None,
            "custom_base_url": None,
        }
    except OSError as error:
        raise RuntimeError(f"Unable to read Afsha user config: {error}") from error

    if os.name == "posix":
        path.chmod(0o600)
    try:
        raw = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ValueError(f"Afsha user config contains invalid JSON: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("Afsha user config must contain a JSON object.")

    provider = raw.get("provider")
    if provider is not None and (
        not isinstance(provider, str) or provider not in _PROVIDERS
    ):
        raise ValueError("Afsha user config contains an unsupported provider.")
    model = raw.get("model")
    if model is not None and (
        not isinstance(model, str) or len(model) > _MAX_MODEL_LENGTH
    ):
        raise ValueError("Afsha user config contains an invalid model preference.")
    voice = raw.get("voice")
    if voice is not None and (
        not isinstance(voice, str) or not _VOICE_PATTERN.fullmatch(voice)
    ):
        raise ValueError("Afsha user config contains an invalid voice preference.")
    custom_base_url = raw.get("custom_base_url")
    if custom_base_url is not None:
        if not isinstance(custom_base_url, str):
            raise ValueError("Afsha user config contains an invalid custom provider URL.")
        custom_base_url = validate_custom_base_url(custom_base_url)
    raw_keys = raw.get("api_keys", {})
    if not isinstance(raw_keys, dict):
        raise ValueError("Afsha user config api_keys must be an object.")
    api_keys: dict[str, str] = {}
    for name, value in raw_keys.items():
        if name not in _PROVIDERS or not isinstance(value, str):
            raise ValueError("Afsha user config contains an invalid API key entry.")
        token = value.strip()
        if token:
            if len(token) > _MAX_KEY_LENGTH or re.search(r"[\x00-\x1f\x7f]", token):
                raise ValueError("An API key in Afsha user config is invalid.")
            api_keys[name] = token
    return {
        "provider": provider,
        "model": model,
        "api_keys": api_keys,
        "voice": voice,
        "custom_base_url": custom_base_url,
    }


def save_user_config(
    provider: str,
    model: str | None,
    api_keys: Mapping[str, str] | None = None,
    voice: str | None = None,
    custom_base_url: str | None = None,
) -> Path:
    """Atomically save preferences and keys with owner-only permissions."""
    if provider not in _PROVIDERS:
        raise ValueError(f"Unsupported Afsha provider: {provider}")
    if model is not None and (not model.strip() or len(model) > _MAX_MODEL_LENGTH):
        raise ValueError("Model preference must be empty or at most 200 characters.")
    config = load_user_config()
    preferred_voice = voice if voice is not None else config.get("voice")
    if preferred_voice is not None and (
        not isinstance(preferred_voice, str)
        or not _VOICE_PATTERN.fullmatch(preferred_voice)
    ):
        raise ValueError("Voice preference must use a supported preset name.")
    preferred_custom_base_url = (
        validate_custom_base_url(custom_base_url)
        if custom_base_url is not None
        else config.get("custom_base_url")
    )
    merged_keys = dict(config["api_keys"])
    for name, value in (api_keys or {}).items():
        if name not in _PROVIDERS:
            raise ValueError(f"Unsupported provider for API key: {name}")
        if not isinstance(value, str):
            raise TypeError("API key values must be strings.")
        token = value.strip()
        if len(token) > _MAX_KEY_LENGTH:
            raise ValueError("API key exceeds the 8,192-character limit.")
        if token:
            merged_keys[name] = token
    contents = {
        "provider": provider,
        "model": model.strip() if model else None,
        "api_keys": merged_keys,
        "voice": preferred_voice,
        "custom_base_url": preferred_custom_base_url,
    }

    path = user_config_path()
    if path.parent.is_symlink():
        raise PermissionError("Afsha config directory must not be a symbolic link.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        path.parent.chmod(0o700)
    temporary_path = path.with_suffix(".json.tmp")
    if path.is_symlink() or temporary_path.is_symlink():
        raise PermissionError("Afsha config files must not be symbolic links.")
    descriptor = os.open(
        temporary_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    if hasattr(os, "fchmod"):
        os.fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(contents, file, ensure_ascii=True, indent=2)
        file.write("\n")
    os.replace(temporary_path, path)
    if os.name == "posix":
        path.chmod(0o600)
    return path


def provider_api_key(provider: str, config: Mapping[str, Any] | None = None) -> str | None:
    """Return the saved key for a provider, if present."""
    loaded = config if config is not None else load_user_config()
    api_keys = loaded.get("api_keys", {})
    value = api_keys.get(provider) if isinstance(api_keys, Mapping) else None
    return value if isinstance(value, str) and value else None


def config_has_credentials(config: Mapping[str, Any]) -> bool:
    """Return whether the user config contains at least one saved API key."""
    api_keys = config.get("api_keys", {})
    return isinstance(api_keys, Mapping) and any(
        isinstance(value, str) and bool(value) for value in api_keys.values()
    )


def validate_api_key(value: str) -> str:
    """Validate a key collected by the first-run wizard."""
    token = value.strip()
    if not token:
        raise ValueError("API key cannot be empty.")
    if len(token) > _MAX_KEY_LENGTH or re.search(r"[\x00-\x1f\x7f]", token):
        raise ValueError("API key contains invalid characters or exceeds the size limit.")
    return token

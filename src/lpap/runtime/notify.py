"""Notifications via tocsin. Silent no-op without credentials or package."""

from __future__ import annotations

from typing import Any

SOURCE = "lpap"


def _client() -> Any | None:
    try:
        import tocsin
    except ImportError:
        return None
    # from_env, not load(): training secrets live in the process environment
    # (inject-secrets.sh), and load() would pick up a local secrets.toml during tests.
    return tocsin.Tocsin.from_env(source=SOURCE)


def enabled() -> bool:
    client = _client()
    return bool(client is not None and client.backends)


def send(title: str, message: str, *, priority: int = 0) -> bool:
    """Return ``True`` when at least one backend accepted the message. Never raises."""
    client = _client()
    if client is None:
        return False
    results = client.send(title, message, priority=priority)
    return bool(results) and results.ok

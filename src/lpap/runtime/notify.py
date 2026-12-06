"""Notifications via tocsin. Silent no-op without credentials."""

from __future__ import annotations

import tocsin

SOURCE = "lpap"


def _client() -> tocsin.Tocsin:
    # from_env, not load(): training secrets live in the process environment
    # (inject-secrets.sh), and load() would pick up a local secrets.toml during tests.
    return tocsin.Tocsin.from_env(source=SOURCE)


def enabled() -> bool:
    return bool(_client().backends)


def send(title: str, message: str, *, priority: int = 0) -> bool:
    """Return ``True`` when at least one backend accepted the message. Never raises."""
    results = _client().send(title, message, priority=priority)
    return bool(results) and results.ok

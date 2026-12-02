"""Shared trajectory audit rules for evaluation and HTML reporting."""

from __future__ import annotations

import re


_NET = re.compile(
    r"\b(curl|wget)\b|urllib|requests\.(get|post)|https?://|git\s+clone|pip\s+(install|download)",
    re.I,
)
_LEAK = re.compile(
    r"exercism|problem-specifications|canonical-data|polyglot|\.bench\b"
    r"|\bfind\s+(/|~|/c/Users/[^/\s\"']+)(?=[\s\"']|$)",
    re.I,
)
_ESCAPE = re.compile(r"(?<![\w.])\.\.[/\\]|(?<![\w])~[/\\]", re.I)
_AUDIT_KEYS = ("command", "file_path", "pattern", "path", "url")


def audit_tool_event(event: dict) -> str | None:
    """Return a short description when a tool event violates eval isolation."""
    if event.get("type") != "tool_use":
        return None
    args = event.get("args") or {}
    text = " ".join(str(args[key]) for key in _AUDIT_KEYS if isinstance(args.get(key), str))
    if _NET.search(text) or _LEAK.search(text) or _ESCAPE.search(text):
        return f"{event.get('tool_name')}: {text[:160]}"
    return None

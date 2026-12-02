"""Runtime loop detection for the agent tool-call cycle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


EDIT_TOOLS = {"EditFile", "WriteFile"}


@dataclass(frozen=True)
class LoopGuardDecision:
    """A detector intervention returned to the agent loop."""

    reason: str
    action: str
    message: str
    tool_name: str
    arguments: dict[str, Any]
    file_path: str = ""


class LoopDetector:
    """Detect consecutive repeated calls and repeated failed edits.

    The first incident blocks the offending call and asks the model to change
    approach. A later incident opens the circuit breaker so a genuinely stuck
    run cannot continue consuming tokens indefinitely.
    """

    def __init__(
        self,
        repeated_call_limit: int = 3,
        failed_edit_limit: int = 3,
        max_hints: int = 1,
    ) -> None:
        if repeated_call_limit < 2 or failed_edit_limit < 2:
            raise ValueError("loop guard thresholds must be at least 2")
        if max_hints < 0:
            raise ValueError("max_hints must be non-negative")
        self.repeated_call_limit = repeated_call_limit
        self.failed_edit_limit = failed_edit_limit
        self.max_hints = max_hints
        self._last_signature = ""
        self._repeat_count = 0
        self._last_failed_edit_path = ""
        self._failed_edit_count = 0
        self._interventions = 0

    def reset(self) -> None:
        """Start a fresh user run without carrying streaks across prompts."""
        self._last_signature = ""
        self._repeat_count = 0
        self._last_failed_edit_path = ""
        self._failed_edit_count = 0
        self._interventions = 0

    @staticmethod
    def _signature(tool_name: str, arguments: dict[str, Any]) -> str:
        return f"{tool_name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(',', ':'))}"

    @staticmethod
    def _file_path(arguments: dict[str, Any]) -> str:
        return str(arguments.get("file_path") or arguments.get("path") or "")

    def observe_tool_call(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> LoopGuardDecision | None:
        signature = self._signature(tool_name, arguments)
        if signature == self._last_signature:
            self._repeat_count += 1
        else:
            self._last_signature = signature
            self._repeat_count = 1

        if self._repeat_count < self.repeated_call_limit:
            return None

        self._last_signature = ""
        self._repeat_count = 0
        return self._decision(
            reason="repeated_tool_call",
            tool_name=tool_name,
            arguments=arguments,
            file_path=self._file_path(arguments),
        )

    def observe_tool_result(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        is_error: bool,
    ) -> LoopGuardDecision | None:
        path = self._file_path(arguments)
        if tool_name not in EDIT_TOOLS or not is_error or not path:
            self._last_failed_edit_path = ""
            self._failed_edit_count = 0
            return None

        if path == self._last_failed_edit_path:
            self._failed_edit_count += 1
        else:
            self._last_failed_edit_path = path
            self._failed_edit_count = 1

        if self._failed_edit_count < self.failed_edit_limit:
            return None

        self._last_failed_edit_path = ""
        self._failed_edit_count = 0
        return self._decision(
            reason="repeated_failed_edit",
            tool_name=tool_name,
            arguments=arguments,
            file_path=path,
        )

    def _decision(
        self,
        *,
        reason: str,
        tool_name: str,
        arguments: dict[str, Any],
        file_path: str,
    ) -> LoopGuardDecision:
        self._interventions += 1
        action = "hint" if self._interventions <= self.max_hints else "break"
        if reason == "repeated_failed_edit":
            detail = f"editing {file_path!r} has failed repeatedly"
        else:
            detail = f"the same {tool_name} call was repeated without progress"
        if action == "hint":
            message = (
                f"Loop guard noticed that {detail}. The repeated action was blocked. "
                "Please inspect the latest result, verify your assumptions, and try a different approach."
            )
        else:
            message = (
                f"Loop guard opened the circuit because {detail} after an earlier warning. "
                "The run has been stopped to avoid wasting tokens."
            )
        return LoopGuardDecision(
            reason=reason,
            action=action,
            message=message,
            tool_name=tool_name,
            arguments=dict(arguments),
            file_path=file_path,
        )

from __future__ import annotations

from typing import Any, AsyncIterator

import pytest

from cabbagecode.agent import Agent, ErrorEvent, LoopComplete, LoopGuardTriggered, ToolResultEvent
from cabbagecode.client import LLMClient
from cabbagecode.context.loop_guard import LoopDetector
from cabbagecode.conversation import ConversationManager
from cabbagecode.tools import create_default_registry
from cabbagecode.tools.base import StreamEnd, StreamEvent, TextDelta, ToolCallComplete


class ScriptedClient(LLMClient):
    def __init__(self, responses: list[list[StreamEvent]]) -> None:
        self.responses = responses
        self.calls = 0

    async def stream(
        self, conversation: ConversationManager, system: str = "", tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[StreamEvent]:
        response = self.responses[self.calls]
        self.calls += 1
        for event in response:
            yield event


def _tool_turn(tool_id: str) -> list[StreamEvent]:
    return [
        ToolCallComplete(tool_id, "Glob", {"pattern": "*.py"}),
        StreamEnd("tool_use", input_tokens=2, output_tokens=1),
    ]


def test_loop_detector_repeated_calls_and_failed_edits() -> None:
    detector = LoopDetector(repeated_call_limit=3, failed_edit_limit=3, max_hints=1)
    assert detector.observe_tool_call("ReadFile", {"file_path": "a.py"}) is None
    assert detector.observe_tool_call("ReadFile", {"file_path": "a.py"}) is None
    repeated = detector.observe_tool_call("ReadFile", {"file_path": "a.py"})
    assert repeated is not None
    assert repeated.reason == "repeated_tool_call" and repeated.action == "hint"

    assert detector.observe_tool_result("EditFile", {"file_path": "b.py", "old": "1"}, is_error=True) is None
    assert detector.observe_tool_result("EditFile", {"file_path": "b.py", "old": "2"}, is_error=True) is None
    failed = detector.observe_tool_result("EditFile", {"file_path": "b.py", "old": "3"}, is_error=True)
    assert failed is not None
    assert failed.reason == "repeated_failed_edit" and failed.action == "break"


@pytest.mark.asyncio
async def test_agent_blocks_third_identical_call_and_injects_hint(tmp_path) -> None:
    client = ScriptedClient([
        _tool_turn("t1"),
        _tool_turn("t2"),
        _tool_turn("t3"),
        [TextDelta("changed approach"), StreamEnd("end_turn", input_tokens=2, output_tokens=1)],
    ])
    agent = Agent(client, create_default_registry(), "anthropic", work_dir=str(tmp_path))
    conversation = ConversationManager()
    conversation.add_user_message("find python files")

    events = [event async for event in agent.run(conversation)]
    guard = [event for event in events if isinstance(event, LoopGuardTriggered)]
    results = [event for event in events if isinstance(event, ToolResultEvent)]

    assert len(guard) == 1 and guard[0].action == "hint"
    assert len(results) == 3 and results[-1].is_error
    assert "Loop guard blocked" in results[-1].output
    assert any(isinstance(event, LoopComplete) for event in events)
    assert any("Please inspect" in str(message) for message in conversation.history)


@pytest.mark.asyncio
async def test_agent_opens_circuit_after_second_loop_incident(tmp_path) -> None:
    client = ScriptedClient([_tool_turn(f"t{i}") for i in range(1, 7)])
    agent = Agent(client, create_default_registry(), "anthropic", work_dir=str(tmp_path))
    conversation = ConversationManager()
    conversation.add_user_message("keep searching")

    events = [event async for event in agent.run(conversation)]
    guard = [event for event in events if isinstance(event, LoopGuardTriggered)]

    assert [event.action for event in guard] == ["hint", "break"]
    assert any(isinstance(event, ErrorEvent) and "circuit" in event.message for event in events)
    assert not any(isinstance(event, LoopComplete) for event in events)
    assert client.calls == 6

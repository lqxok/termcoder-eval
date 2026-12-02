from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import pytest

from cabbagecode import client as client_mod
from cabbagecode.__main__ import BUDGET_EXIT_CODE, _run_prompt
from cabbagecode.agent import Agent, BudgetExceeded, CompactNotification, LoopComplete
from cabbagecode.budget import BudgetGuard, BudgetLimitReached, parse_price_spec
from cabbagecode.client import BudgetedClient, LLMClient
from cabbagecode.config import load_config
from cabbagecode.conversation import ConversationManager
from cabbagecode.hooks import HookEngine
from cabbagecode.permissions import PermissionMode
from cabbagecode.teams.manager import TeamManager
from cabbagecode.tools import create_default_registry
from cabbagecode.tools.base import StreamEnd, StreamEvent, TextDelta, ToolCallComplete
from cabbagecode.validator import ConfigError, validate_budget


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


def test_budget_guard_counts_all_usage_and_cost_classes() -> None:
    prices = parse_price_spec("input=2,output=10,cache_read=0.2,cache_creation=3")
    guard = BudgetGuard(max_tokens=1_000, max_cost=1.0, prices=prices)
    decision = guard.check(400, 100, 450, 50)
    assert decision is not None and decision.kind == "tokens"
    assert decision.total_tokens == 1_000
    assert guard.estimated_cost(400, 100, 450, 50) == pytest.approx(0.00204)

    cost_guard = BudgetGuard(max_cost=0.002, prices=prices)
    assert cost_guard.check(400, 100, 450, 50).kind == "cost"


def test_budget_config_validation() -> None:
    validated = validate_budget({
        "max_tokens": 2000,
        "max_cost": 0.5,
        "prices": {"input": 2, "output": 8, "cache_read": 0.2},
    })
    assert validated["max_tokens"] == 2000
    assert validated["prices"]["input_tokens"] == 2.0
    with pytest.raises(ConfigError):
        validate_budget({"max_tokens": -1})
    with pytest.raises(ConfigError):
        validate_budget({"max_cost": 1, "prices": {}})
    for value in (float("nan"), float("inf")):
        with pytest.raises(ConfigError):
            validate_budget({"max_cost": value})
        with pytest.raises(ValueError):
            parse_price_spec(f"input={value}")


def test_budget_loads_from_config_file(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "providers:\n  - name: fake\n    protocol: anthropic\n    base_url: http://localhost\n"
        "    model: fake\nbudget:\n  max_tokens: 321\n  max_cost: 0.25\n"
        "  prices:\n    input: 2\n    output: 8\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.budget.max_tokens == 321
    assert config.budget.max_cost == 0.25
    assert config.budget.prices == {"input_tokens": 2.0, "output_tokens": 8.0}


@pytest.mark.asyncio
async def test_agent_budget_stops_before_another_model_round(tmp_path) -> None:
    target = tmp_path / "skipped.txt"
    client = ScriptedClient([
        [
            ToolCallComplete("t1", "WriteFile", {"file_path": str(target), "content": "hi"}),
            StreamEnd("tool_use", input_tokens=8, output_tokens=4),
        ],
        [TextDelta("should not run"), StreamEnd("end_turn", input_tokens=1, output_tokens=1)],
    ])
    agent = Agent(
        client,
        create_default_registry(),
        "anthropic",
        work_dir=str(tmp_path),
        budget_guard=BudgetGuard(max_tokens=10),
    )
    conversation = ConversationManager()
    conversation.add_user_message("scan")

    events = [event async for event in agent.run(conversation)]
    exceeded = [event for event in events if isinstance(event, BudgetExceeded)]
    assert len(exceeded) == 1 and exceeded[0].actual == 12
    assert client.calls == 1
    assert not target.exists()
    assert conversation.history[-1].tool_results[0].is_error
    assert not any(isinstance(event, LoopComplete) for event in events)


def _setup_print_mode(tmp_path, monkeypatch, client_for_model):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".cabbagecode").mkdir()
    (tmp_path / ".cabbagecode" / "config.yaml").write_text(
        "providers:\n  - name: fake\n    protocol: anthropic\n    base_url: http://127.0.0.1:9\n"
        "    api_key: x\n    model: fake-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(client_mod, "create_client", lambda provider: client_for_model(provider.model))

    async def no_fetch(provider):
        return None

    monkeypatch.setattr(client_mod, "resolve_context_window", no_fetch)
    return load_config()


def _events(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_print_mode_budget_event_and_exit_code(tmp_path, monkeypatch, capsys) -> None:
    client = ScriptedClient([[TextDelta("partial"), StreamEnd("end_turn", input_tokens=7, output_tokens=4)]])
    config = _setup_print_mode(tmp_path, monkeypatch, lambda model: client)
    rc = asyncio.run(_run_prompt(
        config, PermissionMode.DEFAULT, None, "work", "stream-json", max_tokens=10
    ))
    events = _events(capsys)
    assert rc == BUDGET_EXIT_CODE
    assert any(event["type"] == "budget_exceeded" for event in events)
    result = [event for event in events if event["type"] == "result"][-1]
    assert result["stop_reason"] == "budget_exceeded" and result["is_error"]
    assert result["num_turns"] == 1


@pytest.mark.parametrize("background", [False, True])
def test_print_mode_meters_subagent_on_overridden_model(tmp_path, monkeypatch, capsys, background) -> None:
    lead = ScriptedClient([[
        ToolCallComplete("child", "Agent", {
            "prompt": "Count the files", "description": "Count files", "subagent_type": "general-purpose",
            "model": "other-model", "run_in_background": background,
        }),
        StreamEnd("tool_use", input_tokens=2, output_tokens=1),
    ]])
    child = ScriptedClient([[
        TextDelta("Finished"),
        StreamEnd("end_turn", input_tokens=5, output_tokens=1, cache_read=3, cache_creation=2),
    ]])
    clients = {"fake-model": lead, "other-model": child}
    config = _setup_print_mode(tmp_path, monkeypatch, clients.__getitem__)
    hooks = HookEngine([])

    async def run_hooks(name, context):
        if name == "turn_end":
            await asyncio.sleep(0)  # Give the launched task its first turn.

    monkeypatch.setattr(hooks, "run_hooks", run_hooks)
    rc = asyncio.run(_run_prompt(
        config, PermissionMode.BYPASS, hooks, "delegate", "stream-json",
        max_cost=0.00002, price_spec="input=1,output=3,cache_read=2,cache_creation=2",
    ))

    events = _events(capsys)
    assert rc == BUDGET_EXIT_CODE
    assert (lead.calls, child.calls) == (1, 1)
    final_usage = {"input_tokens": 7, "output_tokens": 2, "cache_read": 3, "cache_creation": 2}
    budget_event, = [event for event in events if event["type"] == "budget_exceeded"]
    assert budget_event["kind"] == "cost"
    assert budget_event["estimated_cost"] == pytest.approx(0.000023)
    assert [event for event in events if event["type"] == "usage"][-1] == {"type": "usage", **final_usage}
    assert events[-1]["type"] == "result" and events[-1]["usage"] == final_usage


def test_teammate_followup_can_override_initial_success(tmp_path, monkeypatch, capsys) -> None:
    client = ScriptedClient([
        [TextDelta("Initial response"), StreamEnd("end_turn", input_tokens=2, output_tokens=1)],
        [TextDelta("Followup"), StreamEnd("end_turn", input_tokens=5, output_tokens=2)],
    ])
    config = _setup_print_mode(tmp_path, monkeypatch, lambda model: client)
    monkeypatch.setattr(TeamManager, "list_teams", lambda self: ["team"])
    notifications = iter([[], ["teammate completed"]])
    monkeypatch.setattr(TeamManager, "drain_lead_mailbox", lambda self: next(notifications, []))

    rc = asyncio.run(_run_prompt(
        config, PermissionMode.DEFAULT, None, "work", "stream-json", max_tokens=10
    ))

    events = _events(capsys)
    assert rc == BUDGET_EXIT_CODE and client.calls == 2
    assert [event["type"] for event in events[-3:]] == ["usage", "budget_exceeded", "result"]
    result, = [event for event in events if event["type"] == "result"]
    assert result["stop_reason"] == "budget_exceeded"
    assert result["num_turns"] == 2 and result["result"] == "Initial response\nFollowup"
    assert result["usage"] == {"input_tokens": 7, "output_tokens": 3, "cache_read": 0, "cache_creation": 0}


@pytest.mark.asyncio
async def test_compaction_usage_can_exhaust_budget_before_main_response(tmp_path) -> None:
    conversation = ConversationManager()
    for _ in range(12):
        conversation.add_user_message("old question " * 1000)
        conversation.add_assistant_message("old answer " * 1000)
    conversation.add_user_message("current task")
    conversation.record_usage_anchor(input_tokens=200_000)
    client = ScriptedClient([[
        TextDelta("<summary>previous exchanges</summary>"),
        StreamEnd("end_turn", input_tokens=9, output_tokens=1, cache_read=3),
    ]])
    agent = Agent(
        client, create_default_registry(), "anthropic", work_dir=str(tmp_path),
        budget_guard=BudgetGuard(max_tokens=13),
    )

    events = [event async for event in agent.run(conversation)]
    assert client.calls == 1
    assert any(isinstance(event, CompactNotification) for event in events)
    exceeded, = [event for event in events if isinstance(event, BudgetExceeded)]
    assert exceeded.total_tokens == 13
    assert not any(isinstance(event, LoopComplete) for event in events)


@pytest.mark.asyncio
async def test_shared_request_gate_blocks_queued_model_after_budget_hit() -> None:
    started = asyncio.Event()
    finish = asyncio.Event()

    class SlowClient(LLMClient):
        async def stream(self, conversation, system="", tools=None):
            started.set()
            await finish.wait()
            yield StreamEnd("end_turn", input_tokens=5, output_tokens=1)

    async def consume(client):
        return [event async for event in client.stream(ConversationManager())]

    budget = BudgetGuard(max_tokens=5)
    second = ScriptedClient([])
    first_task = asyncio.create_task(consume(BudgetedClient(SlowClient(), budget)))
    await started.wait()
    queued_task = asyncio.create_task(consume(BudgetedClient(second, budget)))
    await asyncio.sleep(0)
    assert not queued_task.done()
    finish.set()
    await first_task
    with pytest.raises(BudgetLimitReached):
        await queued_task
    assert second.calls == 0 and budget.usage["input_tokens"] == 5

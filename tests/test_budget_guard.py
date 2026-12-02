from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import pytest

from cabbagecode import client as client_mod
from cabbagecode.__main__ import BUDGET_EXIT_CODE, _run_prompt
from cabbagecode.agent import Agent, BudgetExceeded, LoopComplete
from cabbagecode.budget import BudgetGuard, parse_price_spec
from cabbagecode.client import LLMClient
from cabbagecode.config import load_config
from cabbagecode.conversation import ConversationManager
from cabbagecode.permissions import PermissionMode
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
    client = ScriptedClient([
        [
            ToolCallComplete("t1", "Glob", {"pattern": "*.py"}),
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
    assert not any(isinstance(event, LoopComplete) for event in events)


def test_print_mode_budget_event_and_exit_code(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".cabbagecode").mkdir()
    (tmp_path / ".cabbagecode" / "config.yaml").write_text(
        "providers:\n  - name: fake\n    protocol: anthropic\n    base_url: http://127.0.0.1:9\n"
        "    api_key: x\n    model: fake-model\n",
        encoding="utf-8",
    )
    client = ScriptedClient([[TextDelta("partial"), StreamEnd("end_turn", input_tokens=7, output_tokens=4)]])
    monkeypatch.setattr(client_mod, "create_client", lambda provider: client)

    async def no_fetch(provider):
        return None

    monkeypatch.setattr(client_mod, "resolve_context_window", no_fetch)
    rc = asyncio.run(_run_prompt(
        load_config(), PermissionMode.DEFAULT, None, "work", "stream-json", max_tokens=10
    ))
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert rc == BUDGET_EXIT_CODE
    assert any(event["type"] == "budget_exceeded" for event in events)
    result = [event for event in events if event["type"] == "result"][-1]
    assert result["stop_reason"] == "budget_exceeded" and result["is_error"]
    assert result["num_turns"] == 1

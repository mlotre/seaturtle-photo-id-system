"""Unit testler — OrchestratorAgent"""

import pytest
from unittest.mock import MagicMock
from agents.orchestrator_agent import OrchestratorAgent
from interfaces.agent_interface import AgentInterface


def make_mock_agent(name: str, output_key: str, output_value):
    mock = MagicMock(spec=AgentInterface)
    type(mock).name = property(lambda self: name)
    mock.run.side_effect = lambda ctx: {**ctx, output_key: output_value}
    return mock


def test_pipeline_runs_in_order():
    calls = []

    def make_ordered(n):
        m = MagicMock(spec=AgentInterface)
        type(m).name = property(lambda self, _n=n: f"Agent{_n}")
        m.run.side_effect = lambda ctx: (calls.append(n), {**ctx})[1]
        return m

    agents = [make_ordered(i) for i in range(3)]
    OrchestratorAgent(agents).run()
    assert calls == [0, 1, 2]


def test_context_passes_between_agents():
    a1 = make_mock_agent("A1", "step1", "done")
    a2 = make_mock_agent("A2", "step2", "done")

    context = OrchestratorAgent([a1, a2]).run()

    assert "step1" in context
    assert "step2" in context


def test_orchestrator_raises_on_agent_failure():
    failing = MagicMock(spec=AgentInterface)
    type(failing).name = property(lambda self: "BadAgent")
    failing.run.side_effect = RuntimeError("Agent crashed")

    with pytest.raises(RuntimeError, match="Agent crashed"):
        OrchestratorAgent([failing]).run()


def test_empty_pipeline_returns_empty_context():
    context = OrchestratorAgent([]).run()
    assert context == {}

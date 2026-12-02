import pytest

from agents.wiseragent import WiserAgent
from GraphFlow.execute_taskgraph import (
    CyclicTaskGraphError,
    execute_taskgraph,
    validate_taskgraph,
    topological_layers,
)
from TG.task_graph import TaskGraph


class FakeResp:
    def __init__(self, content):
        self.content = content
        self.usage_metadata = {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}


class FakeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        # Record task name from human message
        text = " ".join(getattr(m, "content", str(m)) for m in messages)
        self.calls.append(text)
        # Extract "Execute task: X"
        name = "node"
        if "Execute task:" in text:
            name = text.split("Execute task:")[-1].strip().split()[0]
        return FakeResp(f"result-of-{name}")


def _agent():
    return WiserAgent(name="A", domain_expertise="math", description="d", WS=50)


def test_downstream_cannot_run_before_predecessors(monkeypatch):
    tg = TaskGraph(
        owner_agent=_agent(),
        tasks={"t1": "first", "t2": "second"},
        orders=[{"from": "t1", "to": "t2", "condition": "done"}],
        refused=False,
        answer=None,
    )
    succ, pred = validate_taskgraph(tg)
    order = topological_layers(set(tg.tasks), pred, succ)
    assert order.index("t1") < order.index("t2")

    llm = FakeLLM()
    # Patch tracked_invoke path by passing llm_client; also patch accounting invoke
    result = execute_taskgraph(
        tg,
        question="q",
        candidate_response="c",
        llm_client=llm,
    )
    assert result["execution_order"] == ["t1", "t2"]
    assert "t1" in result["per_node_outputs"]
    assert "t2" in result["per_node_outputs"]
    # t2 inputs must include predecessor outputs
    assert "t1" in result["per_node_inputs"]["t2"]["predecessor_outputs"]


def test_cycle_detected():
    tg = TaskGraph(
        owner_agent=_agent(),
        tasks={"t1": "a", "t2": "b"},
        orders=[
            {"from": "t1", "to": "t2", "condition": "x"},
            {"from": "t2", "to": "t1", "condition": "y"},
        ],
        refused=False,
        answer=None,
    )
    with pytest.raises(CyclicTaskGraphError):
        execute_taskgraph(tg, question="q", candidate_response="c", llm_client=FakeLLM())

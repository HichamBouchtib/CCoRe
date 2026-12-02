import json

from agents.wiseragent import WiserAgent
from GraphFlow.generate_interv_qsts import generate_questions, SelfReflectionQsts_instructions
from interview.Interview import Interview
from state import State
from TG.task_graph import TaskGraph
from tools.context import Context


class FakeMsg:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def invoke(self, messages):
        return FakeMsg("Is dependency order complete?")


def test_self_reflection_prompt_has_only_own_taskgraph(monkeypatch):
    monkeypatch.setattr("GraphFlow.generate_interv_qsts.llm", FakeLLM())
    # Avoid file writes
    monkeypatch.setattr(Interview, "save_qsts_to_file", lambda self: None)
    monkeypatch.setattr(
        "GraphFlow.generate_interv_qsts.append_or_update_AImessage2",
        lambda state, msg: None,
    )

    a1 = WiserAgent(name="AgentOne", domain_expertise="math", description="d", WS=50)
    a2 = WiserAgent(name="AgentTwo", domain_expertise="code", description="d", WS=50)
    tg1 = TaskGraph(
        owner_agent=a1,
        tasks={"only_one": "secret_plan_alpha"},
        orders=[],
        refused=False,
        answer=None,
    )
    tg2 = TaskGraph(
        owner_agent=a2,
        tasks={"only_two": "secret_plan_beta"},
        orders=[],
        refused=False,
        answer=None,
    )
    state = State(
        topic="Math",
        query="q",
        WS=50,
        wiseragents=[a1, a2],
        tg_candidates=[tg1, tg2],
        tg_chosen=None,
        context=Context(),
        interview=[],
        human_wiseragent_feedback="",
        feedback_handled=True,
        max_num_turns=3,
        messages=[],
        cross_agent_critique=False,
        prompt_audit=[],
    )
    generate_questions(state)
    audit = state["prompt_audit"]
    assert audit, "expected prompt audit entries"
    for entry in audit:
        prompt = entry["prompt"]
        owner = entry["tg_owner"]
        # Must not contain the other agent's TG task name
        if owner == "AgentOne":
            assert "secret_plan_beta" not in prompt
            assert "secret_plan_alpha" in prompt
        if owner == "AgentTwo":
            assert "secret_plan_alpha" not in prompt
            assert "secret_plan_beta" in prompt
        assert entry["cross_agent_critique"] is False
        assert entry["visible_tg_owners"] == [owner]

from agents.wiseragent import WiserAgent
from experiments.config import FIXED_WISERAGENT_ORDER, get_config
from GraphFlow.select_taskgraph import select_taskgraph
from state import State
from TG.task_graph import TaskGraph
from tools.context import Context


def test_no_voting_uses_deterministic_first_valid(monkeypatch):
    voted = {"n": 0}

    def fake_vote(state):
        voted["n"] += 1
        return state

    monkeypatch.setattr("GraphFlow.select_taskgraph.vote_TG", fake_vote)
    cfg = get_config("no_voting")
    assert cfg.enable_voting is False

    agents = [
        WiserAgent(name="Code Specialist", domain_expertise="code", description="d", WS=50),
        WiserAgent(name="Mathematical Reasoner", domain_expertise="math", description="d", WS=50),
    ]
    tgs = [
        TaskGraph(owner_agent=agents[0], tasks={"a": "x"}, orders=[], refused=False, answer=None),
        TaskGraph(owner_agent=agents[1], tasks={"b": "y"}, orders=[], refused=False, answer=None),
    ]
    state = State(
        topic="t",
        query="q",
        WS=50,
        wiseragents=agents,
        tg_candidates=tgs,
        tg_chosen=None,
        context=Context(),
        interview=[],
        human_wiseragent_feedback="",
        feedback_handled=True,
        max_num_turns=3,
        messages=[],
        enable_voting=False,
        wiseragent_order=list(FIXED_WISERAGENT_ORDER),
    )
    select_taskgraph(state)
    assert voted["n"] == 0
    assert state["tg_chosen"].owner_agent.name == "Mathematical Reasoner"
    assert state["wiseragent_order"] == list(FIXED_WISERAGENT_ORDER)

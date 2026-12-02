from experiments.config import get_config
from GraphFlow.maybe_refine import maybe_refine_task_graphs
from state import State
from tools.context import Context


def test_no_refinement_skips_refine(monkeypatch):
    called = {"n": 0}

    def boom(state):
        called["n"] += 1
        return state

    monkeypatch.setattr("GraphFlow.maybe_refine.refine_task_graphs", boom)
    cfg = get_config("no_refinement")
    assert cfg.enable_refinement is False
    state = State(
        topic="t",
        query="q",
        WS=50,
        wiseragents=[],
        tg_candidates=[],
        tg_chosen=None,
        context=Context(),
        interview=[],
        human_wiseragent_feedback="",
        feedback_handled=True,
        max_num_turns=3,
        messages=[],
        enable_refinement=False,
    )
    maybe_refine_task_graphs(state)
    assert called["n"] == 0

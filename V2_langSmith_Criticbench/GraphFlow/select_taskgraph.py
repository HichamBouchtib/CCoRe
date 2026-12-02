"""TaskGraph selection helpers for voting / no-voting controls."""
from __future__ import annotations

from typing import List, Optional

from state import State
from TG.task_graph import TaskGraph

try:
    from GraphFlow.TGvoting import vote_TG
except ImportError:  # pragma: no cover
    from .TGvoting import vote_TG


def _agent_rank(name: str, order: List[str]) -> int:
    try:
        return order.index(name)
    except ValueError:
        return 10_000 + abs(hash(name)) % 10_000


def select_first_valid_taskgraph(state: State) -> State:
    """Deterministic no-voting selection: first valid TG under fixed agent order."""
    candidates = [tg for tg in (state.get("tg_candidates") or []) if tg is not None and not getattr(tg, "refused", False)]
    order = state.get("wiseragent_order") or sorted({tg.owner_agent.name for tg in candidates})
    state["wiseragent_order"] = list(order)

    if not candidates:
        state["tg_chosen"] = None
        state["error"] = (state.get("error") or "") + ";no_valid_taskgraph"
        return state

    ranked = sorted(candidates, key=lambda tg: (_agent_rank(tg.owner_agent.name, list(order)), tg.owner_agent.name))
    chosen = ranked[0]
    state["tg_chosen"] = chosen
    state.setdefault("messages", [])
    print(f"[no_voting] Selected first valid TG by fixed order: {chosen.owner_agent.name}")
    return state


def select_taskgraph(state: State) -> State:
    """Route to peer voting or deterministic first-valid selection."""
    if state.get("enable_voting", True):
        return vote_TG(state)
    return select_first_valid_taskgraph(state)

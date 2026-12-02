"""Conditional refinement wrapper for no_refinement control."""
from __future__ import annotations

from state import State

try:
    from GraphFlow.TG_refining import refine_task_graphs
except ImportError:  # pragma: no cover
    from .TG_refining import refine_task_graphs


def maybe_refine_task_graphs(state: State) -> State:
    if not state.get("enable_refinement", True):
        print("[no_refinement] Skipping TG refinement; original candidates proceed to selection.")
        return state
    return refine_task_graphs(state)

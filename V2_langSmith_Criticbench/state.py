"""LangGraph / experiment state for CCoRe CriticBench."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import pprint

from langgraph.graph import MessagesState

from agents.wiseragent import WiserAgent
from interview.Interview import Interview
from TG.task_graph import TaskGraph
from tools.context import Context

# Re-export for evaluate.py / legacy imports: `from state import State, Context`
__all__ = ["State", "Context"]


class State(MessagesState):
    topic: Optional[str]
    query: str
    human_wiseragent_feedback: str
    feedback_handled: bool = False
    WS: int
    wiseragents: List[WiserAgent]
    tg_candidates: List[TaskGraph]
    interview: Interview
    max_num_turns: int
    context: Context
    tg_chosen: TaskGraph
    g_response: str = ""
    q_response: str = ""
    c_response: str = ""
    subfolder: str = ""

    # --- Revised reproducibility protocol fields ---
    example_id: Optional[str] = None
    domain: Optional[str] = None
    candidate_response: Optional[str] = None
    candidate_correctness_label: Optional[bool] = None
    reference_answer: Optional[Any] = None
    generation_response: Optional[str] = None
    critique_verdict: Optional[str] = None
    critique_rationale: Optional[str] = None
    correction_response: Optional[str] = None
    task_outputs: Optional[Dict[str, Any]] = None
    execution_trace: Optional[Dict[str, Any]] = None
    experiment_condition: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    latency_seconds: float = 0.0

    # Controlled-condition flags (set by experiment runner)
    cross_agent_critique: bool = True
    enable_refinement: bool = True
    enable_voting: bool = True
    enable_taskgraph: bool = True
    token_match_to_ccore: bool = False
    wiseragent_order: Optional[List[str]] = None
    prompt_audit: Optional[List[Dict[str, Any]]] = None
    call_records: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None

    def print_state(self):
        print("\n Current State Snapshot:")
        pprint.pprint(self.__dict__)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__dict__.update(kwargs)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def setdefault(self, key, default=None):
        if not hasattr(self, key) or getattr(self, key) is None:
            setattr(self, key, default)
        return getattr(self, key)

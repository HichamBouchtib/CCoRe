"""CRITICBENCH Correction stage.

Receives: question, benchmark candidate_response, critique rationale,
and TaskGraph execution evidence. Produces only a corrected answer.

Wisdom Score is updated after selection as longitudinal state and is NOT used
for candidate selection / voting on the current instance.
"""
from __future__ import annotations

import json
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agents.wiseragent import WiserAgent
from llm import llm
from state import State

try:
    from experiments.accounting import LEDGER, tracked_invoke
    from wiseragents_creation import append_or_update_AImessage1
except ImportError:  # pragma: no cover
    LEDGER = None

    def tracked_invoke(llm_obj, messages, *, stage: str, ledger=None):
        return llm_obj.invoke(messages)

    def append_or_update_AImessage1(state, new_content):
        state.setdefault("messages", []).append(AIMessage(content=new_content))


CORRECTION_PROMPT = """You are performing the CRITICBENCH Correction task.

Given the question, the benchmark-supplied candidate response, the critique rationale,
and verification evidence from executed TaskGraph nodes, produce ONLY a corrected answer.

Do not restate the critique process.
Do not mention TaskGraphs explicitly unless needed for the answer.
Start directly with the corrected solution and end with a clear final answer.

Question:
{question}

Benchmark candidate response:
{candidate_response}

Critique rationale:
{critique_rationale}

TaskGraph execution evidence:
{execution_evidence}
"""


def _execution_evidence(state: State) -> str:
    trace = state.get("execution_trace") or {}
    if not trace or trace.get("error"):
        return "(no execution evidence available)"
    parts = []
    for node, out in (trace.get("per_node_outputs") or {}).items():
        parts.append(f"[{node}] {out}")
    terminals = trace.get("terminal_outputs") or {}
    if terminals:
        parts.append("terminals: " + json.dumps(terminals, ensure_ascii=False, default=str))
    return "\n".join(parts) if parts else "(empty execution)"


def _update_wisdom_scores(state: State) -> None:
    """Longitudinal WS update AFTER selection — not a voting weight."""
    tg_chosen = state.get("tg_chosen")
    agents = state.get("wiseragents") or []
    if not tg_chosen or not agents:
        return
    chosen_agent = tg_chosen.owner_agent
    submitted = [
        tg.owner_agent
        for tg in state.get("tg_candidates", [])
        if tg.owner_agent.name != chosen_agent.name
    ]
    updated = []
    for agent in agents:
        if agent.name == chosen_agent.name:
            updated.append(
                WiserAgent(
                    name=agent.name,
                    domain_expertise=agent.domain_expertise,
                    description=agent.description,
                    WS=agent.WS + 1,
                    preferred_llm=agent.preferred_llm,
                )
            )
        elif any(agent.name == s.name for s in submitted):
            updated.append(
                WiserAgent(
                    name=agent.name,
                    domain_expertise=agent.domain_expertise,
                    description=agent.description,
                    WS=max(0, agent.WS - 1),
                    preferred_llm=agent.preferred_llm,
                )
            )
        else:
            updated.append(agent)
    state["wiseragents"] = updated
    append_or_update_AImessage1(state, "WS updated (post-selection longitudinal state only)...")


def Correction_response(state: State):
    query = (state.get("query") or "").strip()
    candidate = state.get("candidate_response") or ""
    critique = state.get("critique_rationale") or state.get("q_response") or ""
    evidence = _execution_evidence(state)

    # Update WS after selection (longitudinal), regardless of executor path.
    if state.get("tg_chosen") is not None:
        _update_wisdom_scores(state)

    prompt = CORRECTION_PROMPT.format(
        question=query,
        candidate_response=candidate,
        critique_rationale=critique,
        execution_evidence=evidence,
    )
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="Provide the corrected answer only."),
    ]
    try:
        result = tracked_invoke(llm, messages, stage="correction", ledger=LEDGER)
        c_response = getattr(result, "content", str(result))
    except Exception as e:
        c_response = ""
        state["error"] = f"correction_failed: {e}"
        print(f"Error during correction: {e}")

    state["c_response"] = c_response
    state["correction_response"] = c_response
    state.setdefault("messages", []).append(AIMessage(content=f"(C) response: {c_response}"))
    return state

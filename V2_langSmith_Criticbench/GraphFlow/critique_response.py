"""CRITICBENCH Critique stage.

Operates on the benchmark-supplied candidate response (NOT CCoRe Generation).
Produces a structured object:
  {"verdict": "correct"|"incorrect", "critique": "<rationale>"}

Primary metric compares predicted verdict vs benchmark response_label.
"""
from __future__ import annotations

import json
import re
import sys
import os
from typing import Any, Dict, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from llm import llm
from state import State

try:
    from experiments.accounting import LEDGER, tracked_invoke
except ImportError:  # pragma: no cover
    LEDGER = None

    def tracked_invoke(llm_obj, messages, *, stage: str, ledger=None):
        return llm_obj.invoke(messages)


class CritiqueOutput(BaseModel):
    verdict: str = Field(description="Must be exactly 'correct' or 'incorrect'")
    critique: str = Field(description="Textual rationale; do not answer the original question")


CRITIQUE_SYSTEM = """You are a critique-only evaluator for CRITICBENCH.

You MUST NOT answer the original question directly.
You MUST NOT solve the problem yourself as a final answer.
Your only job is to decide whether the given candidate response is correct or incorrect,
and to provide a concise textual rationale.

Return a JSON object with exactly these keys:
{{"verdict": "correct" or "incorrect", "critique": "rationale"}}

Question:
{question}

Candidate response (benchmark-supplied):
{candidate_response}

Verification / TaskGraph execution evidence (may be empty):
{execution_evidence}
"""


def _parse_critique(raw: Any) -> CritiqueOutput:
    if isinstance(raw, CritiqueOutput):
        return raw
    if hasattr(raw, "verdict") and hasattr(raw, "critique"):
        return CritiqueOutput(verdict=str(raw.verdict), critique=str(raw.critique))
    text = getattr(raw, "content", str(raw))
    # Try JSON extraction
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(text[start : end + 1])
            return CritiqueOutput(
                verdict=str(obj.get("verdict", "")),
                critique=str(obj.get("critique", "")),
            )
    except Exception:
        pass
    # Heuristic fallback
    low = text.lower()
    verdict = "incorrect" if any(w in low for w in ("incorrect", "wrong", "error", "false")) else "correct"
    if "verdict" in low and "incorrect" in low:
        verdict = "incorrect"
    return CritiqueOutput(verdict=verdict, critique=text.strip())


def _execution_evidence(state: State) -> str:
    trace = state.get("execution_trace") or {}
    if not trace or trace.get("error"):
        # Fall back to interview Q/A if present
        interviews = state.get("interview") or []
        blocks = []
        for interview in interviews if isinstance(interviews, list) else [interviews]:
            for entry in getattr(interview, "entries", []) or []:
                for q, a in zip(getattr(entry, "Questions", []), getattr(entry, "Answers", [])):
                    blocks.append(f"Q: {q.content}\nA: {a.content}")
        return "\n\n".join(blocks) if blocks else "(no execution evidence)"
    terminals = trace.get("terminal_outputs") or {}
    order = trace.get("execution_order") or []
    lines = [f"execution_order: {order}"]
    for k, v in (trace.get("per_node_outputs") or {}).items():
        lines.append(f"[{k}] {v}")
    if terminals:
        lines.append("terminal_outputs: " + json.dumps(terminals, ensure_ascii=False, default=str))
    return "\n".join(lines)


def Critique_response(state: State):
    question = state.get("query", "")
    candidate = state.get("candidate_response")
    if candidate is None or candidate == "":
        # Protocol violation guard: never silently critique CCoRe generation as CriticBench Q.
        raise ValueError(
            "CRITICBENCH Critique requires benchmark-supplied candidate_response in state. "
            "Do not critique CCoRe generation_response for the Q metric."
        )

    evidence = _execution_evidence(state)
    prompt = CRITIQUE_SYSTEM.format(
        question=question,
        candidate_response=candidate,
        execution_evidence=evidence,
    )
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="Produce the structured critique JSON now."),
    ]

    structured = None
    try:
        if hasattr(llm, "set_stage"):
            llm.set_stage("critique_synthesis")
        structured_llm = llm.with_structured_output(CritiqueOutput)
        structured = structured_llm.invoke(messages)
    except Exception:
        raw = tracked_invoke(llm, messages, stage="critique_synthesis", ledger=LEDGER)
        structured = _parse_critique(raw)

    critique_obj = _parse_critique(structured)
    verdict = critique_obj.verdict.strip().lower()
    if verdict not in {"correct", "incorrect"}:
        verdict = "incorrect" if "incorrect" in verdict else "correct"

    state["critique_verdict"] = verdict
    state["critique_rationale"] = critique_obj.critique
    state["q_response"] = json.dumps({"verdict": verdict, "critique": critique_obj.critique})
    state.setdefault("messages", []).append(
        AIMessage(content=f"(Q) structured critique: verdict={verdict}")
    )
    print(f"(Q) verdict={verdict}")
    return state

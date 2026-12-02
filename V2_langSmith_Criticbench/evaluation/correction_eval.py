"""Correction scoring: deterministic CriticBench-aligned match (no LLM judge)."""
from __future__ import annotations

from typing import Any, Dict

from .answer_utils import score_against_references


def score_correction(correction_response: str, reference_answer: Any) -> Dict[str, Any]:
    score = score_against_references(correction_response, reference_answer)
    return {
        "correction_score": score,
        "method": "normalized_exact_match_vs_reference_list",
        "llm_judge_used": False,
    }

"""Deterministic answer extraction / normalization for CriticBench-style scoring.

Primary metrics MUST NOT call Qwen (or any LLM) as a judge.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, List, Optional, Sequence


_ANSWER_PATTERNS = [
    re.compile(r"(?i)(?:the\s+)?(?:final\s+)?answer\s*(?:is|=)\s*[:\s]*([^\n]+)"),
    re.compile(r"(?i)\\boxed\{([^{}]+)\}"),
    re.compile(r"(?i)(?:therefore|thus|so)[,:]?\s+([^\n]+)\s*$"),
]


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text).strip().lower()
    s = s.replace("\\n", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,:;!'\"`()[]{}")
    # Strip common wrappers
    s = re.sub(r"^(answer|final answer)\s*[:=]\s*", "", s)
    return s


def extract_final_answer(text: str) -> str:
    if not text:
        return ""
    for pat in _ANSWER_PATTERNS:
        m = pat.search(text)
        if m:
            return normalize_text(m.group(1))
    # Fallback: last non-empty line
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return ""
    return normalize_text(lines[-1])


def references_list(reference_answer: Any) -> List[str]:
    if reference_answer is None:
        return []
    if isinstance(reference_answer, (list, tuple)):
        return [normalize_text(x) for x in reference_answer]
    return [normalize_text(reference_answer)]


def exact_or_normalized_match(prediction: str, references: Sequence[str]) -> bool:
    pred = normalize_text(prediction)
    preds = {pred, extract_final_answer(prediction)}
    refs = {normalize_text(r) for r in references if r is not None}
    if not refs:
        return False
    if preds & refs:
        return True
    # Numeric soft match
    for p in list(preds):
        for r in refs:
            try:
                if abs(float(p) - float(r)) < 1e-6:
                    return True
            except Exception:
                continue
    # Containment for short answers
    for r in refs:
        if r and (r in pred or pred in r):
            if len(r) <= 64 and len(pred) <= 256:
                return True
    return False


def score_against_references(response: str, reference_answer: Any) -> int:
    refs = references_list(reference_answer)
    extracted = extract_final_answer(response)
    ok = exact_or_normalized_match(extracted, refs) or exact_or_normalized_match(response, refs)
    return 1 if ok else 0

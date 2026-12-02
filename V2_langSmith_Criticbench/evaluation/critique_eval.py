"""Critique scoring against the benchmark-supplied correctness label.

Predicted structured verdict ∈ {correct, incorrect} is compared to
candidate_correctness_label / response_label. Qwen is NOT asked whether the
critique was good.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple


def normalize_verdict(verdict: Any) -> Optional[str]:
    if verdict is None:
        return None
    v = str(verdict).strip().lower()
    if v in {"correct", "true", "1", "yes", "right"}:
        return "correct"
    if v in {"incorrect", "false", "0", "no", "wrong", "error"}:
        return "incorrect"
    return None


def gold_label_from_benchmark(candidate_correctness_label: Any) -> str:
    """Map benchmark response_label (True=candidate correct) to critique gold."""
    if isinstance(candidate_correctness_label, str):
        flag = candidate_correctness_label.strip().lower() in {"true", "1", "correct", "yes"}
    else:
        flag = bool(candidate_correctness_label)
    return "correct" if flag else "incorrect"


def score_critique(predicted_verdict: Any, candidate_correctness_label: Any) -> Dict[str, Any]:
    pred = normalize_verdict(predicted_verdict)
    gold = gold_label_from_benchmark(candidate_correctness_label)
    match = int(pred == gold) if pred is not None else 0
    return {
        "critique_pred": pred,
        "critique_gold_label": gold,
        "critique_match": match,
        "method": "structured_verdict_vs_benchmark_response_label",
        "llm_judge_used": False,
    }


def critique_confusion(pairs: Iterable[Tuple[str, str]]) -> Dict[str, int]:
    """pairs of (pred, gold) with values in {correct, incorrect}.

    CriticBench Q-metric treats the positive class as *incorrect* (error detection).
    """
    TP = FP = FN = TN = 0
    for pred, gold in pairs:
        pred_inc = pred == "incorrect"
        gold_inc = gold == "incorrect"
        if pred_inc and gold_inc:
            TP += 1
        elif pred_inc and not gold_inc:
            FP += 1
        elif (not pred_inc) and gold_inc:
            FN += 1
        else:
            TN += 1
    return {"TP": TP, "FP": FP, "FN": FN, "TN": TN}


def critique_f1(records: List[Dict[str, Any]]) -> Dict[str, float]:
    pairs = []
    for r in records:
        pred = normalize_verdict(r.get("critique_verdict") or r.get("critique_pred"))
        gold = r.get("critique_gold_label")
        if gold is None and "candidate_correctness_label" in r:
            gold = gold_label_from_benchmark(r["candidate_correctness_label"])
        if pred is None or gold is None:
            continue
        pairs.append((pred, gold))
    cm = critique_confusion(pairs)
    TP, FP, FN = cm["TP"], cm["FP"], cm["FN"]
    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_percent": 100.0 * f1,
        **cm,
        "n": len(pairs),
    }

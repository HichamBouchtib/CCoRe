"""Domain-level metrics from per-example records."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from .critique_eval import critique_f1


def compute_domain_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        domain = r.get("domain") or r.get("topic") or "Unknown"
        by_domain[str(domain)].append(r)

    out: Dict[str, Any] = {}
    for domain, rows in sorted(by_domain.items()):
        n = len(rows)
        gen_scores = [r.get("generation_score") for r in rows if r.get("generation_score") is not None]
        corr_scores = [r.get("correction_score") for r in rows if r.get("correction_score") is not None]
        q = critique_f1(rows)
        out[domain] = {
            "n": n,
            "generation_accuracy": (100.0 * sum(gen_scores) / len(gen_scores)) if gen_scores else None,
            "critique_f1": q["f1_percent"],
            "critique_precision": 100.0 * q["precision"],
            "critique_recall": 100.0 * q["recall"],
            "correction_accuracy": (100.0 * sum(corr_scores) / len(corr_scores)) if corr_scores else None,
            "mean_tokens": _mean([r.get("total_tokens") for r in rows]),
            "mean_llm_calls": _mean([r.get("llm_calls") for r in rows]),
            "mean_latency_seconds": _mean([r.get("latency_seconds") for r in rows]),
            "n_errors": sum(1 for r in rows if r.get("error")),
        }
    return out


def _mean(vals):
    nums = [float(v) for v in vals if v is not None]
    return (sum(nums) / len(nums)) if nums else None

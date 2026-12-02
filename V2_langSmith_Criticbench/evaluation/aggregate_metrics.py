"""Aggregate metrics from saved per_example.jsonl files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Allow `python -m evaluation.aggregate_metrics` from package root.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.critique_eval import critique_f1
from evaluation.domain_metrics import compute_domain_metrics
from experiments.config import CONDITION_NAMES
from experiments.io import (
    domain_summary_path,
    per_example_path,
    read_jsonl,
    summary_path,
    write_json,
)


def compute_aggregate(records: List[Dict[str, Any]], condition: str) -> Dict[str, Any]:
    n = len(records)
    n_errors = sum(1 for r in records if r.get("error"))
    gen = [r.get("generation_score") for r in records if r.get("generation_score") is not None]
    corr = [r.get("correction_score") for r in records if r.get("correction_score") is not None]
    q = critique_f1(records)
    tokens = [r.get("total_tokens") for r in records if r.get("total_tokens") is not None]
    calls = [r.get("llm_calls") for r in records if r.get("llm_calls") is not None]
    latency = [r.get("latency_seconds") for r in records if r.get("latency_seconds") is not None]

    def mean(xs):
        xs = [float(x) for x in xs if x is not None]
        return (sum(xs) / len(xs)) if xs else None

    return {
        "condition": condition,
        "n_examples": n,
        "n_errors": n_errors,
        "n_scored_generation": len(gen),
        "n_scored_correction": len(corr),
        "generation_accuracy": (100.0 * sum(gen) / len(gen)) if gen else None,
        "critique_precision": 100.0 * q["precision"],
        "critique_recall": 100.0 * q["recall"],
        "critique_f1": q["f1_percent"],
        "critique_confusion": {k: q[k] for k in ("TP", "FP", "FN", "TN")},
        "correction_accuracy": (100.0 * sum(corr) / len(corr)) if corr else None,
        "mean_tokens_per_query": mean(tokens),
        "mean_llm_calls_per_query": mean(calls),
        "mean_latency_seconds": mean(latency),
        "evaluator": {
            "generation": "deterministic normalized match (no Qwen judge)",
            "critique": "structured verdict vs benchmark response_label",
            "correction": "deterministic normalized match (no Qwen judge)",
        },
    }


def summarize_condition(condition: str) -> Dict[str, Any]:
    records = read_jsonl(per_example_path(condition))
    summary = compute_aggregate(records, condition)
    domain = compute_domain_metrics(records)
    write_json(summary_path(condition), summary)
    write_json(domain_summary_path(condition), domain)
    return {"summary": summary, "domain_summary": domain}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate CriticBench experiment metrics")
    parser.add_argument(
        "--condition",
        default="all",
        help="Condition name or 'all'",
    )
    args = parser.parse_args(argv)
    conditions = list(CONDITION_NAMES) if args.condition == "all" else [args.condition]
    for cond in conditions:
        result = summarize_condition(cond)
        print(f"[{cond}] n={result['summary']['n_examples']} "
              f"Q-F1={result['summary']['critique_f1']} "
              f"C-acc={result['summary']['correction_accuracy']}")


if __name__ == "__main__":
    main()

"""Recompute summaries for all conditions from saved per-example outputs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.aggregate_metrics import summarize_condition
from experiments.config import CONDITION_NAMES


def main():
    for cond in CONDITION_NAMES:
        result = summarize_condition(cond)
        s = result["summary"]
        print(
            f"{cond}: n={s['n_examples']} Q-F1={s['critique_f1']} "
            f"C={s['correction_accuracy']} tokens={s['mean_tokens_per_query']} "
            f"calls={s['mean_llm_calls_per_query']} lat={s['mean_latency_seconds']}"
        )


if __name__ == "__main__":
    main()

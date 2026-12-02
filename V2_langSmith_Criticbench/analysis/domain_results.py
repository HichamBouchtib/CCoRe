"""Print domain-level summaries from saved domain_summary.json files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.aggregate_metrics import summarize_condition
from experiments.config import CONDITION_NAMES
from experiments.io import domain_summary_path


def main():
    for cond in CONDITION_NAMES:
        summarize_condition(cond)
        path = domain_summary_path(cond)
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n=== {cond} ===")
        for domain, metrics in data.items():
            print(
                f"  {domain}: n={metrics['n']} Q-F1={metrics['critique_f1']} "
                f"C={metrics['correction_accuracy']}"
            )


if __name__ == "__main__":
    main()

"""Paired bootstrap (10,000 resamples, seed=42) for CriticBench controlled comparisons."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.critique_eval import critique_f1, gold_label_from_benchmark, normalize_verdict
from experiments.config import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from experiments.io import RESULTS_DIR, per_example_path, read_jsonl, write_json

COMPARISONS = [
    ("full_ccore", "self_reflection"),
    ("full_ccore", "token_matched_single_agent"),
    ("full_ccore", "no_refinement"),
    ("full_ccore", "no_voting"),
]


def _index_by_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(r["example_id"]): r for r in rows}


def _paired_ids(a: Dict[str, Dict], b: Dict[str, Dict]) -> List[str]:
    ids = sorted(set(a) & set(b), key=lambda x: int(x) if x.isdigit() else x)
    return ids


def _critique_f1_from_rows(rows: List[Dict[str, Any]]) -> float:
    return critique_f1(rows)["f1_percent"]


def _corr_acc(rows: List[Dict[str, Any]]) -> float:
    scores = [r.get("correction_score") for r in rows if r.get("correction_score") is not None]
    if not scores:
        return float("nan")
    return 100.0 * sum(scores) / len(scores)


def paired_bootstrap(
    system_a: str,
    system_b: str,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    a_rows = _index_by_id(read_jsonl(per_example_path(system_a)))
    b_rows = _index_by_id(read_jsonl(per_example_path(system_b)))
    ids = _paired_ids(a_rows, b_rows)
    if not ids:
        return {
            "system_a": system_a,
            "system_b": system_b,
            "n_paired": 0,
            "error": "no_paired_example_ids",
        }

    a_list = [a_rows[i] for i in ids]
    b_list = [b_rows[i] for i in ids]

    obs_q = _critique_f1_from_rows(a_list) - _critique_f1_from_rows(b_list)
    obs_c = _corr_acc(a_list) - _corr_acc(b_list)

    rng = np.random.default_rng(seed)
    n = len(ids)
    q_diffs = np.empty(n_resamples, dtype=float)
    c_diffs = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        a_s = [a_list[i] for i in idx]
        b_s = [b_list[i] for i in idx]
        q_diffs[r] = _critique_f1_from_rows(a_s) - _critique_f1_from_rows(b_s)
        c_diffs[r] = _corr_acc(a_s) - _corr_acc(b_s)

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "system_a": system_a,
        "system_b": system_b,
        "n_paired": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "method": "paired bootstrap over example indices; same indices applied to both systems",
        "delta_critique_f1": float(obs_q),
        "delta_critique_f1_ci95": ci(q_diffs),
        "delta_correction_accuracy": float(obs_c),
        "delta_correction_accuracy_ci95": ci(c_diffs),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    out = {
        "resamples": args.resamples,
        "seed": args.seed,
        "comparisons": [paired_bootstrap(a, b, n_resamples=args.resamples, seed=args.seed) for a, b in COMPARISONS],
    }
    path = RESULTS_DIR / "statistical_analysis" / "paired_bootstrap.json"
    write_json(path, out)
    print(f"Wrote {path}")
    for c in out["comparisons"]:
        print(
            f"{c['system_a']} - {c['system_b']}: "
            f"dQ={c.get('delta_critique_f1')} CI={c.get('delta_critique_f1_ci95')} "
            f"dC={c.get('delta_correction_accuracy')} CI={c.get('delta_correction_accuracy_ci95')}"
        )


if __name__ == "__main__":
    main()

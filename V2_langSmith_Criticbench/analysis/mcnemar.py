"""McNemar's test on paired Correction correctness vectors."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.io import RESULTS_DIR, per_example_path, read_jsonl, write_json

COMPARISONS = [
    ("full_ccore", "self_reflection"),
    ("full_ccore", "token_matched_single_agent"),
    ("full_ccore", "no_refinement"),
    ("full_ccore", "no_voting"),
]


def _exact_binomial_two_sided(b: int, c: int) -> float:
    """Exact McNemar (binomial) two-sided p-value on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    # P(X <= min(b,c)) * 2 with mid-p style clipping
    k = min(b, c)
    # cumulative binomial under p=0.5
    cdf = 0.0
    for i in range(0, k + 1):
        cdf += math.comb(n, i) * (0.5**n)
    p = min(1.0, 2.0 * cdf)
    return p


def mcnemar_correction(system_a: str, system_b: str) -> Dict[str, Any]:
    a = {str(r["example_id"]): r for r in read_jsonl(per_example_path(system_a))}
    b = {str(r["example_id"]): r for r in read_jsonl(per_example_path(system_b))}
    ids = sorted(set(a) & set(b), key=lambda x: int(x) if x.isdigit() else x)
    # Contingency on correction_score (1=correct, 0=incorrect)
    both_correct = both_wrong = a_only = b_only = 0
    for i in ids:
        sa = int(a[i].get("correction_score") or 0)
        sb = int(b[i].get("correction_score") or 0)
        if sa == 1 and sb == 1:
            both_correct += 1
        elif sa == 0 and sb == 0:
            both_wrong += 1
        elif sa == 1 and sb == 0:
            a_only += 1
        else:
            b_only += 1

    # Prefer scipy if available; document mode.
    mode = "exact_binomial"
    p_value = _exact_binomial_two_sided(a_only, b_only)
    scipy_note = None
    try:
        from scipy.stats import mcnemar as scipy_mcnemar
        import numpy as np

        table = np.array([[both_correct, a_only], [b_only, both_wrong]])
        # exact=True uses binomial; asymptotic uses chi2 with continuity correction option
        res = scipy_mcnemar(table, exact=True, correction=False)
        p_value = float(res.pvalue)
        mode = "scipy.stats.mcnemar exact=True correction=False"
        scipy_note = "used"
    except Exception as e:
        scipy_note = f"scipy unavailable ({e}); used pure-Python exact binomial"

    return {
        "system_a": system_a,
        "system_b": system_b,
        "n_paired": len(ids),
        "contingency": {
            "both_correct": both_correct,
            "a_correct_b_wrong": a_only,
            "a_wrong_b_correct": b_only,
            "both_wrong": both_wrong,
        },
        "discordant_b": a_only,
        "discordant_c": b_only,
        "p_value": p_value,
        "test": "McNemar on paired Correction correctness",
        "mode": mode,
        "scipy": scipy_note,
        "significant_0_05": bool(p_value < 0.05),
        "significant_0_01": bool(p_value < 0.01),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args(argv)
    out = {"comparisons": [mcnemar_correction(a, b) for a, b in COMPARISONS]}
    path = RESULTS_DIR / "statistical_analysis" / "mcnemar.json"
    write_json(path, out)
    print(f"Wrote {path}")
    for c in out["comparisons"]:
        print(f"{c['system_a']} vs {c['system_b']}: p={c['p_value']:.6g} mode={c['mode']}")


if __name__ == "__main__":
    main()

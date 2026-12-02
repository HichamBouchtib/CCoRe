"""Recompute metrics from saved raw outputs and compare to manuscript values.

Never modify raw results to force a PASS.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.mcnemar import mcnemar_correction
from analysis.paired_bootstrap import paired_bootstrap
from evaluation.aggregate_metrics import summarize_condition
from experiments.config import CONDITION_NAMES
from experiments.io import RESULTS_DIR, load_generation_cache, write_json

# Manuscript-reported values (display-rounded). Used ONLY for verification.
MANUSCRIPT = {
    "generation_accuracy": 56.0,
    "conditions": {
        "full_ccore": {
            "critique_f1": 58.3,
            "correction_accuracy": 55.6,
            "mean_tokens_per_query": 9850,
            "mean_llm_calls_per_query": 18.0,
            "mean_latency_seconds": 44.6,
        },
        "self_reflection": {
            "critique_f1": 56.4,
            "correction_accuracy": 53.7,
            "mean_tokens_per_query": 9740,
            "mean_llm_calls_per_query": 18.0,
            "mean_latency_seconds": 42.8,
        },
        "no_refinement": {
            "critique_f1": 54.7,
            "correction_accuracy": 52.7,
            "mean_tokens_per_query": 6350,
            "mean_llm_calls_per_query": 12.0,
            "mean_latency_seconds": 29.7,
        },
        "no_voting": {
            "critique_f1": 57.1,
            "correction_accuracy": 54.5,
            "mean_tokens_per_query": 9120,
            "mean_llm_calls_per_query": 15.0,
            "mean_latency_seconds": 40.1,
        },
        "token_matched_single_agent": {
            "critique_f1": 55.5,
            "correction_accuracy": 52.5,
            "mean_tokens_per_query": 9790,
            "mean_llm_calls_per_query": 17.0,
            "mean_latency_seconds": 36.2,
        },
    },
    "paired": {
        "full_ccore-self_reflection": {
            "delta_critique_f1": 1.9,
            "ci": [0.5, 3.2],
            "delta_correction_accuracy": 1.9,
            "ci_c": [0.5, 3.3],
            "mcnemar_p_lt": 0.05,
        },
        "full_ccore-token_matched_single_agent": {
            "delta_critique_f1": 2.8,
            "ci": [1.2, 4.4],
            "delta_correction_accuracy": 3.1,
            "ci_c": [1.5, 4.7],
            "mcnemar_p_lt": 0.01,
        },
        "full_ccore-no_refinement": {
            "delta_critique_f1": 3.6,
            "ci": [2.0, 5.1],
            "delta_correction_accuracy": 2.9,
            "ci_c": [1.4, 4.4],
            "mcnemar_p_lt": 0.01,
        },
        "full_ccore-no_voting": {
            "delta_critique_f1": 1.2,
            "ci": [0.1, 2.4],
            "delta_correction_accuracy": 1.1,
            "ci_c": [0.1, 2.2],
            "mcnemar_p_lt": 0.05,
        },
    },
}

# Tolerances appropriate for display rounding / numerical bootstrap noise.
TOL = {
    "accuracy_pp": 0.15,  # percentage points for rounded xx.x
    "tokens": 50.0,
    "calls": 0.15,
    "latency": 0.15,
    "delta": 0.15,
    "ci": 0.35,
}


def _status(computed, manuscript, tol) -> str:
    if computed is None:
        return "FAIL"
    try:
        if abs(float(computed) - float(manuscript)) <= tol:
            return "PASS"
    except Exception:
        return "FAIL"
    return "FAIL"


def _row(metric, computed, manuscript, tol) -> Dict[str, Any]:
    diff = None
    if computed is not None and manuscript is not None:
        try:
            diff = abs(float(computed) - float(manuscript))
        except Exception:
            diff = None
    return {
        "metric": metric,
        "computed_value": computed,
        "manuscript_value": manuscript,
        "absolute_difference": diff,
        "tolerance": tol,
        "status": _status(computed, manuscript, tol),
    }


def verify(n_bootstrap: int = 10000) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []

    # Generation cache accuracy
    cache = list(load_generation_cache().values())
    if cache:
        gen_acc = 100.0 * sum(r.get("generation_score") or 0 for r in cache) / len(cache)
    else:
        gen_acc = None
    rows.append(_row("generation_accuracy", gen_acc, MANUSCRIPT["generation_accuracy"], TOL["accuracy_pp"]))

    for cond in CONDITION_NAMES:
        summary = summarize_condition(cond)["summary"]
        m = MANUSCRIPT["conditions"][cond]
        rows.append(_row(f"{cond}.critique_f1", summary.get("critique_f1"), m["critique_f1"], TOL["accuracy_pp"]))
        rows.append(
            _row(
                f"{cond}.correction_accuracy",
                summary.get("correction_accuracy"),
                m["correction_accuracy"],
                TOL["accuracy_pp"],
            )
        )
        rows.append(
            _row(
                f"{cond}.mean_tokens_per_query",
                summary.get("mean_tokens_per_query"),
                m["mean_tokens_per_query"],
                TOL["tokens"],
            )
        )
        rows.append(
            _row(
                f"{cond}.mean_llm_calls_per_query",
                summary.get("mean_llm_calls_per_query"),
                m["mean_llm_calls_per_query"],
                TOL["calls"],
            )
        )
        rows.append(
            _row(
                f"{cond}.mean_latency_seconds",
                summary.get("mean_latency_seconds"),
                m["mean_latency_seconds"],
                TOL["latency"],
            )
        )

    # Paired stats
    for key, target in MANUSCRIPT["paired"].items():
        a, b = key.split("-", 1)
        boot = paired_bootstrap(a, b, n_resamples=n_bootstrap, seed=42)
        mc = mcnemar_correction(a, b)
        rows.append(_row(f"{key}.delta_critique_f1", boot.get("delta_critique_f1"), target["delta_critique_f1"], TOL["delta"]))
        rows.append(
            _row(
                f"{key}.delta_correction_accuracy",
                boot.get("delta_correction_accuracy"),
                target["delta_correction_accuracy"],
                TOL["delta"],
            )
        )
        ci = boot.get("delta_critique_f1_ci95") or [None, None]
        rows.append(_row(f"{key}.ci_q_lo", ci[0], target["ci"][0], TOL["ci"]))
        rows.append(_row(f"{key}.ci_q_hi", ci[1], target["ci"][1], TOL["ci"]))
        # McNemar significance threshold check
        p = mc.get("p_value")
        sig_ok = (p is not None) and (p < target["mcnemar_p_lt"])
        rows.append(
            {
                "metric": f"{key}.mcnemar_p_lt_{target['mcnemar_p_lt']}",
                "computed_value": p,
                "manuscript_value": f"< {target['mcnemar_p_lt']}",
                "absolute_difference": None,
                "tolerance": None,
                "status": "PASS" if sig_ok else "FAIL",
            }
        )

    n_pass = sum(1 for r in rows if r["status"] == "PASS")
    n_fail = sum(1 for r in rows if r["status"] == "FAIL")
    report = {
        "n_checks": len(rows),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "overall": "PASS" if n_fail == 0 else "FAIL",
        "note": (
            "PASS requires recomputed values from saved raw outputs to match manuscript "
            "within documented tolerances. Smoke-test / partial runs are expected to FAIL."
        ),
        "tolerances": TOL,
        "checks": rows,
    }
    out = RESULTS_DIR / "statistical_analysis" / "manuscript_verification.json"
    write_json(out, report)

    print(f"{'metric':55} {'computed':>12} {'manuscript':>12} {'abs_diff':>10} status")
    for r in rows:
        print(
            f"{r['metric'][:55]:55} "
            f"{str(r['computed_value'])[:12]:>12} "
            f"{str(r['manuscript_value'])[:12]:>12} "
            f"{str(r['absolute_difference'])[:10]:>10} "
            f"{r['status']}"
        )
    print(f"\nOverall: {report['overall']} ({n_pass} PASS / {n_fail} FAIL)")
    print(f"Wrote {out}")
    return report


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    verify(n_bootstrap=args.bootstrap_resamples)


if __name__ == "__main__":
    main()

"""CLI entry point for controlled CriticBench experiments.

Examples (from V2_langSmith_Criticbench/):
  python -m experiments.runner --condition full_ccore
  python -m experiments.runner --condition all --limit 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.aggregate_metrics import summarize_condition
from evaluation.criticbench_loader import load_criticbench, load_local_jsonl, save_smoke_fixture
from experiments.accounting import LEDGER
from experiments.config import CONDITION_NAMES, ExperimentCondition, get_config, write_default_config_files
from experiments.io import (
    ensure_results_dirs,
    per_example_path,
    read_jsonl,
    write_jsonl,
)
from experiments.pipeline import run_example, warm_up_model


def _load_examples(limit: Optional[int], fixture: Optional[str]) -> List[dict]:
    if fixture:
        return load_local_jsonl(Path(fixture))[: limit or None]
    try:
        return load_criticbench(limit=limit)
    except Exception as e:
        print(f"[runner] CriticBench load failed ({e}); using smoke fixture.")
        path = save_smoke_fixture(n=limit or 10)
        return load_local_jsonl(path)


def _ccore_budgets() -> Dict[str, int]:
    rows = read_jsonl(per_example_path("full_ccore"))
    return {str(r["example_id"]): int(r.get("total_tokens") or 0) for r in rows}


def run_condition(condition: ExperimentCondition, examples: List[dict], *, append: bool = False) -> List[dict]:
    cfg = get_config(condition)
    out_path = per_example_path(condition)
    existing = {str(r["example_id"]): r for r in read_jsonl(out_path)} if append else {}
    results = list(existing.values()) if append else []
    budgets = _ccore_budgets() if condition == "token_matched_single_agent" else {}

    # Warm-up once before timed benchmark work.
    try:
        from llm import llm

        warm_up_model(llm)
    except Exception as e:
        print(f"[runner] warm-up unavailable: {e}")

    for i, ex in enumerate(examples):
        eid = str(ex["example_id"])
        if append and eid in existing:
            print(f"[{condition}] skip cached {eid}")
            continue
        print(f"[{condition}] ({i+1}/{len(examples)}) example_id={eid}")
        kwargs = {}
        if condition == "token_matched_single_agent":
            budget = budgets.get(eid)
            if budget is None:
                # Fallback: require full_ccore first; if missing, use manuscript mean as last resort warning.
                print(
                    f"[runner] WARNING: no full_ccore token budget for {eid}. "
                    "Run full_ccore first for proper per-query matching."
                )
                budget = 9850
            kwargs["ccore_token_budget"] = budget
        rec = run_example(ex, cfg, **kwargs)
        # Replace if re-running
        results = [r for r in results if str(r["example_id"]) != eid]
        results.append(rec)
        write_jsonl(out_path, sorted(results, key=lambda r: int(r["example_id"]) if str(r["example_id"]).isdigit() else str(r["example_id"])))

    summarize_condition(condition)
    return results


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="CCoRe CriticBench controlled experiments")
    parser.add_argument(
        "--condition",
        required=True,
        help="full_ccore | self_reflection | no_refinement | no_voting | token_matched_single_agent | all",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples (smoke test)")
    parser.add_argument("--fixture", type=str, default=None, help="Optional local JSONL fixture path")
    parser.add_argument("--append", action="store_true", help="Skip example_ids already present in results")
    parser.add_argument("--write-configs", action="store_true", help="Write configs/*.json and exit")
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use deterministic mock LLM for offline smoke tests (not for manuscript numbers)",
    )
    args = parser.parse_args(argv)

    ensure_results_dirs()
    write_default_config_files()
    if args.write_configs:
        print("Wrote configs/ JSON files.")
        return

    if args.mock_llm:
        from experiments.mock_llm import install_mock_llm
        from experiments.llm_proxy import install_accounting_proxy
        from interview.Interview import Interview

        install_mock_llm()
        install_accounting_proxy(stage="llm_call")
        Interview.save_qsts_to_file = lambda self: None  # type: ignore
        Interview.save_answers_to_file = lambda self: None  # type: ignore
        print("[runner] MOCK LLM enabled — outputs are structural only, not manuscript results.")

    examples = _load_examples(args.limit, args.fixture)
    print(f"Loaded {len(examples)} examples.")

    if args.condition == "all":
        # Full CCoRe first so token_matched can read per-query budgets.
        order = [
            "full_ccore",
            "self_reflection",
            "no_refinement",
            "no_voting",
            "token_matched_single_agent",
        ]
        for cond in order:
            run_condition(cond, examples, append=args.append)
    else:
        if args.condition not in CONDITION_NAMES:
            raise SystemExit(f"Unknown condition {args.condition}. Expected {CONDITION_NAMES} or all")
        run_condition(args.condition, examples, append=args.append)


if __name__ == "__main__":
    main()

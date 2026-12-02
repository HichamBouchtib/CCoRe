"""Compatibility entry point for CriticBench evaluation.

Primary metrics no longer use Qwen2.5-3B as an LLM judge.
Use the evaluation/ and analysis/ packages instead.

Examples:
  python -m evaluation.aggregate_metrics
  python -m analysis.summarize_results
  python -m analysis.verify_manuscript_results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="CCoRe CriticBench evaluation (CRITICBENCH-aligned, no Qwen-as-judge)"
    )
    parser.add_argument(
        "--mode",
        choices=["aggregate", "summarize", "verify", "bootstrap", "mcnemar"],
        default="aggregate",
    )
    args, rest = parser.parse_known_args(argv)

    if args.mode == "aggregate":
        from evaluation.aggregate_metrics import main as m

        m(rest)
    elif args.mode == "summarize":
        from analysis.summarize_results import main as m

        m()
    elif args.mode == "verify":
        from analysis.verify_manuscript_results import main as m

        m(rest)
    elif args.mode == "bootstrap":
        from analysis.paired_bootstrap import main as m

        m(rest)
    elif args.mode == "mcnemar":
        from analysis.mcnemar import main as m

        m(rest)


if __name__ == "__main__":
    main()

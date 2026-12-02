"""Write results/MANIFEST.json from real git / environment values."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from experiments.config import (
    BENCHMARK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONDITION_NAMES,
    DEFAULT_MODEL,
    LANGCHAIN_VERSION,
    LANGGRAPH_VERSION,
    LANGSMITH_VERSION,
    PYTHON_VERSION,
)


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(REPO), text=True).strip()
    except Exception:
        return "UNKNOWN"


def main():
    manifest = {
        "repository_commit": _git("rev-parse", "HEAD"),
        "repository_commit_short": _git("rev-parse", "--short", "HEAD"),
        "dirty_worktree": bool(_git("status", "--porcelain")),
        "model": DEFAULT_MODEL,
        "benchmark": "llm-agents/CriticBench",
        "number_of_examples": BENCHMARK_SIZE,
        "conditions": list(CONDITION_NAMES),
        "software_versions": {
            "python_target": PYTHON_VERSION,
            "python_runtime": platform.python_version(),
            "langgraph": LANGGRAPH_VERSION,
            "langchain": LANGCHAIN_VERSION,
            "langsmith": LANGSMITH_VERSION,
            "platform": platform.platform(),
        },
        "hardware": {
            "manuscript": {
                "machine": "Dell Precision 3460",
                "gpu": "NVIDIA RTX A2000",
                "vram_gb": 12,
            },
            "runtime_note": "Fill runtime host details when re-running locally.",
        },
        "statistics": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "mcnemar": "exact binomial / scipy.stats.mcnemar(exact=True) when available",
        },
        "result_files": [
            "results/generation_cache.jsonl",
            *[f"results/{c}/per_example.jsonl" for c in CONDITION_NAMES],
            *[f"results/{c}/summary.json" for c in CONDITION_NAMES],
            *[f"results/{c}/domain_summary.json" for c in CONDITION_NAMES],
        ],
        "analysis_files": [
            "results/statistical_analysis/paired_bootstrap.json",
            "results/statistical_analysis/mcnemar.json",
            "results/statistical_analysis/manuscript_verification.json",
        ],
        "execution_date": datetime.now(timezone.utc).isoformat(),
    }
    out = ROOT / "results" / "MANIFEST.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

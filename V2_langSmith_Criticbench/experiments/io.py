"""JSONL / summary IO helpers for experiment results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import RESULTS_DIR


def ensure_results_dirs() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for cond in (
        "full_ccore",
        "self_reflection",
        "no_refinement",
        "no_voting",
        "token_matched_single_agent",
        "statistical_analysis",
    ):
        (RESULTS_DIR / cond).mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def generation_cache_path() -> Path:
    ensure_results_dirs()
    return RESULTS_DIR / "generation_cache.jsonl"


def condition_dir(condition: str) -> Path:
    ensure_results_dirs()
    d = RESULTS_DIR / condition
    d.mkdir(parents=True, exist_ok=True)
    return d


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_generation_cache() -> Dict[str, Dict[str, Any]]:
    cache = {}
    for row in read_jsonl(generation_cache_path()):
        cache[str(row["example_id"])] = row
    return cache


def upsert_generation_cache(record: Dict[str, Any]) -> None:
    cache = load_generation_cache()
    cache[str(record["example_id"])] = record
    write_jsonl(generation_cache_path(), [cache[k] for k in sorted(cache, key=lambda x: int(x) if str(x).isdigit() else str(x))])


def per_example_path(condition: str) -> Path:
    return condition_dir(condition) / "per_example.jsonl"


def summary_path(condition: str) -> Path:
    return condition_dir(condition) / "summary.json"


def domain_summary_path(condition: str) -> Path:
    return condition_dir(condition) / "domain_summary.json"

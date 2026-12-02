"""Load CriticBench examples for local reproducible runs.

Prefers a local JSON/JSONL cache under Datasets/, otherwise loads from Hugging Face.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CACHE = PACKAGE_ROOT / "Datasets" / "criticbench_test.jsonl"
HF_NAME = "llm-agents/CriticBench"


def _normalize_example(item: Dict[str, Any], idx: Optional[int] = None) -> Dict[str, Any]:
    example_id = item.get("id", idx if idx is not None else item.get("example_id"))
    answers = item.get("answer", item.get("reference_answer", []))
    if isinstance(answers, str):
        answers = [answers]
    label = item.get("response_label", item.get("candidate_correctness_label"))
    if isinstance(label, str):
        label = label.strip().lower() in {"true", "1", "correct", "yes"}
    return {
        "example_id": str(example_id),
        "domain": item.get("question_type", item.get("domain", item.get("topic", "General"))),
        "question": item.get("question", item.get("query", "")),
        "candidate_response": item.get("response", item.get("candidate_response", "")),
        "candidate_correctness_label": bool(label) if label is not None else None,
        "reference_answer": list(answers) if answers is not None else [],
        "question_source": item.get("question_source"),
        "model_source": item.get("model_source"),
        "topic": item.get("question_type", item.get("topic", "General")),
    }


def load_local_jsonl(path: Path = LOCAL_CACHE) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rows.append(_normalize_example(json.loads(line), idx=i))
    return rows


def load_from_huggingface(split: str = "test", limit: Optional[int] = None) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(HF_NAME, split=split)
    rows = []
    for i, item in enumerate(ds):
        if limit is not None and i >= limit:
            break
        rows.append(_normalize_example(dict(item), idx=i))
    return rows


def load_criticbench(limit: Optional[int] = None, prefer_local: bool = True) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if prefer_local:
        rows = load_local_jsonl()
    if not rows:
        try:
            rows = load_from_huggingface(limit=limit)
            # Persist a local cache for offline re-use (no secrets).
            LOCAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with LOCAL_CACHE.open("w", encoding="utf-8") as f:
                for r in rows if limit is None else rows[:limit]:
                    # Store HF-native-ish fields for transparency.
                    f.write(
                        json.dumps(
                            {
                                "id": r["example_id"],
                                "question": r["question"],
                                "response": r["candidate_response"],
                                "answer": r["reference_answer"],
                                "response_label": r["candidate_correctness_label"],
                                "question_type": r["domain"],
                                "question_source": r.get("question_source"),
                                "model_source": r.get("model_source"),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        except Exception as e:
            raise RuntimeError(
                f"Could not load CriticBench. Place a local cache at {LOCAL_CACHE} "
                f"or install `datasets` and authenticate to Hugging Face. Underlying error: {e}"
            ) from e
    if limit is not None:
        rows = rows[:limit]
    return rows


def save_smoke_fixture(n: int = 10) -> Path:
    """Create a tiny offline fixture for tests when HF is unavailable."""
    fixture = PACKAGE_ROOT / "Datasets" / "smoke_fixture.jsonl"
    samples = [
        {
            "id": i,
            "question": f"What is {i}+{i}?",
            "response": str(2 * i) if i % 2 == 0 else str(2 * i + 1),
            "answer": [str(2 * i)],
            "response_label": (i % 2 == 0),
            "question_type": ["Mathematical Reasoning", "Commonsense Reasoning", "Code Generation", "Symbolic Reasoning", "Algorithmic task"][i % 5],
            "question_source": "fixture",
            "model_source": "fixture",
        }
        for i in range(n)
    ]
    fixture.parent.mkdir(parents=True, exist_ok=True)
    with fixture.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    return fixture

"""CRITICBENCH-aligned evaluation (no Qwen-as-judge for primary metrics)."""

from .aggregate_metrics import compute_aggregate, main as aggregate_main
from .critique_eval import critique_f1, score_critique
from .correction_eval import score_correction
from .generation_eval import score_generation

__all__ = [
    "score_generation",
    "score_critique",
    "score_correction",
    "critique_f1",
    "compute_aggregate",
    "aggregate_main",
]

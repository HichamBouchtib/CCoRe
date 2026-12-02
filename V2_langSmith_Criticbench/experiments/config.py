"""Experiment condition configuration.

Each named condition maps unambiguously onto explicit control flags.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

ExperimentCondition = Literal[
    "full_ccore",
    "self_reflection",
    "no_refinement",
    "no_voting",
    "token_matched_single_agent",
]

CONDITION_NAMES: List[ExperimentCondition] = [
    "full_ccore",
    "self_reflection",
    "no_refinement",
    "no_voting",
    "token_matched_single_agent",
]

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PACKAGE_ROOT / "configs"
RESULTS_DIR = PACKAGE_ROOT / "results"

# Real decoding values from llm.py (ChatOllama temperature=0; top_p left at Ollama default).
DEFAULT_MODEL = "qwen2.5:latest"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 0.9  # Ollama ChatOllama default when unset
BENCHMARK_SIZE = 3825
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42
PYTHON_VERSION = "3.11"
LANGGRAPH_VERSION = "0.4.2"
LANGCHAIN_VERSION = "0.3.19"
LANGSMITH_VERSION = "0.3.9"

# Fixed deterministic WiserAgent ordering used by no_voting when selecting
# the first valid refined TaskGraph.
FIXED_WISERAGENT_ORDER = [
    "Mathematical Reasoner",
    "Commonsense Analyst",
    "Symbolic Reasoner",
    "Code Specialist",
    "Algorithmic Solver",
]

# Token-matched single-agent: stop when cumulative tokens reach
# target * (1 - tolerance) and continue until target * (1 + tolerance) or max rounds.
TOKEN_MATCH_TOLERANCE = 0.05
TOKEN_MATCH_MAX_ROUNDS = 8


@dataclass
class ExperimentConfig:
    condition: ExperimentCondition
    cross_agent_critique: bool
    enable_refinement: bool
    enable_voting: bool
    enable_taskgraph: bool
    token_match_to_ccore: bool
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    max_num_turns: int = 3
    wiseragent_order: List[str] = field(default_factory=lambda: list(FIXED_WISERAGENT_ORDER))
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    bootstrap_seed: int = BOOTSTRAP_SEED
    benchmark_size: int = BENCHMARK_SIZE
    token_match_tolerance: float = TOKEN_MATCH_TOLERANCE
    token_match_max_rounds: int = TOKEN_MATCH_MAX_ROUNDS
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _base(**overrides: Any) -> ExperimentConfig:
    defaults = dict(
        condition="full_ccore",
        cross_agent_critique=True,
        enable_refinement=True,
        enable_voting=True,
        enable_taskgraph=True,
        token_match_to_ccore=False,
    )
    defaults.update(overrides)
    return ExperimentConfig(**defaults)


CONFIGS: Dict[ExperimentCondition, ExperimentConfig] = {
    "full_ccore": _base(
        condition="full_ccore",
        cross_agent_critique=True,
        enable_refinement=True,
        enable_voting=True,
        enable_taskgraph=True,
        token_match_to_ccore=False,
        description=(
            "Full CCoRe: cross-agent DeepMonologue over competing TaskGraphs, "
            "refinement, peer voting (self-votes excluded), dependency-aware execution, "
            "structured critique, and correction. Wisdom Score is updated after selection "
            "and is not used as a voting weight."
        ),
    ),
    "self_reflection": _base(
        condition="self_reflection",
        cross_agent_critique=False,
        enable_refinement=True,
        enable_voting=True,
        enable_taskgraph=True,
        token_match_to_ccore=False,
        description=(
            "Self-Reflection control: matched agents/TaskGraphs/depth/voting/executor, "
            "but each agent may inspect only its own TaskGraph."
        ),
    ),
    "no_refinement": _base(
        condition="no_refinement",
        cross_agent_critique=True,
        enable_refinement=False,
        enable_voting=True,
        enable_taskgraph=True,
        token_match_to_ccore=False,
        description=(
            "No-Refinement control: TaskGraph generation, cross-agent critique, voting, "
            "and execution are preserved; refinement is skipped."
        ),
    ),
    "no_voting": _base(
        condition="no_voting",
        cross_agent_critique=True,
        enable_refinement=True,
        enable_voting=False,
        enable_taskgraph=True,
        token_match_to_ccore=False,
        description=(
            "No-Voting control: refinement retained; selected graph is the first valid "
            "refined TaskGraph under FIXED_WISERAGENT_ORDER."
        ),
    ),
    "token_matched_single_agent": _base(
        condition="token_matched_single_agent",
        cross_agent_critique=False,
        enable_refinement=False,
        enable_voting=False,
        enable_taskgraph=False,
        token_match_to_ccore=True,
        description=(
            "Token-matched single-agent: iterative self-critique/revision until per-query "
            "token budget approximately matches Full CCoRe for the same example_id."
        ),
    ),
}


def get_config(condition: ExperimentCondition) -> ExperimentConfig:
    if condition not in CONFIGS:
        raise ValueError(f"Unknown condition: {condition}. Expected one of {CONDITION_NAMES}")
    return CONFIGS[condition]


def load_config_json(condition: ExperimentCondition) -> Dict[str, Any]:
    path = CONFIGS_DIR / f"{condition}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return get_config(condition).to_dict()


def write_default_config_files() -> None:
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    for name, cfg in CONFIGS.items():
        path = CONFIGS_DIR / f"{name}.json"
        path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    evaluation = {
        "benchmark": "llm-agents/CriticBench",
        "benchmark_size": BENCHMARK_SIZE,
        "split": "test",
        "model": DEFAULT_MODEL,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "python": PYTHON_VERSION,
        "langgraph": LANGGRAPH_VERSION,
        "langchain": LANGCHAIN_VERSION,
        "langsmith": LANGSMITH_VERSION,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "critique_metric": "F1 of predicted verdict vs response_label (incorrect class)",
        "generation_metric": "task-specific / normalized match vs reference answer list",
        "correction_metric": "task-specific / normalized match vs reference answer list",
        "primary_evaluator": "deterministic CriticBench-aligned (no Qwen-as-judge)",
        "wisdom_score_role": "longitudinal post-selection state only; not a voting weight",
        "fixed_wiseragent_order_for_no_voting": FIXED_WISERAGENT_ORDER,
        "token_match_tolerance": TOKEN_MATCH_TOLERANCE,
    }
    (CONFIGS_DIR / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )

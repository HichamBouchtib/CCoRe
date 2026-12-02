"""Shared CCoRe CriticBench pipeline with explicit control flags."""
from __future__ import annotations

import json
import time
import traceback
from typing import Any, Dict, List, Optional

from experiments.accounting import LEDGER
from experiments.config import ExperimentConfig, FIXED_WISERAGENT_ORDER
from experiments.io import load_generation_cache, upsert_generation_cache
from evaluation.correction_eval import score_correction
from evaluation.critique_eval import gold_label_from_benchmark, score_critique
from evaluation.generation_eval import score_generation


def _ensure_imports():
    from state import State
    from tools.context import Context
    from GraphFlow.wiseragents_creation import create_wiseragents
    from GraphFlow.TG_generation import generate_task_graphs
    from GraphFlow.generate_interv_qsts import generate_questions
    from GraphFlow.generate_Interv_anwrs import generate_answers
    from GraphFlow.tool_calling import tool_calling
    from GraphFlow.maybe_refine import maybe_refine_task_graphs
    from GraphFlow.select_taskgraph import select_taskgraph
    from GraphFlow.execute_taskgraph import execute_selected_taskgraph
    from GraphFlow.critique_response import Critique_response
    from GraphFlow.correction_response import Correction_response
    from GraphFlow.generation_response import Generation_response
    from llm import llm

    return {
        "State": State,
        "Context": Context,
        "create_wiseragents": create_wiseragents,
        "generate_task_graphs": generate_task_graphs,
        "generate_questions": generate_questions,
        "generate_answers": generate_answers,
        "tool_calling": tool_calling,
        "maybe_refine_task_graphs": maybe_refine_task_graphs,
        "select_taskgraph": select_taskgraph,
        "execute_selected_taskgraph": execute_selected_taskgraph,
        "Critique_response": Critique_response,
        "Correction_response": Correction_response,
        "Generation_response": Generation_response,
        "llm": llm,
    }


def warm_up_model(llm) -> None:
    """One explicit warm-up invocation excluded from benchmark timing."""
    from langchain_core.messages import HumanMessage

    try:
        llm.invoke([HumanMessage(content="Reply with OK.")])
    except Exception as e:
        print(f"[warmup] skipped/failed: {e}")


def run_cached_generation(example: Dict[str, Any], cfg: ExperimentConfig, mods: Dict[str, Any]) -> Dict[str, Any]:
    """Create or reuse the shared Generation artifact for this example_id."""
    cache = load_generation_cache()
    eid = str(example["example_id"])
    if eid in cache:
        return cache[eid]

    LEDGER.reset(condition="generation_cache", example_id=eid, model=cfg.model)
    State = mods["State"]
    Context = mods["Context"]
    state = State(
        topic=example.get("topic") or example.get("domain") or "General",
        query=example["question"],
        WS=50,
        wiseragents=[],
        tg_candidates=[],
        tg_chosen=None,
        context=Context(),
        interview=[],
        human_wiseragent_feedback="",
        feedback_handled=True,
        max_num_turns=cfg.max_num_turns,
        g_response="",
        q_response="",
        c_response="",
        messages=[],
        example_id=eid,
        domain=example.get("domain"),
        candidate_response=example.get("candidate_response"),
        candidate_correctness_label=example.get("candidate_correctness_label"),
        reference_answer=example.get("reference_answer"),
        experiment_condition="generation_cache",
        cross_agent_critique=True,
        enable_refinement=True,
        enable_voting=True,
        enable_taskgraph=True,
        prompt_audit=[],
        call_records=[],
    )

    t0 = time.perf_counter()
    # Create wiseragents then generation (same path as graph for Generation quality)
    state = mods["create_wiseragents"](state)
    state = mods["Generation_response"](state)
    latency = time.perf_counter() - t0
    agg = LEDGER.aggregate()
    gen_text = state.get("g_response") or state.get("generation_response") or ""
    gen_score = score_generation(gen_text, example.get("reference_answer"))["generation_score"]

    record = {
        "example_id": eid,
        "domain": example.get("domain"),
        "question": example["question"],
        "generation_response": gen_text,
        "generation_score": gen_score,
        "input_tokens": agg["input_tokens"],
        "output_tokens": agg["output_tokens"],
        "total_tokens": agg["total_tokens"],
        "latency_seconds": latency,
        "model": cfg.model,
        "decoding": {"temperature": cfg.temperature, "top_p": cfg.top_p},
        "wiseragents_snapshot": [
            {"name": a.name, "domain_expertise": a.domain_expertise, "WS": a.WS}
            for a in (state.get("wiseragents") or [])
        ],
    }
    upsert_generation_cache(record)
    return record


def _serialize_tg(tg) -> Optional[Dict[str, Any]]:
    if tg is None:
        return None
    if hasattr(tg, "to_json"):
        return tg.to_json()
    return dict(tg) if isinstance(tg, dict) else {"repr": str(tg)}


def run_token_matched_single_agent(
    example: Dict[str, Any],
    cfg: ExperimentConfig,
    generation: Dict[str, Any],
    target_tokens: int,
    mods: Dict[str, Any],
) -> Dict[str, Any]:
    """Iterative self-critique/revision until tokens ≈ Full CCoRe budget for this query."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from GraphFlow.critique_response import CritiqueOutput

    llm = mods["llm"]
    eid = str(example["example_id"])
    LEDGER.reset(condition=cfg.condition, example_id=eid, model=cfg.model)
    t0 = time.perf_counter()

    question = example["question"]
    candidate = example.get("candidate_response") or ""
    draft = candidate
    critique_verdict = None
    critique_rationale = None
    rounds = 0
    tol = cfg.token_match_tolerance
    min_tokens = int(target_tokens * (1.0 - tol))
    max_tokens = int(target_tokens * (1.0 + tol))

    # Deterministic stopping: continue while under min_tokens and rounds < max;
    # stop once total_tokens >= min_tokens (and prefer staying <= max_tokens).
    while rounds < cfg.token_match_max_rounds:
        rounds += 1
        crit_prompt = (
            "You are a critique-only evaluator. Do NOT answer the question directly.\n"
            f"Question: {question}\nCandidate: {draft}\n"
            'Return JSON {"verdict":"correct"|"incorrect","critique":"..." }'
        )
        if hasattr(llm, "set_stage"):
            llm.set_stage("self_critique")
        crit = llm.with_structured_output(CritiqueOutput).invoke(
            [SystemMessage(content=crit_prompt), HumanMessage(content="Critique now.")]
        )
        critique_verdict = str(getattr(crit, "verdict", "incorrect")).lower()
        critique_rationale = str(getattr(crit, "critique", ""))

        rev_prompt = (
            "Revise the candidate answer using the critique. Output only the corrected answer.\n"
            f"Question: {question}\nCandidate: {draft}\nCritique: {critique_rationale}"
        )
        if hasattr(llm, "set_stage"):
            llm.set_stage("self_revision")
        rev = llm.invoke([SystemMessage(content=rev_prompt), HumanMessage(content="Correct now.")])
        draft = getattr(rev, "content", str(rev))

        total = LEDGER.aggregate()["total_tokens"]
        if total >= min_tokens:
            break
        if total >= max_tokens:
            break

    latency = time.perf_counter() - t0
    agg = LEDGER.aggregate()
    actual = agg["total_tokens"]
    return _finalize_record(
        example=example,
        cfg=cfg,
        generation=generation,
        critique_verdict=critique_verdict,
        critique_rationale=critique_rationale,
        correction_response=draft,
        selected_taskgraph=None,
        task_execution_order=[],
        task_outputs={},
        execution_trace={"mode": "token_matched_single_agent", "rounds": rounds},
        agg=agg,
        latency=latency,
        extra={
            "target_ccore_tokens": target_tokens,
            "actual_single_agent_tokens": actual,
            "absolute_token_difference": abs(actual - target_tokens),
            "relative_token_difference": (abs(actual - target_tokens) / target_tokens) if target_tokens else None,
            "token_match_rounds": rounds,
            "prompt_audit": [],
        },
        error=None,
    )


def run_ccore_condition(
    example: Dict[str, Any],
    cfg: ExperimentConfig,
    generation: Dict[str, Any],
    mods: Dict[str, Any],
) -> Dict[str, Any]:
    State = mods["State"]
    Context = mods["Context"]
    eid = str(example["example_id"])
    LEDGER.reset(condition=cfg.condition, example_id=eid, model=cfg.model)

    state = State(
        topic=example.get("topic") or example.get("domain") or "General",
        query=example["question"],
        WS=50,
        wiseragents=[],
        tg_candidates=[],
        tg_chosen=None,
        context=Context(),
        interview=[],
        human_wiseragent_feedback="",
        feedback_handled=True,
        max_num_turns=cfg.max_num_turns,
        g_response=generation.get("generation_response") or "",
        generation_response=generation.get("generation_response") or "",
        q_response="",
        c_response="",
        messages=[],
        example_id=eid,
        domain=example.get("domain"),
        candidate_response=example.get("candidate_response"),
        candidate_correctness_label=example.get("candidate_correctness_label"),
        reference_answer=example.get("reference_answer"),
        experiment_condition=cfg.condition,
        cross_agent_critique=cfg.cross_agent_critique,
        enable_refinement=cfg.enable_refinement,
        enable_voting=cfg.enable_voting,
        enable_taskgraph=cfg.enable_taskgraph,
        wiseragent_order=list(cfg.wiseragent_order or FIXED_WISERAGENT_ORDER),
        prompt_audit=[],
        call_records=[],
    )

    error = None
    t0 = time.perf_counter()
    try:
        # Reuse cached Generation — do NOT regenerate.
        state["g_response"] = generation.get("generation_response") or ""
        state["generation_response"] = state["g_response"]

        state = mods["create_wiseragents"](state)
        # Restore generation after agent creation (create_wiseragents does not touch it).
        state["g_response"] = generation.get("generation_response") or ""
        state["generation_response"] = state["g_response"]

        if cfg.enable_taskgraph:
            state = mods["generate_task_graphs"](state)
            state = mods["generate_questions"](state)
            state = mods["tool_calling"](state)
            state = mods["generate_answers"](state)
            state = mods["maybe_refine_task_graphs"](state)
            state = mods["select_taskgraph"](state)
            state = mods["execute_selected_taskgraph"](state)

        state = mods["Critique_response"](state)
        state = mods["Correction_response"](state)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    latency = time.perf_counter() - t0
    agg = LEDGER.aggregate()
    trace = state.get("execution_trace") or {}
    return _finalize_record(
        example=example,
        cfg=cfg,
        generation=generation,
        critique_verdict=state.get("critique_verdict"),
        critique_rationale=state.get("critique_rationale"),
        correction_response=state.get("correction_response") or state.get("c_response") or "",
        selected_taskgraph=_serialize_tg(state.get("tg_chosen")),
        task_execution_order=(trace.get("execution_order") if isinstance(trace, dict) else []),
        task_outputs=state.get("task_outputs") or {},
        execution_trace=trace if isinstance(trace, dict) else {"raw": str(trace)},
        agg=agg,
        latency=latency,
        extra={
            "prompt_audit": state.get("prompt_audit") or [],
            "wiseragent_order": state.get("wiseragent_order"),
            "flags": {
                "cross_agent_critique": cfg.cross_agent_critique,
                "enable_refinement": cfg.enable_refinement,
                "enable_voting": cfg.enable_voting,
                "enable_taskgraph": cfg.enable_taskgraph,
                "token_match_to_ccore": cfg.token_match_to_ccore,
            },
        },
        error=error or state.get("error"),
    )


def _finalize_record(
    *,
    example,
    cfg,
    generation,
    critique_verdict,
    critique_rationale,
    correction_response,
    selected_taskgraph,
    task_execution_order,
    task_outputs,
    execution_trace,
    agg,
    latency,
    extra,
    error,
) -> Dict[str, Any]:
    gen_score = generation.get("generation_score")
    if gen_score is None:
        gen_score = score_generation(
            generation.get("generation_response") or "", example.get("reference_answer")
        )["generation_score"]

    crit = score_critique(critique_verdict, example.get("candidate_correctness_label"))
    corr = score_correction(correction_response or "", example.get("reference_answer"))

    record = {
        "example_id": str(example["example_id"]),
        "domain": example.get("domain"),
        "condition": cfg.condition,
        "question": example.get("question"),
        "candidate_response": example.get("candidate_response"),
        "candidate_correctness_label": example.get("candidate_correctness_label"),
        "reference_answer": example.get("reference_answer"),
        "cached_generation": generation.get("generation_response"),
        "generation_score": gen_score,
        "critique_verdict": crit["critique_pred"] or critique_verdict,
        "critique_rationale": critique_rationale,
        "critique_gold_label": crit["critique_gold_label"],
        "correction_response": correction_response,
        "correction_score": corr["correction_score"],
        "selected_taskgraph": selected_taskgraph,
        "task_execution_order": task_execution_order,
        "task_outputs": task_outputs,
        "execution_trace_summary": {
            "execution_order": (execution_trace or {}).get("execution_order"),
            "terminal_outputs": (execution_trace or {}).get("terminal_outputs"),
            "error": (execution_trace or {}).get("error"),
            "llm_call_count": (execution_trace or {}).get("llm_call_count"),
        },
        "input_tokens": agg.get("input_tokens", 0),
        "output_tokens": agg.get("output_tokens", 0),
        "total_tokens": agg.get("total_tokens", 0),
        "llm_calls": agg.get("llm_calls", 0),
        "latency_seconds": latency,
        "model": cfg.model,
        "decoding": {"temperature": cfg.temperature, "top_p": cfg.top_p},
        "call_records": agg.get("call_records", []),
        "error": error,
        "evaluator": {
            "generation": "deterministic",
            "critique": "verdict_vs_response_label",
            "correction": "deterministic",
            "llm_judge_used": False,
        },
    }
    record.update(extra or {})
    return record


def run_example(
    example: Dict[str, Any],
    cfg: ExperimentConfig,
    *,
    ccore_token_budget: Optional[int] = None,
    skip_warmup: bool = True,
) -> Dict[str, Any]:
    mods = _ensure_imports()
    try:
        from experiments.llm_proxy import install_accounting_proxy

        install_accounting_proxy(stage="llm_call")
    except Exception as e:
        print(f"[pipeline] accounting proxy not installed: {e}")
    generation = run_cached_generation(example, cfg, mods)

    if cfg.token_match_to_ccore:
        if ccore_token_budget is None:
            raise ValueError(
                "token_matched_single_agent requires ccore_token_budget from full_ccore for this example_id"
            )
        return run_token_matched_single_agent(example, cfg, generation, ccore_token_budget, mods)

    return run_ccore_condition(example, cfg, generation, mods)

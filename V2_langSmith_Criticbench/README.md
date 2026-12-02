# 1. CCoRe CRITICBENCH Reproducibility Package

This directory (`V2_langSmith_Criticbench/`) is the peer-review reproducibility package for:

**CCoRe: Cooperative-Competitive Reasoning LLM-based Multi-Agent Framework**

It implements five controlled conditions on [CRITICBENCH](https://huggingface.co/datasets/llm-agents/CriticBench) with cached Generation, dependency-aware TaskGraph execution, deterministic scoring (no Qwen-as-judge for primary metrics), token/latency accounting, paired bootstrap CIs, and McNemar tests.

# 2. What this directory reproduces

- Generation accuracy from a **single cached Generation** reused by all post-generation conditions
- Critique F1 from structured verdicts vs benchmark `response_label`
- Correction accuracy from task-specific / normalized answer matching
- Controlled ablations: Full CCoRe, Self-Reflection, No-Refinement, No-Voting, Token-Matched Single-Agent
- Mean tokens / LLM calls / wall-clock latency per query
- Domain-level metrics
- Paired bootstrap 95% CIs (10,000 resamples, seed 42)
- McNemar tests on paired Correction correctness
- Manuscript verification against saved raw outputs (`analysis/verify_manuscript_results.py`)

# 3. Repository structure

```
V2_langSmith_Criticbench/
  experiments/          # condition configs + runner + accounting + IO
  evaluation/           # CRITICBENCH-aligned scoring (no LLM judge)
  analysis/             # bootstrap, McNemar, manuscript verification
  GraphFlow/            # CCoRe nodes (TG gen/refine/vote, DeepMonologue, execute_taskgraph)
  configs/              # explicit JSON configs per condition
  results/              # per-example outputs + summaries + stats
  tests/                # protocol property tests
  REPRODUCIBILITY.md
```

# 4. Requirements

- Python **3.11** (package developed against 3.11; see `requirements.txt`)
- LangGraph **0.4.2**, LangChain **0.3.19**, LangSmith **0.3.9**
- Ollama with **Qwen2.5-3B** (`qwen2.5:latest`)
- Optional: Hugging Face `datasets` to download CriticBench; or place a local JSONL cache

```bash
cd V2_langSmith_Criticbench
python -m pip install -r requirements.txt
python -m pip install pytest scipy transformers  # tests + exact McNemar + tokenizer fallback
```

# 5. Ollama / Qwen2.5-3B setup

```bash
ollama pull qwen2.5:latest
ollama serve
```

Decoding (from `llm.py`):

- `temperature = 0.0`
- `top_p = 0.9`

# 6. Environment variables

Copy `.env.example` → `.env` and fill locally. **Never commit `.env`.**

```bash
cp .env.example .env
```

Relevant keys: `LANGSMITH_API_KEY`, `TAVILY_API_KEY`, `HF_TOKEN`, `LANGCHAIN_TRACING_V2=false`, `OLLAMA_MODEL=qwen2.5:latest`.

Tracing is optional. Local evaluation of saved results needs **no** API keys.

# 7. CRITICBENCH dataset setup

Preferred offline path: `Datasets/criticbench_test.jsonl` (auto-created on first HF load).

```bash
# Optional: download via Hugging Face (requires HF_TOKEN in .env)
python -c "from evaluation.criticbench_loader import load_criticbench; print(len(load_criticbench()))"
```

Benchmark size: **3825** test examples. Fields used:

- `question`, `response` (candidate), `answer` (reference list), `response_label` (bool), `question_type` (domain), `id`

# 8. Generation caching

Generation is produced **once** per `example_id` and stored in:

`results/generation_cache.jsonl`

All five controlled conditions reuse the same `generation_response` for that ID. Do not regenerate per ablation.

# 9. Experimental conditions

| Condition | Key difference |
|-----------|----------------|
| `full_ccore` | Cross-agent TG critique + refine + vote + execute |
| `self_reflection` | Same machinery, but agents see **only own** TG |
| `no_refinement` | Skip refine; vote on original TGs |
| `no_voting` | Skip vote; first valid refined TG by fixed agent order |
| `token_matched_single_agent` | No WiserAgents/TGs; iterate until ≈ Full CCoRe tokens/query |

Flags live in `experiments/config.py` and `configs/*.json`.

# 10. Full CCoRe

Cross-agent DeepMonologue over competing TaskGraphs → optional tools → refine → peer vote (self-votes excluded; mean peer score) → **dependency-aware TaskGraph execution** → structured Critique → Correction.

Wisdom Score is updated **after** selection as longitudinal state and is **not** a voting weight.

# 11. Self-Reflection Control

Matched agents, TG generation, depth, refine, vote, executor, decoding. Critical difference: prompts contain only the agent’s own TaskGraph. Automated test: `tests/test_self_reflection_isolation.py`.

# 12. No-Refinement Control

Preserves generation, cross-agent critique, voting, execution; skips `refine_task_graphs`.

# 13. No-Voting Control

Preserves refine + execution; selects first valid refined TG under `FIXED_WISERAGENT_ORDER` recorded in metadata / configs.

# 14. Token-Matched Single-Agent

Per-query token budget taken from the same `example_id`’s Full CCoRe `total_tokens`. Iterative self-critique/revision with documented tolerance (`token_match_tolerance=0.05`). Records `target_ccore_tokens`, `actual_single_agent_tokens`, absolute/relative differences.

# 15. Dependency-Aware TaskGraph Execution

Implemented in `GraphFlow/execute_taskgraph.py`:

- Validates task IDs in `orders`
- Builds DAG, detects cycles
- Topological execution; predecessors must finish first
- Propagates node outputs; returns structured execution trace

Integrated **after** plan selection and **before** Critique synthesis.

# 16. CRITICBENCH-aligned scoring

- **Critique:** predicted `verdict` ∈ {correct, incorrect} vs benchmark `response_label` → precision/recall/**F1** (positive class = incorrect)
- **Generation / Correction:** deterministic normalized / exact match against reference answer list (no Qwen judge)

# 17. Compute accounting

`experiments/accounting.py` records per LLM call: stage, tokens (metadata preferred; Qwen/tiktoken fallback), latency via `time.perf_counter()`. One warm-up call is excluded before timed runs. Examples are processed sequentially for latency reporting.

# 18. Running the full benchmark

From `V2_langSmith_Criticbench/`:

```bash
python -m experiments.runner --condition full_ccore
python -m experiments.runner --condition self_reflection
python -m experiments.runner --condition no_refinement
python -m experiments.runner --condition no_voting
python -m experiments.runner --condition token_matched_single_agent
# or
python -m experiments.runner --condition all
```

# 19. Running a small smoke test

```bash
# Offline structural smoke (mock LLM; NOT manuscript numbers)
python -m experiments.runner --condition all --limit 10 --mock-llm

# Real model smoke (requires Ollama)
python -m experiments.runner --condition all --limit 10
```

# 20. Reproducing aggregate metrics

```bash
python -m evaluation.aggregate_metrics
# or
python -m analysis.summarize_results
```

# 21. Reproducing paired bootstrap confidence intervals

```bash
python -m analysis.paired_bootstrap
```

Uses **10,000** paired resamples, seed **42**. Output: `results/statistical_analysis/paired_bootstrap.json`.

# 22. Reproducing McNemar tests

```bash
python -m analysis.mcnemar
```

Exact binomial McNemar on paired Correction correctness (uses `scipy.stats.mcnemar(exact=True)` when scipy is installed). Output: `results/statistical_analysis/mcnemar.json`.

# 23. Reproducing domain-level results

```bash
python -m analysis.domain_results
```

# 24. Mapping repository outputs to manuscript tables and figures

| Manuscript artifact | Repository path |
|---------------------|-----------------|
| Controlled-results table | `results/*/summary.json` |
| Paired uncertainty table | `results/statistical_analysis/paired_bootstrap.json` + `mcnemar.json` |
| Token-consumption figure | `mean_tokens_per_query` in summaries / `total_tokens` in `per_example.jsonl` |
| Latency figure | `mean_latency_seconds` / `latency_seconds` |
| Domain-level figure | `results/*/domain_summary.json` |
| Generation accuracy | `results/generation_cache.jsonl` |

# 25. Expected manuscript values

See `REPRODUCIBILITY.md` and `analysis/verify_manuscript_results.py`. Verify with:

```bash
python -m analysis.verify_manuscript_results
```

This recomputes from raw saved outputs. It does **not** hard-code result files. Partial/smoke runs are expected to **FAIL** verification against full-benchmark manuscript numbers.

# 26. Troubleshooting

- **Missing CriticBench:** set `HF_TOKEN` or provide `Datasets/criticbench_test.jsonl`
- **Ollama connection errors:** ensure `ollama serve` and `qwen2.5:latest`
- **token_matched without budgets:** run `full_ccore` first for the same example IDs
- **LangSmith auth errors:** set `LANGCHAIN_TRACING_V2=false` for local runs
- **Import errors:** always run modules from `V2_langSmith_Criticbench/` so local imports resolve

# 27. Reproducibility limitations

- Local LLM decoding can still exhibit residual nondeterminism across hardware/drivers even at temperature 0
- Tokenizer-fallback token counts are used only when provider usage metadata is missing (documented per call)
- Official CriticBench code-execution scoring for programming items may require additional sandbox setup; this package uses deterministic extraction/match as the auditable default and records the method in each result
- Manuscript numbers are verified only when full paired result files for all 3825 IDs are present

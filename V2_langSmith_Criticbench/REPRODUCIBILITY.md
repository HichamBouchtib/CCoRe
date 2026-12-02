# CCoRe × CriticBench — Reproducibility Manifest

## Purpose of each experiment

| Condition | Purpose |
|-----------|---------|
| `full_ccore` | Primary system: cooperative–competitive multi-agent TaskGraph reasoning with cross-agent critique, refinement, voting, dependency-aware execution, structured critique, correction |
| `self_reflection` | Isolates **cross-agent plan-level critique** while matching agents, TG generation, depth, refine, vote, executor, decoding, and approximate tokens |
| `no_refinement` | Isolates the contribution of TaskGraph refinement |
| `no_voting` | Isolates peer voting vs deterministic first-valid selection |
| `token_matched_single_agent` | Isolates multi-agent structure under a **per-query** token budget matched to Full CCoRe |

## Exact differences between conditions

Shared unless noted: Qwen2.5-3B (Ollama), temperature 0.0, top_p 0.9, cached Generation, CriticBench candidate response for Critique/Correction, deterministic primary metrics.

| Flag | full | self | no_ref | no_vote | token_sa |
|------|------|------|--------|---------|----------|
| `cross_agent_critique` | ✓ | ✗ | ✓ | ✓ | n/a |
| `enable_refinement` | ✓ | ✓ | ✗ | ✓ | ✗ |
| `enable_voting` | ✓ | ✓ | ✓ | ✗ | ✗ |
| `enable_taskgraph` | ✓ | ✓ | ✓ | ✓ | ✗ |
| `token_match_to_ccore` | ✗ | ✗ | ✗ | ✗ | ✓ |

Wisdom Score is **not** a current-instance voting weight. It is updated after selection as longitudinal state only.

No-voting selection order (`FIXED_WISERAGENT_ORDER`):

1. Mathematical Reasoner  
2. Commonsense Analyst  
3. Symbolic Reasoner  
4. Code Specialist  
5. Algorithmic Solver  

## Benchmark

- Name: `llm-agents/CriticBench`
- Split: `test`
- Size: **3825**

## Software versions

- Python: 3.11 (target; see `requirements.txt`)
- LangGraph: 0.4.2
- LangChain: 0.3.19
- LangSmith: 0.3.9
- Model: `qwen2.5:latest` (Qwen2.5-3B via Ollama)
- temperature: 0.0
- top_p: 0.9

## Hardware (manuscript runs)

- Dell Precision 3460
- NVIDIA RTX A2000
- 12 GB VRAM

## Evaluation definitions

- **Generation accuracy:** deterministic normalized/exact match of cached Generation vs reference answer list
- **Critique F1:** structured verdict vs benchmark `response_label`; positive class = incorrect candidate
- **Correction accuracy:** deterministic normalized/exact match of Correction vs reference answer list
- Primary metrics **do not** use Qwen as judge

## Result file paths

- `results/generation_cache.jsonl`
- `results/<condition>/per_example.jsonl`
- `results/<condition>/summary.json`
- `results/<condition>/domain_summary.json`
- `results/statistical_analysis/paired_bootstrap.json`
- `results/statistical_analysis/mcnemar.json`
- `results/statistical_analysis/manuscript_verification.json`
- `results/MANIFEST.json`

## Statistical analysis

- Paired bootstrap: **10000** resamples, seed **42**, paired by `example_id`
- Metrics: Δ Critique F1, Δ Correction accuracy, 95% percentile CIs
- McNemar: paired Correction correctness; exact binomial (`scipy.stats.mcnemar(exact=True)` when available)

## Random seeds

- Bootstrap seed: **42**
- LLM temperature: **0.0** (residual nondeterminism may remain)

## Known nondeterminism

- GPU/driver/Ollama runtime differences
- Tool/web retrieval variability if enabled
- Structured-output parse retries

## Experiment execution date / commit

Recorded in `results/MANIFEST.json` via:

```bash
python scripts/write_manifest.py
```

Use the `repository_commit` field as the Git SHA associated with a given result snapshot. Re-run the script after producing final results so the SHA and UTC timestamp match that run.

## Manuscript verification

```bash
python -m analysis.verify_manuscript_results
```

Compares recomputed values from raw outputs to manuscript display values within documented tolerances. Never rewrite raw results to force PASS.

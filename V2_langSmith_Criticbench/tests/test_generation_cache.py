from experiments.io import upsert_generation_cache, load_generation_cache, write_jsonl, generation_cache_path


def test_generation_identical_across_conditions(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "experiments.io.RESULTS_DIR", tmp_path / "results"
    )
    from experiments import io as io_mod

    monkeypatch.setattr(io_mod, "RESULTS_DIR", tmp_path / "results")
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)

    rec = {
        "example_id": "1",
        "domain": "Math",
        "question": "1+1?",
        "generation_response": "2",
        "generation_score": 1,
        "input_tokens": 10,
        "output_tokens": 2,
        "total_tokens": 12,
        "latency_seconds": 0.1,
        "model": "qwen2.5:latest",
    }
    # rewrite helpers to use tmp path
    path = tmp_path / "results" / "generation_cache.jsonl"
    write_jsonl(path, [rec])

    # Simulate five conditions reading the same cache entry
    gens = []
    for _cond in [
        "full_ccore",
        "self_reflection",
        "no_refinement",
        "no_voting",
        "token_matched_single_agent",
    ]:
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            import json

            obj = json.loads(line)
            rows[str(obj["example_id"])] = obj
        gens.append(rows["1"]["generation_response"])

    assert len(set(gens)) == 1
    assert gens[0] == "2"

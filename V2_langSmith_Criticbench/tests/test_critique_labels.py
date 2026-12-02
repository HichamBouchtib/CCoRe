from evaluation.critique_eval import critique_f1, score_critique


def test_critique_compares_to_benchmark_label_not_llm_label():
    # Candidate labeled incorrect by benchmark
    out = score_critique("incorrect", False)
    assert out["critique_gold_label"] == "incorrect"
    assert out["critique_match"] == 1
    assert out["llm_judge_used"] is False
    assert out["method"].startswith("structured_verdict_vs_benchmark")

    records = [
        {"critique_verdict": "incorrect", "candidate_correctness_label": False},
        {"critique_verdict": "correct", "candidate_correctness_label": True},
        {"critique_verdict": "incorrect", "candidate_correctness_label": True},  # FP
    ]
    metrics = critique_f1(records)
    assert "f1" in metrics
    assert metrics["TP"] == 1
    assert metrics["FP"] == 1

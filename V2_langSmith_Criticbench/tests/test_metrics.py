from evaluation.answer_utils import extract_final_answer, score_against_references
from evaluation.generation_eval import score_generation
from evaluation.correction_eval import score_correction


def test_no_llm_judge_flags():
    g = score_generation("The answer is 42", ["42"])
    c = score_correction("Final answer: 42", ["42"])
    assert g["llm_judge_used"] is False
    assert c["llm_judge_used"] is False
    assert g["generation_score"] == 1
    assert c["correction_score"] == 1


def test_extract_boxed():
    assert extract_final_answer(r"Reasoning... \boxed{83}") == "83"
    assert score_against_references("blah\nThe answer is 83.", ["83"]) == 1

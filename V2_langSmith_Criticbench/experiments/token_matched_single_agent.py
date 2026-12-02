from experiments.config import get_config
from experiments.pipeline import run_example


def run(example, ccore_token_budget: int, **kwargs):
    return run_example(
        example,
        get_config("token_matched_single_agent"),
        ccore_token_budget=ccore_token_budget,
        **kwargs,
    )

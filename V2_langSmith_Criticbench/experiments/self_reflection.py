from experiments.config import get_config
from experiments.pipeline import run_example


def run(example, **kwargs):
    return run_example(example, get_config("self_reflection"), **kwargs)

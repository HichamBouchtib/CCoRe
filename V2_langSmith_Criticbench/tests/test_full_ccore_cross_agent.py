from experiments.config import get_config


def test_full_ccore_enables_cross_agent_before_refinement():
    cfg = get_config("full_ccore")
    assert cfg.cross_agent_critique is True
    assert cfg.enable_refinement is True
    assert cfg.enable_voting is True
    assert cfg.enable_taskgraph is True

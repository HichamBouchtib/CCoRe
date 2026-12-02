from experiments.config import TOKEN_MATCH_TOLERANCE, get_config


def test_token_match_tolerance_documented():
    cfg = get_config("token_matched_single_agent")
    assert cfg.token_match_to_ccore is True
    assert cfg.enable_taskgraph is False
    assert cfg.token_match_tolerance == TOKEN_MATCH_TOLERANCE

    target = 9850
    actual = 9790
    rel = abs(actual - target) / target
    assert rel <= TOKEN_MATCH_TOLERANCE or abs(actual - target) <= target * TOKEN_MATCH_TOLERANCE

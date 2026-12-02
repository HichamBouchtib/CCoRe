from experiments.accounting import UsageLedger


class Resp:
    def __init__(self):
        self.content = "hello world"
        self.usage_metadata = {"input_tokens": 11, "output_tokens": 2, "total_tokens": 13}


def test_sum_of_calls_equals_aggregate():
    led = UsageLedger()
    led.reset("full_ccore", "7", "qwen2.5:latest")
    led.record_call(stage="generation", response=Resp(), prompt_text="p", output_text="hello world")
    led.record_call(
        stage="voting",
        usage={"input_tokens": 4, "output_tokens": 6, "total_tokens": 10, "usage_source": "metadata"},
        start_time=0,
        end_time=1,
    )
    agg = led.aggregate()
    assert agg["input_tokens"] == 11 + 4
    assert agg["output_tokens"] == 2 + 6
    assert agg["total_tokens"] == 13 + 10
    assert agg["llm_calls"] == 2
    assert sum(r["input_tokens"] for r in agg["call_records"]) == agg["input_tokens"]

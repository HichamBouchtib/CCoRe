"""Wrap ChatOllama so every invoke is recorded in the central UsageLedger."""
from __future__ import annotations

import time
from typing import Any, Optional

from experiments.accounting import LEDGER


class AccountingLLMProxy:
    def __init__(self, inner, default_stage: str = "llm_call"):
        self._inner = inner
        self.default_stage = default_stage
        self.current_stage = default_stage

    def set_stage(self, stage: str) -> None:
        self.current_stage = stage

    def with_structured_output(self, schema):
        parent = self

        class _Structured:
            def __init__(self, structured):
                self._structured = structured

            def invoke(self, messages, **kwargs):
                prompt_text = ""
                for m in messages if isinstance(messages, list) else [messages]:
                    prompt_text += str(getattr(m, "content", m)) + "\n"
                t0 = time.perf_counter()
                out = self._structured.invoke(messages, **kwargs)
                t1 = time.perf_counter()
                LEDGER.record_call(
                    stage=parent.current_stage,
                    response=out,
                    prompt_text=prompt_text,
                    output_text=str(out),
                    start_time=t0,
                    end_time=t1,
                )
                return out

        return _Structured(self._inner.with_structured_output(schema))

    def invoke(self, messages, **kwargs):
        prompt_text = ""
        for m in messages if isinstance(messages, list) else [messages]:
            prompt_text += str(getattr(m, "content", m)) + "\n"
        t0 = time.perf_counter()
        out = self._inner.invoke(messages, **kwargs)
        t1 = time.perf_counter()
        LEDGER.record_call(
            stage=self.current_stage,
            response=out,
            prompt_text=prompt_text,
            output_text=getattr(out, "content", str(out)),
            start_time=t0,
            end_time=t1,
        )
        return out

    def __getattr__(self, item):
        return getattr(self._inner, item)


def install_accounting_proxy(stage: str = "llm_call") -> AccountingLLMProxy:
    """Replace llm.llm in key modules with an accounting proxy around the current llm."""
    import importlib

    import llm as llm_mod

    proxy = AccountingLLMProxy(llm_mod.llm, default_stage=stage)
    llm_mod.llm = proxy
    for mod_name in [
        "GraphFlow.generation_response",
        "GraphFlow.critique_response",
        "GraphFlow.correction_response",
        "GraphFlow.TG_generation",
        "GraphFlow.TG_refining",
        "GraphFlow.TGvoting",
        "GraphFlow.generate_interv_qsts",
        "GraphFlow.generate_Interv_anwrs",
        "GraphFlow.wiseragents_creation",
        "GraphFlow.execute_taskgraph",
        "GraphFlow.tool_calling",
        "experiments.pipeline",
    ]:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "llm"):
                setattr(mod, "llm", proxy)
        except Exception:
            pass
    return proxy

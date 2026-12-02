"""Centralized token / latency / LLM-call accounting."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CallRecord:
    stage: str
    condition: str
    example_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    start_time: float
    end_time: float
    latency_seconds: float
    model: str = "qwen2.5:latest"
    usage_source: str = "metadata"  # metadata | tokenizer_fallback

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UsageLedger:
    condition: str = ""
    example_id: str = ""
    model: str = "qwen2.5:latest"
    records: List[CallRecord] = field(default_factory=list)
    _tokenizer: Any = field(default=None, repr=False, compare=False)

    def reset(self, condition: str, example_id: str, model: str = "qwen2.5:latest") -> None:
        self.condition = condition
        self.example_id = str(example_id)
        self.model = model
        self.records = []

    def _get_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        try:
            from transformers import AutoTokenizer

            # Exact tokenizer family for Qwen2.5-3B; offline fallback uses tiktoken cl100k.
            self._tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-3B", trust_remote_code=True
            )
        except Exception:
            try:
                import tiktoken

                self._tokenizer = ("tiktoken", tiktoken.get_encoding("cl100k_base"))
            except Exception:
                self._tokenizer = ("char", None)
        return self._tokenizer

    def count_text_tokens(self, text: str) -> int:
        tok = self._get_tokenizer()
        if tok is None:
            return max(1, len(text) // 4)
        if isinstance(tok, tuple) and tok[0] == "tiktoken":
            return len(tok[1].encode(text or ""))
        if isinstance(tok, tuple) and tok[0] == "char":
            return max(1, len(text or "") // 4)
        return len(tok.encode(text or "", add_special_tokens=False))

    def extract_usage(self, response: Any, prompt_text: str = "", output_text: str = "") -> Dict[str, Any]:
        """Prefer model usage metadata; fall back to Qwen/tiktoken counts."""
        meta = getattr(response, "usage_metadata", None) or {}
        if not meta and hasattr(response, "response_metadata"):
            rm = response.response_metadata or {}
            meta = rm.get("token_usage") or rm.get("usage") or {}

        in_tok = meta.get("input_tokens") or meta.get("prompt_tokens")
        out_tok = meta.get("output_tokens") or meta.get("completion_tokens")
        total = meta.get("total_tokens")

        source = "metadata"
        if in_tok is None or out_tok is None:
            source = "tokenizer_fallback"
            if not prompt_text and hasattr(response, "content"):
                # Best-effort: caller should pass prompt_text.
                prompt_text = ""
            if not output_text:
                output_text = getattr(response, "content", "") or ""
            in_tok = self.count_text_tokens(prompt_text) if prompt_text else (in_tok or 0)
            out_tok = self.count_text_tokens(str(output_text))
            total = in_tok + out_tok
        else:
            in_tok = int(in_tok)
            out_tok = int(out_tok)
            total = int(total) if total is not None else in_tok + out_tok

        return {
            "input_tokens": int(in_tok),
            "output_tokens": int(out_tok),
            "total_tokens": int(total),
            "usage_source": source,
        }

    def record_call(
        self,
        stage: str,
        response: Any = None,
        prompt_text: str = "",
        output_text: str = "",
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        usage: Optional[Dict[str, Any]] = None,
    ) -> CallRecord:
        end = end_time if end_time is not None else time.perf_counter()
        start = start_time if start_time is not None else end
        if usage is None:
            usage = self.extract_usage(response, prompt_text=prompt_text, output_text=output_text)
        rec = CallRecord(
            stage=stage,
            condition=self.condition,
            example_id=self.example_id,
            input_tokens=int(usage["input_tokens"]),
            output_tokens=int(usage["output_tokens"]),
            total_tokens=int(usage["total_tokens"]),
            start_time=start,
            end_time=end,
            latency_seconds=max(0.0, end - start),
            model=self.model,
            usage_source=usage.get("usage_source", "metadata"),
        )
        self.records.append(rec)
        return rec

    def aggregate(self) -> Dict[str, Any]:
        return {
            "input_tokens": sum(r.input_tokens for r in self.records),
            "output_tokens": sum(r.output_tokens for r in self.records),
            "total_tokens": sum(r.total_tokens for r in self.records),
            "llm_calls": len(self.records),
            "latency_seconds": sum(r.latency_seconds for r in self.records),
            "per_stage": self.by_stage(),
            "call_records": [r.to_dict() for r in self.records],
        }

    def by_stage(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            bucket = out.setdefault(
                r.stage,
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "llm_calls": 0, "latency_seconds": 0.0},
            )
            bucket["input_tokens"] += r.input_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.total_tokens
            bucket["llm_calls"] += 1
            bucket["latency_seconds"] += r.latency_seconds
        return out


# Process-wide ledger used by instrumented LLM helpers.
LEDGER = UsageLedger()


def tracked_invoke(llm, messages, *, stage: str, ledger: Optional[UsageLedger] = None):
    """Invoke an LLM and record usage + wall time.

    If `llm` is an AccountingLLMProxy, set its stage and let the proxy record
    (avoids double-counting).
    """
    import time as _time

    if hasattr(llm, "set_stage"):
        llm.set_stage(stage)
        return llm.invoke(messages)

    led = ledger or LEDGER
    prompt_text = ""
    for m in messages if isinstance(messages, list) else [messages]:
        content = getattr(m, "content", m)
        prompt_text += str(content) + "\n"
    start = _time.perf_counter()
    response = llm.invoke(messages)
    end = _time.perf_counter()
    output_text = getattr(response, "content", "") or str(response)
    led.record_call(
        stage=stage,
        response=response,
        prompt_text=prompt_text,
        output_text=output_text,
        start_time=start,
        end_time=end,
    )
    return response

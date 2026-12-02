"""Deterministic mock LLM for offline smoke tests (NOT for manuscript numbers)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type

from agents.wiseragent import WiserAgent, WiserAgentsList
from TG.task_graph import TaskGraph


class _Msg:
    def __init__(self, content: str):
        self.content = content
        self.usage_metadata = {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}


class MockStructured:
    def __init__(self, schema: Type):
        self.schema = schema

    def invoke(self, messages):
        name = getattr(self.schema, "__name__", "")
        if name == "WiserAgentsList" or self.schema is WiserAgentsList:
            agents = [
                WiserAgent(name="Mathematical Reasoner", domain_expertise="math", description="m", WS=50),
                WiserAgent(name="Code Specialist", domain_expertise="code", description="c", WS=50),
            ]
            return WiserAgentsList(wiseragents=agents)
        if name == "TaskGraph" or self.schema is TaskGraph:
            # Infer owner from prompt text if present
            text = " ".join(getattr(m, "content", str(m)) for m in messages)
            owner_name = "Mathematical Reasoner"
            if "Code Specialist" in text:
                owner_name = "Code Specialist"
            owner = WiserAgent(name=owner_name, domain_expertise="d", description="d", WS=50)
            return TaskGraph(
                owner_agent=owner,
                tasks={"analyze": "Analyze the candidate", "verify": "Verify the answer"},
                orders=[{"from": "analyze", "to": "verify", "condition": "done"}],
                refused=False,
                answer=None,
            )
        if name == "CritiqueOutput":
            from GraphFlow.critique_response import CritiqueOutput

            return CritiqueOutput(verdict="incorrect", critique="The candidate appears wrong.")
        if name == "ScoreOutput":
            from GraphFlow.TGvoting import ScoreOutput

            return ScoreOutput(scores={"Mathematical Reasoner": 4.0, "Code Specialist": 3.0})
        # Generic pydantic fallback
        try:
            return self.schema()
        except Exception:
            return _Msg("{}")


class MockLLM:
    """Drop-in substitute for ChatOllama in smoke tests."""

    def with_structured_output(self, schema):
        return MockStructured(schema)

    def invoke(self, messages):
        text = " ".join(getattr(m, "content", str(m)) for m in messages)
        if "Critique" in text or "verdict" in text.lower():
            return _Msg(json.dumps({"verdict": "incorrect", "critique": "Likely incorrect."}))
        if "Execute task:" in text:
            task = text.split("Execute task:")[-1].strip().split()[0]
            return _Msg(f"Evidence for {task}: candidate inconsistent with reference pattern.")
        if "corrected" in text.lower() or "Correction" in text or "Correct now" in text:
            return _Msg("The answer is 42")
        if "step by step" in text.lower() or "Please answer" in text:
            return _Msg("The answer is 42")
        return _Msg("OK")


def install_mock_llm(monkeypatch=None):
    """Patch llm.llm across modules used by the pipeline."""
    mock = MockLLM()
    modules = [
        "llm",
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
    ]
    import importlib

    if monkeypatch is not None:
        for mod_name in modules:
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, "llm"):
                    monkeypatch.setattr(mod, "llm", mock, raising=False)
            except Exception:
                pass
        return mock

    import llm as llm_mod

    llm_mod.llm = mock
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "llm"):
                setattr(mod, "llm", mock)
        except Exception:
            pass
    return mock

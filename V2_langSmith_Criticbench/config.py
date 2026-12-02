"""Environment configuration for CCoRe CriticBench runs.

LangSmith / API keys are optional for local offline evaluation against saved
results. They are only required when uploading datasets or enabling tracing.
"""
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY") or LANGCHAIN_API_KEY
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", LANGCHAIN_TRACING_V2)
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "CCoRe_CRITICBENCH")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", LANGCHAIN_PROJECT)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:latest")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

# Soft notice only — do not hard-fail for analysis-only workflows.
if not LANGCHAIN_API_KEY and LANGCHAIN_TRACING_V2.lower() == "true":
    raise ValueError(
        "LANGCHAIN_TRACING_V2=true but LANGCHAIN_API_KEY/LANGSMITH_API_KEY is missing."
    )

"""Local Qwen2.5-3B via Ollama.

Decoding values recorded for reproducibility:
  model       = qwen2.5:latest (Qwen2.5-3B through Ollama)
  temperature = 0.0
  top_p       = 0.9 (Ollama default when not overridden)
"""
from __future__ import annotations

import os

from langchain_ollama import ChatOllama

local_llm = os.getenv("OLLAMA_MODEL", "qwen2.5:latest")
TEMPERATURE = 0.0
TOP_P = float(os.getenv("OLLAMA_TOP_P", "0.9"))

llm = ChatOllama(model=local_llm, temperature=TEMPERATURE, top_p=TOP_P)

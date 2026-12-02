"""Upload CriticBench (HF) examples to LangSmith.

Requires HF_TOKEN / HUGGING_FACE_HUB_TOKEN and LangSmith credentials via environment.
Do not hard-code secrets in this file.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from datasets import load_dataset
from langsmith import Client

load_dotenv()

# Prefer standard HF env vars; never embed tokens in source.
if not (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")):
    raise ValueError(
        "Missing HF_TOKEN or HUGGING_FACE_HUB_TOKEN. "
        "Set it in your local .env (see .env.example)."
    )

datasetCriticBench = load_dataset("llm-agents/CriticBench")
client = Client()
dataset = client.create_dataset(
    dataset_name="CriticBench_dataset",
    description="Questions from CriticBench (test set)",
)

examples = []
for item in datasetCriticBench["test"]:
    examples.append(
        {
            "inputs": {
                "query": item["question"],
                "topic": item.get("question_type", "General"),
                "example_id": item["id"],
                "candidate_response": item["response"],
                "candidate_correctness_label": bool(item["response_label"]),
            },
            "outputs": {
                "answer": item["answer"],
                "response_label": bool(item["response_label"]),
            },
            "metadata": {
                "topic": item.get("question_type", "General"),
                "question_source": item.get("question_source"),
                "model_source": item.get("model_source"),
                "example_id": item["id"],
            },
        }
    )

client.create_examples(dataset_id=dataset.id, examples=examples)
print(f"Uploaded {len(examples)} examples to LangSmith.")

"""Tests for the evaluation metrics and runner."""
from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.documents import Document

# Make the evaluation package importable (it lives outside src/).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import evaluate  # noqa: E402


def test_recall_at_k():
    assert evaluate.recall_at_k(["a.md", "b.md"], ["b.md"]) == 1.0
    assert evaluate.recall_at_k(["a.md"], ["b.md"]) == 0.0


def test_precision_at_k():
    assert evaluate.precision_at_k(["a.md", "b.md"], ["a.md"]) == 0.5
    assert evaluate.precision_at_k([], ["a.md"]) == 0.0


def test_reciprocal_rank():
    assert evaluate.reciprocal_rank(["x.md", "a.md"], ["a.md"]) == 0.5
    assert evaluate.reciprocal_rank(["a.md"], ["a.md"]) == 1.0
    assert evaluate.reciprocal_rank(["x.md"], ["a.md"]) == 0.0


class FakeRetriever:
    def invoke(self, query):
        # Always returns the location doc first.
        return [Document(page_content="...", metadata={"source": "location.md"})]


def test_run_evaluation_aggregates():
    dataset = {
        "questions": [
            {"id": 1, "question": "where?", "gold_sources": ["location.md"]},
            {"id": 2, "question": "rules?", "gold_sources": ["parking_rules.md"]},
        ]
    }
    results = evaluate.run_evaluation(FakeRetriever(), dataset, k=1)
    agg = results["aggregate"]
    assert agg["num_questions"] == 2
    assert agg["recall@k"] == 0.5  # only question 1 is answered correctly
    assert 0.0 <= agg["mrr"] <= 1.0
    assert agg["latency_mean_s"] >= 0.0

"""Evaluate the RAG retrieval quality and latency.

Metrics (standard information-retrieval measures):

* **Recall@K**    — over all questions, the fraction for which at least one relevant
                    document appears in the top-K retrieved results. Answers
                    "did we find the right source at all?".
* **Precision@K** — of the K documents we returned, the fraction that are relevant.
                    Answers "how much of what we returned was on-topic?".
* **MRR**         — mean reciprocal rank of the first relevant document. Rewards
                    putting the correct source near the top.
* **Latency**     — wall-clock time per retrieval (mean / p95), a performance measure.

The metric functions are pure and unit-tested; ``run_evaluation`` accepts any object
with a ``.invoke(query) -> list[Document]`` interface, so it can be driven by a real
Milvus retriever or a fake one in tests.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------- pure metrics
def recall_at_k(retrieved_sources: list[str], gold_sources: list[str]) -> float:
    """1.0 if any gold source is among the retrieved sources, else 0.0."""
    return 1.0 if any(s in gold_sources for s in retrieved_sources) else 0.0


def precision_at_k(retrieved_sources: list[str], gold_sources: list[str]) -> float:
    """Fraction of retrieved sources that are relevant."""
    if not retrieved_sources:
        return 0.0
    hits = sum(1 for s in retrieved_sources if s in gold_sources)
    return hits / len(retrieved_sources)


def reciprocal_rank(retrieved_sources: list[str], gold_sources: list[str]) -> float:
    """1 / rank of the first relevant source (0 if none retrieved)."""
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in gold_sources:
            return 1.0 / rank
    return 0.0


# ------------------------------------------------------------- evaluation run
def run_evaluation(retriever, dataset: dict, k: int = 3) -> dict:
    """Run the retriever over every question and aggregate the metrics."""
    per_question = []
    latencies = []
    for item in dataset["questions"]:
        start = time.perf_counter()
        docs = retriever.invoke(item["question"])
        latencies.append(time.perf_counter() - start)

        retrieved_sources = [d.metadata.get("source", "unknown") for d in docs[:k]]
        gold = item["gold_sources"]
        per_question.append(
            {
                "id": item["id"],
                "question": item["question"],
                "gold_sources": gold,
                "retrieved_sources": retrieved_sources,
                "recall@k": recall_at_k(retrieved_sources, gold),
                "precision@k": precision_at_k(retrieved_sources, gold),
                "rr": reciprocal_rank(retrieved_sources, gold),
            }
        )

    n = len(per_question)
    sorted_lat = sorted(latencies)
    p95 = sorted_lat[min(int(0.95 * n), n - 1)] if n else 0.0
    aggregate = {
        "k": k,
        "num_questions": n,
        "recall@k": round(sum(q["recall@k"] for q in per_question) / n, 4) if n else 0.0,
        "precision@k": round(sum(q["precision@k"] for q in per_question) / n, 4) if n else 0.0,
        "mrr": round(sum(q["rr"] for q in per_question) / n, 4) if n else 0.0,
        "latency_mean_s": round(statistics.mean(latencies), 4) if latencies else 0.0,
        "latency_p95_s": round(p95, 4),
    }
    return {"aggregate": aggregate, "per_question": per_question}


def render_report(results: dict) -> str:
    agg = results["aggregate"]
    lines = [
        "# RAG Evaluation Report (Stage 1)",
        "",
        f"- Questions evaluated: **{agg['num_questions']}**",
        f"- K (top results): **{agg['k']}**",
        f"- **Recall@{agg['k']}**: {agg['recall@k']:.3f}",
        f"- **Precision@{agg['k']}**: {agg['precision@k']:.3f}",
        f"- **MRR**: {agg['mrr']:.3f}",
        f"- **Latency (mean)**: {agg['latency_mean_s'] * 1000:.1f} ms",
        f"- **Latency (p95)**: {agg['latency_p95_s'] * 1000:.1f} ms",
        "",
        "## Per-question results",
        "",
        "| # | Question | Gold | Retrieved | R@K | P@K | RR |",
        "|---|----------|------|-----------|-----|-----|----|",
    ]
    for q in results["per_question"]:
        lines.append(
            f"| {q['id']} | {q['question']} | {', '.join(q['gold_sources'])} | "
            f"{', '.join(q['retrieved_sources'])} | {q['recall@k']:.0f} | "
            f"{q['precision@k']:.2f} | {q['rr']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG retrieval quality.")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--dataset", default=str(HERE / "eval_dataset.json"))
    args = parser.parse_args()

    from parking_chatbot.vector_store import get_retriever

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    retriever = get_retriever(k=args.k)
    results = run_evaluation(retriever, dataset, k=args.k)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report = render_report(results)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved to {out_dir}/report.md and metrics.json")


if __name__ == "__main__":
    main()

import sys
import json
import time
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
from bio_rag.config import settings
from bio_rag.retrieval import BioinformaticsRetriever
from bio_rag.generation import answer_from_context

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data/evaluation/questions.json"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def main():
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    retriever = BioinformaticsRetriever()
    if retriever.collection.count() == 0:
        raise SystemExit("No indexed chunks. Run `python scripts/ingest.py` first.")

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("bioinformatics-rag-evaluation")

    rows = []
    hits_at_k, reciprocal_ranks, latencies = [], [], []
    refusal_correct = []

    with mlflow.start_run(run_name="chunking-and-refusal-evaluation"):
        mlflow.log_params({
            "embedding_model": settings.embedding_model,
            "collection": settings.collection_name,
            "top_k": settings.top_k,
            "chunk_size_words": settings.chunk_size,
            "chunk_overlap_words": settings.chunk_overlap,
            "cosine_distance_threshold": settings.min_relevance_score,
            "benchmark_size": len(items)
        })

        for item in items:
            expected_behavior = item.get("expected_behavior", "answer")
            start = time.perf_counter()
            results = retriever.search(item["question"], top_k=settings.top_k)
            latency = time.perf_counter() - start
            latencies.append(latency)

            expected = [term.lower() for term in item.get("expected_terms", [])]
            ranked_text = [hit["text"].lower() for hit in results]
            rank = None
            if expected_behavior == "answer":
                for index, passage in enumerate(ranked_text, start=1):
                    if any(term in passage for term in expected):
                        rank = index
                        break
                hit = int(rank is not None)
                hits_at_k.append(hit)
                reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            else:
                hit = ""
                rank = ""

            # Run the actual evidence gate + generation path for refusal examples.
            # This requires the configured local Ollama model to be running.
            actual_refused = None
            refusal_is_correct = None
            if expected_behavior == "refuse":
                generated = answer_from_context(item["question"], results)
                actual_refused = bool(generated.get("refused", False))
                refusal_is_correct = actual_refused
                refusal_correct.append(int(refusal_is_correct))

            rows.append({
                "id": item["id"],
                "topic": item["topic"],
                "question": item["question"],
                "expected_behavior": expected_behavior,
                "hit_at_k": hit,
                "first_hit_rank": rank,
                "reciprocal_rank": (
                    1.0 / rank if isinstance(rank, int) and rank else 0.0
                ) if expected_behavior == "answer" else "",
                "expected_refusal": expected_behavior == "refuse",
                "actual_refusal": actual_refused,
                "refusal_correct": refusal_is_correct,
                "latency_seconds": round(latency, 4),
                "top_source": results[0]["metadata"]["source"] if results else "",
                "top_page": results[0]["metadata"]["page"] if results else ""
            })

        metrics = {
            f"hit_at_{settings.top_k}": (
                sum(hits_at_k) / len(hits_at_k) if hits_at_k else 0.0
            ),
            "mrr": (
                sum(reciprocal_ranks) / len(reciprocal_ranks)
                if reciprocal_ranks else 0.0
            ),
            "mean_retrieval_latency_seconds": (
                sum(latencies) / len(latencies) if latencies else 0.0
            ),
            "refusal_accuracy": (
                sum(refusal_correct) / len(refusal_correct)
                if refusal_correct else 0.0
            ),
            "refusal_cases_evaluated": len(refusal_correct)
        }

        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        output = REPORTS / "evaluation_results.json"
        output.write_text(
            json.dumps({
                "metrics": metrics,
                "configuration": {
                    "embedding_model": settings.embedding_model,
                    "chunk_size_words": settings.chunk_size,
                    "chunk_overlap_words": settings.chunk_overlap,
                    "top_k": settings.top_k,
                    "cosine_distance_threshold": settings.min_relevance_score
                },
                "results": rows
            }, indent=2),
            encoding="utf-8"
        )
        mlflow.log_artifact(str(output))

        summary = REPORTS / "evaluation_summary.md"
        summary.write_text(
            "# RAG evaluation summary\n\n"
            f"- Benchmark questions: {len(items)} "
            f"({len(hits_at_k)} answerable; {len(refusal_correct)} refusal cases)\n"
            f"- Embedding model: `{settings.embedding_model}`\n"
            f"- Chunk size / overlap: {settings.chunk_size} / {settings.chunk_overlap} words\n"
            f"- Cosine-distance threshold: {settings.min_relevance_score}\n"
            f"- Top-k: {settings.top_k}\n"
            f"- Hit@{settings.top_k} (lexical proxy): {metrics[f'hit_at_{settings.top_k}']:.3f}\n"
            f"- MRR (lexical proxy): {metrics['mrr']:.3f}\n"
            f"- Mean retrieval latency: {metrics['mean_retrieval_latency_seconds']:.4f} seconds\n"
            f"- Refusal accuracy on the refusal subset: {metrics['refusal_accuracy']:.3f}\n\n"
            "> Hit@k and MRR use expected-keyword occurrence as a weak retrieval proxy; "
            "they are not human relevance labels or answer-accuracy scores. Refusal accuracy "
            "is measured only on the explicit refusal subset. Review original cited pages "
            "and complete the human-judgment template before making answer-quality claims.\n",
            encoding="utf-8"
        )
        mlflow.log_artifact(str(summary))

        template = REPORTS / "human_judgments_template.csv"
        with template.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "id", "question", "expected_behavior",
                "faithfulness_1_to_5", "citation_accuracy_1_to_5",
                "answer_relevance_1_to_5", "abstention_correct_yes_no",
                "reviewer_notes"
            ])
            for row in rows:
                writer.writerow([
                    row["id"], row["question"], row["expected_behavior"],
                    "", "", "", "", ""
                ])
        mlflow.log_artifact(str(template))

        print(json.dumps(metrics, indent=2))
        print(f"Detailed results: {output}")
        print(f"Human review template: {template}")
        print(f"Summary (review before publishing): {summary}")


if __name__ == "__main__":
    main()

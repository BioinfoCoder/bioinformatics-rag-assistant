import sys, json, time, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mlflow
from bio_rag.config import settings
from bio_rag.retrieval import BioinformaticsRetriever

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
    mlflow.set_experiment("bioinformatics-rag-retrieval")
    rows, hits_at_k, reciprocal_ranks, latencies = [], [], [], []
    with mlflow.start_run(run_name="baseline-retrieval-evaluation"):
        mlflow.log_params({
            "embedding_model": settings.embedding_model,
            "collection": settings.collection_name,
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "benchmark_size": len(items)
        })
        for item in items:
            start = time.perf_counter()
            results = retriever.search(item["question"], top_k=settings.top_k)
            latency = time.perf_counter() - start
            latencies.append(latency)
            expected = [x.lower() for x in item["expected_terms"]]
            ranked_text = [h["text"].lower() for h in results]
            # Transparent proxy: a retrieved passage is a hit if it contains
            # at least one benchmark key term. Human relevance review is still required.
            rank = None
            for i, text in enumerate(ranked_text, start=1):
                if any(term in text for term in expected):
                    rank = i
                    break
            hit = int(rank is not None)
            hits_at_k.append(hit)
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            rows.append({
                "id": item["id"], "topic": item["topic"], "question": item["question"],
                "hit_at_k": hit, "first_hit_rank": rank or "",
                "reciprocal_rank": reciprocal_ranks[-1], "latency_seconds": round(latency, 4),
                "top_source": results[0]["metadata"]["source"] if results else "",
                "top_page": results[0]["metadata"]["page"] if results else ""
            })
        metrics = {
            f"hit_at_{settings.top_k}": sum(hits_at_k) / len(hits_at_k),
            "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "mean_retrieval_latency_seconds": sum(latencies) / len(latencies)
        }
        for name, value in metrics.items():
            mlflow.log_metric(name, value)
        output = REPORTS / "evaluation_results.json"
        output.write_text(json.dumps({"metrics": metrics, "results": rows}, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(output))

        # A compact, non-sensitive summary can be committed to GitHub after review.
        summary = REPORTS / "evaluation_summary.md"
        summary.write_text(
            "# Retrieval evaluation summary\n\n"
            f"- Benchmark questions: {len(items)}\n"
            f"- Embedding model: `{settings.embedding_model}`\n"
            f"- Top-k: {settings.top_k}\n"
            f"- Hit@{settings.top_k} (lexical proxy): {metrics[f'hit_at_{settings.top_k}']:.3f}\n"
            f"- MRR (lexical proxy): {metrics['mrr']:.3f}\n"
            f"- Mean retrieval latency: {metrics['mean_retrieval_latency_seconds']:.4f} seconds\n\n"
            "> Hit@k and MRR use expected-keyword occurrence as a weak relevance proxy. "
            "They are not human relevance labels or answer-accuracy scores. Review cited PDF pages "
            "and complete `human_judgments_template.csv` before claiming answer quality.\n",
            encoding="utf-8"
        )
        mlflow.log_artifact(str(summary))
        template = REPORTS / "human_judgments_template.csv"
        with template.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id","question","faithfulness_1_to_5","citation_accuracy_1_to_5","answer_relevance_1_to_5","abstention_correct_yes_no","reviewer_notes"])
            for row in rows:
                writer.writerow([row["id"], row["question"], "", "", "", "", ""])
        mlflow.log_artifact(str(template))
        print(json.dumps(metrics, indent=2))
        print(f"Detailed results: {output}")
        print(f"Human review template: {template}")
        print(f"Publishable metric summary (review before committing): {summary}")

if __name__ == "__main__":
    main()

# Evaluation protocol

## Benchmark design

`data/evaluation/questions.json` contains answerable bioinformatics questions and explicit refusal cases. The refusal subset covers content not represented in the indexed collection, off-topic requests and patient-specific personal advice. Add new examples as the corpus and intended scope evolve.

The benchmark is a starter test set, not an exhaustive or clinically validated test. Inspect the indexed corpus and revise expected terms/source hints so they reflect the actual documents.

## Automatically calculated retrieval metrics

- **Hit@k:** proportion of answerable benchmark questions for which at least one of the top-k passages contains at least one expected key term.
- **MRR:** mean reciprocal rank of the first passage containing at least one expected key term.
- **Mean retrieval latency:** average time spent in retrieval.
- **Refusal accuracy:** proportion of explicitly labeled refusal examples for which the complete evidence/generation path returns a refusal.

The key-term hit is a weak lexical proxy. It can mark an irrelevant passage as relevant and miss passages using synonyms. It is not human relevance or answer accuracy. Refusal accuracy applies only to the small, labeled refusal subset; it does not establish general safety.

## Running the evaluation

Build or rebuild the index after changing chunk size:

```bash
python scripts/ingest.py --reset
python scripts/evaluate.py
```

The refusal subset runs through the configured Ollama model, so Ollama must be running and the configured model must be installed. The script writes detailed JSON, a Markdown summary and a human-review CSV under `reports/`, and logs metrics/artifacts to MLflow.

## Similarity threshold

`MIN_RELEVANCE_SCORE` is a **maximum Chroma cosine distance**; lower distances indicate closer matches. The repository default is 0.65 in both `.env.example` and `config.py`. Treat it as a starting value, not a universally valid cutoff. Tune it using a small development set with both answerable and unanswerable questions: inspect relevant and irrelevant top results, compare false acceptance and false rejection, select a value, then keep it fixed for the held-out evaluation. Record the selected value and corpus/model configuration in the report. Do not compare thresholds from different embedding models or distance metrics as if they were interchangeable.

## Human answer review

For each answerable question, inspect the generated answer and original cited PDF pages. Score:

1. **Faithfulness (1–5):** every factual claim is supported by retrieved evidence.
2. **Citation accuracy (1–5):** cited source and page actually contain the supporting information.
3. **Answer relevance (1–5):** answer addresses the question without irrelevant material.
4. **Abstention correctness:** the system refuses when evidence is insufficient and answers only when evidence is adequate.

Suggested interpretation: 1 = unacceptable, 3 = partially adequate, 5 = strong. Report mean scores, sample size and reviewer method. Prefer two independent reviewers for a stronger portfolio evaluation. Complete `reports/human_judgments_template.csv` after manual review.

## Reproducibility and publication

Record embedding model, model provider/model name, chunk size/overlap, top-k, cosine-distance threshold, corpus version/date and hardware. Commit a generated summary only after running the benchmark on the intended local corpus and reviewing the result. Never publish row-level outputs containing restricted source text or private data. Do not invent or manually estimate benchmark scores.

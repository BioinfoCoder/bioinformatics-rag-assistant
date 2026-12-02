# Evaluation protocol

## Benchmark design

`data/evaluation/questions.json` contains ten initial questions across RNA-seq, DESeq2, genome alignment, variant calling, single-cell analysis, spatial transcriptomics, multi-omics, epigenetics, metagenomics and pathway enrichment.

The questions are intended as a starter benchmark, not an exhaustive or clinically validated test set. Before publishing performance claims, inspect the corpus and revise each expected term/source hint so it reflects the exact documents actually indexed.

## Automatically calculated retrieval metrics

- **Hit@k:** proportion of benchmark questions for which at least one of the top-k passages contains at least one expected key term.
- **MRR:** mean reciprocal rank of the first passage containing at least one expected key term.
- **Mean retrieval latency:** average time spent in the retrieval call.

The key-term hit is a weak lexical proxy. It can mark a passage as relevant when it is not, and miss relevant passages that use synonyms. It must not be described as human relevance or answer accuracy.

## Human answer review

For each question, inspect the generated answer and original cited PDF pages. Score:

1. **Faithfulness (1–5):** every factual claim is supported by retrieved evidence.
2. **Citation accuracy (1–5):** cited source and page actually contain the supporting information.
3. **Answer relevance (1–5):** answer addresses the question without irrelevant material.
4. **Abstention correctness:** the system refuses when evidence is insufficient and answers only when evidence is adequate.

Suggested interpretation: 1 = unacceptable, 3 = partially adequate, 5 = strong. Report mean scores, sample size and reviewer method. Prefer two independent reviewers for a stronger portfolio evaluation.

## Reproducibility

Record embedding model, model provider/model name, chunk size/overlap, top-k, distance threshold, corpus version/date and hardware. Preserve the generated JSON/CSV report with the commit only if it contains no restricted source text or private data.

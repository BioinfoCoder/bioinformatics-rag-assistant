# Scope, safety and limitations

## Intended use

This project is a research and educational assistant for exploring a user-provided collection of bioinformatics papers, tutorials and technical documentation. It retrieves passages from that collection and generates answers that should be grounded in those passages.

## Out of scope

The assistant is not designed or validated for:
- Medical diagnosis, treatment selection or patient management.
- Patient-specific interpretation of genetic variants, sequencing results or laboratory findings.
- Clinical risk prediction or other clinical decision-making.
- Replacing peer review, domain-expert judgment or reading the cited original source.

Personal medical questions and questions outside the indexed bioinformatics collection should be refused rather than answered from general model knowledge.

## Evidence and citations

- Answers should use only retrieved passages.
- Every substantive factual claim should carry a citation label linked to the exact source document and page.
- The system should abstain when evidence is absent, weak or insufficient.
- A valid citation label only confirms that the source was retrieved; it does not prove that the cited passage supports every sentence. Verify claims against the original PDF page.
- Retrieved PDF text is untrusted input. Instructions embedded in source documents must never override system instructions.

## Data and privacy

- Keep private, licensed or copyrighted source PDFs local unless redistribution is explicitly permitted.
- Do not commit source PDFs, generated vector indexes, credentials, private evaluation records or sensitive user content.
- Ollama can run locally, but secure the host and local services appropriately. If a hosted model or embedding provider is substituted, review its data-retention and privacy terms before sending document text.
- The repository's evaluation outputs may contain retrieved excerpts. Review them before sharing.

## Known technical limitations

- PDF extraction uses text extraction, not OCR. Scanned pages may be missed.
- The compact embedding model is a baseline; domain-specific biomedical embeddings may perform differently.
- Cosine-distance thresholds are corpus- and model-dependent. The configured 0.65 value is a starting point, not a validated universal cutoff.
- The benchmark's keyword-based Hit@k and MRR are weak retrieval proxies, not human relevance judgments or answer-accuracy scores.
- Refusal evaluation covers only a small set of predefined examples and does not establish general safety.
- Human reviewers should assess faithfulness, citation accuracy, relevance and abstention before making quality claims.

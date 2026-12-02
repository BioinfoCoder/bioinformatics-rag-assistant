# Bioinformatics RAG Assistant

**A citation-grounded research assistant for bioinformatics literature** — built with Python, ChromaDB, Sentence Transformers, Ollama, MLflow, Streamlit and Gradio.

> **Scope and safety:** This is a literature-navigation and educational tool. It is not a clinical decision-support system and must not be used to diagnose, select treatment, interpret an individual's genetic result, or replace expert review. If the uploaded corpus does not support an answer, the assistant should abstain.

## Project overview

The system ingests a local collection of 111 supplied PDF papers, manuals and course materials (approximately 316 MB uncompressed); extracts text page-by-page; creates overlapping chunks; embeds them; stores them in a persistent Chroma vector database; retrieves evidence for a question; and generates an answer that must cite its source document and page.

Two Python interfaces use the same RAG engine:

- **Streamlit** — research dashboard with chat, source inspection and corpus statistics.
- **Gradio** — lightweight interactive conversational interface with chat history and source citations.

MLflow tracks evaluation runs and retrieval metrics. The evaluation dataset is a transparent, editable set of benchmark questions. Retrieval metrics are calculated automatically; answer quality is intended to be judged against the documented rubric, not presented as an unverified accuracy claim.

## Architecture

```text
PDF collection (local; not committed)
        |
        v
PyMuPDF page extraction
        |
        v
Page-aware chunking + metadata
        |
        v
Sentence Transformers embeddings
        |
        v
ChromaDB persistent vector index
        |
Question -> query embedding -> top-k evidence
        |
        v
Evidence threshold + source context
        |
        v
Ollama local LLM (grounded prompt)
        |
        v
Answer + [S1] citations + abstention
        |
        +---- Streamlit UI
        +---- Gradio chat UI
        |
        v
MLflow evaluation + retrieval metrics
```

## Stack choices and alternatives

| Layer | Selected technology | Why this choice | Alternatives and trade-offs |
|---|---|---|---|
| Language | Python | Mature scientific-Python ecosystem and broad support for PDF processing, embeddings, vector search and ML tooling. | JavaScript/TypeScript is suitable for web-first products but has a smaller scientific-computing ecosystem. |
| PDF extraction | PyMuPDF | Fast local extraction with page-level provenance, which is essential for page citations. | `pypdf` is lightweight but can be less convenient for layout-sensitive extraction; OCR tools are needed for scanned PDFs. |
| Chunking | Custom page-aware overlapping chunks | Keeps document name and page number attached to every chunk and avoids splitting across page provenance. | RecursiveCharacterTextSplitter is flexible but needs metadata handling; semantic chunking is more expensive and needs tuning. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Open-source, compact, runs locally and avoids sending the corpus to an embedding API. | OpenAI/Cohere/Gemini embeddings can perform well but require API credentials and transmit text to a provider; larger local models need more memory. |
| Vector database | ChromaDB | Persistent local vector store, simple setup and metadata filtering; appropriate for a single-user portfolio project. | FAISS is fast and lightweight but requires more custom persistence/metadata plumbing; Qdrant is better suited to a separately hosted service; pgvector fits PostgreSQL-centric systems. |
| Model provider | Ollama | Local inference, no API key, and documents/questions can remain on the machine. | OpenAI, Anthropic, Gemini or Mistral APIs can provide stronger hosted models but require credentials, incur usage costs and send prompt context externally. |
| Model | `llama3.2:3b` (configurable) | Small default model for local experimentation; model choice is configurable through `.env`. | Larger models may improve synthesis but require more RAM/VRAM. A 3B model may produce weaker answers and should be evaluated. |
| Experiment tracking | MLflow | Records run parameters, retrieval metrics and evaluation artifacts in a reproducible local tracking store. | Weights & Biases is a hosted experiment platform; a plain CSV is simpler but offers less experiment comparison and lineage. |
| UI 1 | Streamlit | Fast Python-native dashboard for corpus statistics, chat and evidence inspection. | Gradio is especially convenient for conversational demos; React offers greater UI flexibility but adds frontend complexity. |
| UI 2 | Gradio | Quick interactive chat UI with history and source details. | Streamlit can also support chat, but the requested two-interface comparison is useful for a portfolio. |

## Repository structure

```text
bioinformatics-rag-assistant/
├── apps/
│   ├── streamlit_app.py
│   └── gradio_app.py
├── data/
│   ├── raw/                 # Put extracted PDFs here; ignored by Git
│   └── evaluation/
│       └── questions.json
├── docs/
│   ├── evaluation_protocol.md
│   └── safety_and_limitations.md
├── indexes/                 # Generated ChromaDB index; ignored by Git
├── mlruns/                  # Generated MLflow runs; ignored by Git
├── reports/                 # Generated evaluation outputs; ignored by Git
├── scripts/
│   ├── ingest.py
│   ├── prepare_corpus.py
│   └── evaluate.py
├── src/bio_rag/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── generation.py
│   └── pipeline.py
├── tests/
│   └── test_chunking.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.10–3.12 (Python 3.11 recommended)
- 8 GB RAM recommended for local embedding and a small Ollama model
- Ollama installed if you want generated answers
- Your own rights to use the PDF files

## 2. Install

```bash
git clone https://github.com/BioinfoCoder/bioinformatics-rag-assistant.git
cd bioinformatics-rag-assistant

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env` and adjust settings if needed. `.env` is ignored by Git.

## 3. Add the PDF corpus

Run the included safe extraction helper with the archive you uploaded to ChatGPT, after downloading it to your computer:

```bash
python scripts/prepare_corpus.py --archive /path/to/bioinformatics_pdfs.zip
```

On Windows, provide the actual local path, for example `python scripts/prepare_corpus.py --archive C:/Users/YourName/Downloads/bioinformatics_pdfs.zip`. The helper extracts PDF files into `data/raw/` and preserves topic subfolders.

Expected layout example:

```text
data/raw/
├── genomics/
│   ├── variant_calling_review.pdf
│   └── ...
├── transcriptomics/
├── multiomics/
└── ...
```

The source PDF collection is deliberately **not included in this repository**. The provided archive contains 111 PDF files plus a manifest and supporting metadata; a small number of manifest entries may describe failed downloads and are not PDF files. Many scientific articles and manuals have their own copyright and redistribution terms. Keep the uploaded archive local unless you have permission to publish each document.

## 4. Build the corpus

```bash
python scripts/ingest.py
```

The script extracts text with page metadata, chunks it, creates embeddings and persists the Chroma index under `indexes/chroma/`. Re-run after adding documents. Use `--reset` to rebuild the index from scratch:

```bash
python scripts/ingest.py --reset
```

Scanned/image-only PDFs may yield little or no extractable text; OCR is not enabled in this baseline.

## 5. Start Ollama

Install Ollama, then:

```bash
ollama pull llama3.2:3b
ollama serve
```

If Ollama is already running as a background service, the second command may not be needed.

## 6. Run the interfaces

**Streamlit dashboard**

```bash
streamlit run apps/streamlit_app.py
```

**Gradio chat**

```bash
python apps/gradio_app.py
```

Both interfaces use the same local index and retrieval/generation code.

## 7. Evaluation with MLflow

Build the corpus first. Then run:

```bash
python scripts/evaluate.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`.

The benchmark questions live in `data/evaluation/questions.json`. Each question has expected evidence terms and topic labels. The script reports retrieval hit@k, reciprocal rank and latency, and logs the run to MLflow. These are retrieval metrics, **not proof that generated answers are clinically or scientifically correct**.

Answer-level review should use the rubric in `docs/evaluation_protocol.md`. Populate `reports/human_judgments_template.csv` after reviewing each answer and its cited pages. Do not claim an answer-quality score until this review has been completed. The script also writes `reports/evaluation_summary.md`, a compact metric summary you may commit to GitHub after checking that it accurately describes the run. The row-level JSON, human-review CSV and MLflow tracking store remain local by default.

## 8. Environment variables

See `.env.example`. Important options include:

- `EMBEDDING_MODEL` — Hugging Face sentence-transformer model.
- `OLLAMA_MODEL` — local generation model.
- `OLLAMA_BASE_URL` — Ollama endpoint.
- `TOP_K` — number of evidence chunks.
- `MIN_RELEVANCE_SCORE` — Chroma cosine-distance cutoff (lower is more similar; the initial `0.65` is only a starting point and must be calibrated on the corpus).
- `CHUNK_SIZE` and `CHUNK_OVERLAP` — chunking settings.

## Evaluation status and scores

No benchmark result is hard-coded into this README. Run the evaluation against the actual corpus to produce `reports/evaluation_results.json` and an MLflow run. Results depend on the PDF extraction quality, installed embedding model, index contents, threshold and hardware. Include measured values here only after running the benchmark and reviewing the outputs.

## Known limitations

1. PDF text extraction is not OCR; scanned pages may be missed.
2. The selected compact embedding model is a baseline and may underperform domain-specific biomedical embeddings.
3. Similarity retrieval can miss evidence expressed with different terminology; hybrid BM25/vector retrieval and reranking are future improvements.
4. The local 3B model may be weak at complex multi-document synthesis.
5. Citations identify retrieved document pages; users must open and verify the original page.
6. A citation is not proof that every sentence is supported. The answer should be checked against the quoted evidence.
7. The index is local and intended for a single-user demonstration, not multi-user production deployment.
8. Do not upload copyrighted PDFs to a public repository without permission.
9. Do not use this tool for patient-specific diagnosis, treatment, variant classification or clinical decisions.

## Future improvements

- Hybrid lexical + semantic retrieval and cross-encoder reranking.
- Biomedical embedding model benchmarking.
- OCR for scanned documents.
- RAGAS-style faithfulness/context precision evaluation, with human validation.
- Docker deployment, API service and automated CI.
- Corpus versioning and document-level access controls.

## Author

**Doaa Hussein Hassan Dewedar**  
GitHub: [BioinfoCoder](https://github.com/BioinfoCoder)

Portfolio project: Bioinformatics RAG Assistant.

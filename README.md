# Bioinformatics RAG Assistant

**A citation-grounded research assistant for bioinformatics literature** — built with Python, ChromaDB, Sentence Transformers, Ollama, MLflow, Streamlit and Gradio.

> **Scope and safety:** This is a literature-navigation and educational tool. It is not a clinical decision-support system and must not be used to diagnose, select treatment, interpret an individual's genetic result, or replace expert review. If the indexed corpus does not support an answer, the assistant should abstain.

## Project overview

The system ingests a local collection of PDF papers, manuals and course materials; extracts text page-by-page; creates compact overlapping chunks; embeds them; stores them in a persistent Chroma vector database; retrieves evidence for a question; and generates an answer that must cite its source document and page.

Two Python interfaces use the same RAG engine:

- **Streamlit** — research dashboard with chat, source inspection and corpus statistics.
- **Gradio** — lightweight interactive conversational interface with chat history and source citations.

MLflow tracks evaluation runs. The benchmark includes answerable bioinformatics questions and explicit refusal cases (not covered, off-topic and personal advice). Retrieval metrics are automatic proxies; answer quality still requires human review against the original cited pages.

## Architecture

```text
Local PDF collection
       |
       v
PyMuPDF page extraction
       |
       v
Page-aware 180-word chunks (30-word overlap)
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
Cosine-distance threshold (lower is closer)
       |
       v
Ollama local LLM (grounded prompt + citation validation)
       |
       v
Answer + source/page citations OR abstention
       |
       +---- Streamlit UI
       +---- Gradio UI
       |
       v
MLflow evaluation + refusal tests + human review template
```

## Stack choices and alternatives

| Layer | Selected technology | Why this choice | Alternatives and trade-offs |
|---|---|---|---|
| Language | Python | Mature scientific-Python ecosystem. | JavaScript/TypeScript suits web-first products but has a smaller scientific ecosystem. |
| PDF extraction | PyMuPDF | Fast local extraction with page-level provenance. | pypdf is lightweight; OCR is needed for scanned PDFs. |
| Chunking | Page-aware 180-word chunks, 30-word overlap | Keeps page citations and makes chunk text small enough for the compact embedding model's input window. | Recursive or semantic chunking is more flexible but requires additional tuning and metadata handling. |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | Compact, open-source and local. | Hosted OpenAI/Cohere/Gemini models may perform differently but send text to an external provider; larger local models need more resources. |
| Vector database | ChromaDB | Persistent local vector store with metadata support. | FAISS is lightweight but needs more custom persistence; Qdrant suits a hosted vector service; pgvector suits PostgreSQL applications. |
| LLM provider | Ollama | Local inference without an API key. | OpenAI, Anthropic, Gemini or Mistral APIs offer hosted options but require credentials and send prompt context externally. |
| LLM | llama3.2:3b (configurable) | Small local model for experimentation. | Larger models may improve synthesis but need more RAM/VRAM. |
| Experiment tracking | MLflow | Logs parameters, metrics and evaluation artifacts. | W&B is hosted; CSV is simpler but less searchable. |
| Interfaces | Streamlit + Gradio | Two lightweight Python-native interfaces share one pipeline. | A custom React frontend offers flexibility with added complexity. |

The vector database, embedding model and LLM are independent components. They can be replaced separately as long as embedding dimensions, vector distance configuration and model interfaces remain compatible.

## Repository structure

```text
bioinformatics-rag-assistant/
├── data/evaluation/questions.json
├── docs/evaluation_protocol.md
├── docs/safety_and_limitations.md
├── scripts/ingest.py
├── scripts/evaluate.py
├── src/bio_rag/
│   ├── config.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── generation.py
│   └── pipeline.py
├── tests/test_chunking.py
├── .env.example
├── requirements.txt
└── README.md
```

## Install

- Python 3.10–3.12 (Python 3.11 recommended)
- 8 GB RAM recommended for local embeddings and a small Ollama model
- Ollama installed for generated answers

```bash
git clone https://github.com/BioinfoCoder/bioinformatics-rag-assistant.git
cd bioinformatics-rag-assistant
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` to `.env` and adjust paths/settings. Keep `.env` private.

## Add and index your PDF corpus

Place PDFs under the configured `PDF_DIR` (default: `data/raw`), then run:

```bash
python scripts/ingest.py --reset
```

The script extracts each page, creates 180-word chunks with 30-word overlap by default, generates embeddings and persists the Chroma index under `indexes/chroma/`. Rebuild the index whenever you change chunking settings or the embedding model. Scanned/image-only PDFs may yield little extractable text; OCR is not enabled.

The source PDF corpus is deliberately not included in this repository. Keep documents local unless you have permission to redistribute them.

## Run the interfaces

```bash
streamlit run apps/streamlit_app.py
python apps/gradio_app.py
```

Both interfaces use the same RAG engine and local index.

## Evaluation

Start Ollama and ensure the configured model is installed, then run:

```bash
ollama pull llama3.2:3b
ollama serve
python scripts/evaluate.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

The benchmark includes answerable bioinformatics questions plus refusal cases for out-of-corpus, off-topic and personal-advice requests. The script reports Hit@k and MRR as weak lexical retrieval proxies, retrieval latency and refusal accuracy on the labeled refusal subset. It writes detailed JSON, a Markdown summary and a human-review CSV under `reports/`. See [the evaluation protocol](docs/evaluation_protocol.md) before interpreting or publishing results.

**Important:** the benchmark has not been run against your local PDF index as part of this repository update. Do not report performance scores until you rebuild the index, run the script and review the outputs.

## Configuration and threshold

Important settings in `.env.example`:

- `CHUNK_SIZE=180` and `CHUNK_OVERLAP=30` — word-based page chunking.
- `EMBEDDING_MODEL` — Sentence Transformers model.
- `OLLAMA_MODEL` and `OLLAMA_BASE_URL` — local generation model and endpoint.
- `TOP_K` — number of retrieved passages.
- `MIN_RELEVANCE_SCORE=0.65` — maximum Chroma cosine distance; lower is more similar.

The threshold is now consistent between `.env.example` and Python defaults. Treat 0.65 as a starting point and calibrate it on a development set containing relevant and irrelevant questions before final evaluation. Details are in the evaluation protocol.

## Known limitations

1. PDF extraction is not OCR; scanned pages may be missed.
2. MiniLM is a compact baseline and may underperform domain-specific embedding models.
3. Similarity retrieval can miss synonyms; hybrid retrieval and reranking are future improvements.
4. The local 3B model may be weak at complex multi-document synthesis.
5. Citations identify retrieved document pages; open and verify the original page.
6. A citation does not guarantee every sentence is supported.
7. The local index is intended for a single-user demonstration, not production deployment.
8. Do not upload copyrighted PDFs without permission.
9. Do not use this tool for patient-specific diagnosis, treatment, variant classification or clinical decisions.

## Author

**Doaa Hussein Hassan Dewedar**  
GitHub: [BioinfoCoder](https://github.com/BioinfoCoder)

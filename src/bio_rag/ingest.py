import json
from pathlib import Path
import hashlib
import fitz


def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Extract text one page at a time to preserve citation provenance."""
    pages = []
    try:
        with fitz.open(pdf_path) as doc:
            for page_number, page in enumerate(doc, start=1):
                text = " ".join(page.get_text("text").split())
                if text:
                    pages.append({
                        "text": text,
                        "source": pdf_path.name,
                        "source_path": str(pdf_path),
                        "page": page_number,
                    })
    except Exception as exc:
        print(f"[WARN] Could not read {pdf_path}: {exc}")
    return pages


def chunk_page(page: dict, chunk_size: int = 180, overlap: int = 30) -> list[dict]:
    """Create overlapping word chunks while preserving source and page metadata.

    Chunk sizes are in words (not tokens). The 180-word default is deliberately
    much smaller than the previous 1,100-word setting so that the compact
    all-MiniLM-L6-v2 embedding model can represent most or all of each chunk.
    """
    words = page["text"].split()
    if not words:
        return []
    if chunk_size < 1 or overlap < 0 or chunk_size <= overlap:
        raise ValueError("chunk_size must be positive and larger than chunk_overlap")

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        text = " ".join(words[start:start + chunk_size]).strip()
        if len(text) >= 80:
            chunk_id = hashlib.sha1(
                f'{page["source"]}|{page["page"]}|{start}|{text}'.encode("utf-8")
            ).hexdigest()
            chunks.append({
                "id": chunk_id,
                "text": text,
                "metadata": {
                    "source": page["source"],
                    "source_path": page["source_path"],
                    "page": int(page["page"]),
                    "chunk_start_word": start,
                    "chunk_word_count": len(text.split()),
                }
            })
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(pdf_dir: Path, chunk_size: int, overlap: int) -> list[dict]:
    pdfs = sorted(pdf_dir.rglob("*.pdf"))
    all_chunks = []
    for pdf in pdfs:
        for page in extract_pdf_pages(pdf):
            all_chunks.extend(chunk_page(page, chunk_size, overlap))
    return all_chunks


def iter_chunks(pdf_dir, chunk_size, overlap):
    """Yield chunks one page at a time and preserve manifest source names."""
    pdf_dir = Path(pdf_dir)
    manifest_path = pdf_dir / "_source_manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for pdf in sorted(pdf_dir.rglob("*.pdf")):
        relative_path = pdf.relative_to(pdf_dir).as_posix()
        original_source = manifest.get(relative_path, pdf.name)
        for page in extract_pdf_pages(pdf):
            page["source"] = original_source
            yield from chunk_page(page, chunk_size, overlap)

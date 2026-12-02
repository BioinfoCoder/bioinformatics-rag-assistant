
import argparse
from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from bio_rag.config import settings
from bio_rag.ingest import iter_chunks
from bio_rag.retrieval import BioinformaticsRetriever


def main():

    parser = argparse.ArgumentParser(
        description="Build the bioinformatics vector database."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Rebuild the ChromaDB collection."
    )

    args = parser.parse_args()

    if not settings.pdf_dir.exists():
        raise SystemExit(
            f"PDF directory not found: {settings.pdf_dir}"
        )

    pdf_files = sorted(
        settings.pdf_dir.rglob("*.pdf")
    )

    if not pdf_files:
        raise SystemExit("No PDF files found.")

    print(f"Found {len(pdf_files)} PDF documents.")

    retriever = BioinformaticsRetriever()

    if args.reset:
        print("Resetting ChromaDB collection...")
        retriever.reset()

    total_chunks = 0
    buffer = []

    print("\nStarting PDF extraction and embedding...\n")

    for pdf_number, pdf in enumerate(pdf_files, start=1):

        print(
            f"[{pdf_number}/{len(pdf_files)}] "
            f"Processing: {pdf.name}"
        )

        for chunk in iter_chunks_for_single_file(
            pdf,
            settings.pdf_dir,
            settings.chunk_size,
            settings.chunk_overlap
        ):

            buffer.append(chunk)

            # Store chunks incrementally.
            if len(buffer) >= 64:

                retriever.add_chunks(
                    buffer,
                    batch_size=16
                )

                total_chunks += len(buffer)
                buffer.clear()

                print(
                    f"Total indexed chunks: {total_chunks}"
                )

    # Store the remaining chunks.
    if buffer:

        retriever.add_chunks(
            buffer,
            batch_size=16
        )

        total_chunks += len(buffer)

    print("\nIngestion completed!")

    print(f"PDF documents: {len(pdf_files)}")
    print(f"Indexed chunks: {total_chunks}")

    print(
        f"ChromaDB location: {settings.chroma_dir}"
    )


def iter_chunks_for_single_file(
    pdf,
    pdf_dir,
    chunk_size,
    overlap
):

    from bio_rag.ingest import (
        extract_pdf_pages,
        chunk_page
    )

    import json

    manifest_path = pdf_dir / "_source_manifest.json"

    manifest = {}

    if manifest_path.exists():

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

    relative_path = pdf.relative_to(
        pdf_dir
    ).as_posix()

    original_source = manifest.get(
        relative_path,
        pdf.name
    )

    pages = extract_pdf_pages(pdf)

    for page in pages:

        page["source"] = original_source

        yield from chunk_page(
            page,
            chunk_size,
            overlap
        )


if __name__ == "__main__":
    main()

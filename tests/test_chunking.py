from bio_rag.ingest import chunk_page

def test_chunk_page_preserves_page_and_source():
    page = {
        "text": " ".join(["bioinformatics"] * 500),
        "source": "paper.pdf",
        "source_path": "data/raw/paper.pdf",
        "page": 7
    }
    chunks = chunk_page(page, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert all(chunk["metadata"]["source"] == "paper.pdf" for chunk in chunks)
    assert all(chunk["metadata"]["page"] == 7 for chunk in chunks)
    assert len({chunk["id"] for chunk in chunks}) == len(chunks)

def test_chunk_page_rejects_invalid_overlap():
    page = {"text": "some words " * 100, "source": "a.pdf", "source_path": "a.pdf", "page": 1}
    try:
        chunk_page(page, chunk_size=10, overlap=10)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

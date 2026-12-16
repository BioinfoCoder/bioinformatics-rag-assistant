from bio_rag.ingest import chunk_page


def sample_page(word_count=500):
    return {
        "text": " ".join(["bioinformatics"] * word_count),
        "source": "paper.pdf",
        "source_path": "data/raw/paper.pdf",
        "page": 7
    }


def test_chunk_page_preserves_page_and_source():
    chunks = chunk_page(sample_page(), chunk_size=180, overlap=30)
    assert len(chunks) > 1
    assert all(chunk["metadata"]["source"] == "paper.pdf" for chunk in chunks)
    assert all(chunk["metadata"]["page"] == 7 for chunk in chunks)
    assert len({chunk["id"] for chunk in chunks}) == len(chunks)
    assert all(chunk["metadata"]["chunk_word_count"] <= 180 for chunk in chunks)


def test_default_chunk_size_is_embedding_friendly():
    chunks = chunk_page(sample_page(), chunk_size=180, overlap=30)
    assert max(len(chunk["text"].split()) for chunk in chunks) <= 180


def test_chunk_page_rejects_invalid_overlap():
    try:
        chunk_page(sample_page(), chunk_size=10, overlap=10)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_chunk_page_rejects_negative_overlap():
    try:
        chunk_page(sample_page(), chunk_size=100, overlap=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

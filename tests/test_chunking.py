from bio_rag.ingest import chunk_page


def sample_page(word_count=500):
    return {
        "text": " ".join(["bioinformatics"] * word_count),
        "source": "paper.pdf",
        "page": 7,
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


def test_short_final_chunk_is_not_discarded():
    chunks = chunk_page(sample_page(word_count=185), chunk_size=180, overlap=30)
    assert len(chunks) == 2
    assert chunks[-1]["metadata"]["chunk_start_word"] == 150
    assert chunks[-1]["metadata"]["chunk_word_count"] == 35


def test_chunk_metadata_does_not_expose_local_paths():
    page = sample_page()
    page["source_path"] = "/home/user/private/project/data/paper.pdf"
    chunks = chunk_page(page, chunk_size=180, overlap=30)
    assert all("source_path" not in chunk["metadata"] for chunk in chunks)
    assert all("/home/user" not in str(chunk["metadata"]) for chunk in chunks)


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

from bio_rag.citations import validate_citation_coverage


def test_accepts_each_sentence_with_valid_citations():
    result = validate_citation_coverage(
        "STAR performs splice-aware alignment [S1]. "
        "It is widely used for RNA-seq reads [S2].",
        {"S1", "S2"},
    )
    assert result["valid"] is True
    assert result["used_labels"] == {"S1", "S2"}


def test_rejects_uncited_second_sentence():
    result = validate_citation_coverage(
        "STAR performs splice-aware alignment [S1]. "
        "It is also used for another task.",
        {"S1"},
    )
    assert result["valid"] is False
    assert len(result["uncited_segments"]) == 1


def test_rejects_unknown_source_label():
    result = validate_citation_coverage(
        "STAR performs splice-aware alignment [S9].",
        {"S1"},
    )
    assert result["valid"] is False
    assert result["unknown_labels"] == {"S9"}


def test_accepts_citation_after_sentence_punctuation():
    result = validate_citation_coverage(
        "STAR performs splice-aware alignment. [S1]",
        {"S1"},
    )
    assert result["valid"] is True


def test_ignores_markdown_headings_but_checks_bullet_claims():
    result = validate_citation_coverage(
        "# Summary\n- STAR aligns RNA-seq reads [S1].\n"
        "- HISAT2 is another aligner [S2].",
        {"S1", "S2"},
    )
    assert result["valid"] is True


def test_rejects_answer_without_any_citation():
    result = validate_citation_coverage(
        "STAR performs splice-aware alignment.",
        {"S1"},
    )
    assert result["valid"] is False


def test_empty_answer_is_invalid():
    assert not validate_citation_coverage("", {"S1"})["valid"]

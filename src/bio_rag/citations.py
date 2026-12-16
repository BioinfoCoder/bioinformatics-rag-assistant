"""Lightweight citation-coverage checks for generated RAG answers.

These checks validate citation syntax and coverage only. They do not prove
that a cited passage semantically entails or supports the associated claim.
"""
import re

_CITATION_RE = re.compile(r"\[(S\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9*])|(?<=\])\s+(?=[A-Z0-9*])"
)


def validate_citation_coverage(answer: str, valid_labels: set[str]) -> dict:
    """Require every answer sentence/bullet to cite a supplied source label."""
    answer = (answer or "").strip()
    if not answer:
        return {
            "valid": False,
            "used_labels": set(),
            "unknown_labels": set(),
            "uncited_segments": [],
        }

    found = set(_CITATION_RE.findall(answer))
    unknown = found - set(valid_labels)
    segments = []

    for line in answer.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        line = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", line)
        segments.extend(
            part.strip()
            for part in _SENTENCE_SPLIT_RE.split(line)
            if part.strip()
        )

    segments = [
        part for part in segments
        if not re.fullmatch(r"(?:\[(?:S)\d+\]\s*)+", part)
    ]
    uncited = [part for part in segments if not _CITATION_RE.search(part)]

    return {
        "valid": bool(found) and not unknown and not uncited,
        "used_labels": found,
        "unknown_labels": unknown,
        "uncited_segments": uncited,
    }

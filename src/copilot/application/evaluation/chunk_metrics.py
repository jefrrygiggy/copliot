"""Evidence- and structure-level metrics for evaluating document chunking.

Chunk IDs are intentionally absent from the ground-truth contract: they change
whenever a chunker changes.  Gold evidence is anchored to stable document,
heading, page, element and source-text locators instead.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from typing import Any


def evidence_recall_at_k(
    sources: Sequence[dict[str, Any]],
    expected_evidence: Sequence[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of gold evidence units covered by the first ``k`` chunks."""

    if not expected_evidence:
        return 0.0
    top = list(sources[:k])
    hits = sum(1 for evidence in expected_evidence if _evidence_covered(evidence, top))
    return hits / len(expected_evidence)


def evidence_precision_at_k(
    sources: Sequence[dict[str, Any]],
    expected_evidence: Sequence[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of returned chunks that match at least one gold evidence unit."""

    top = list(sources[:k])
    if not top or not expected_evidence:
        return 0.0
    relevant = sum(
        1 for source in top if any(_source_matches_evidence(source, evidence) for evidence in expected_evidence)
    )
    return relevant / len(top)


def evidence_mrr_at_k(
    sources: Sequence[dict[str, Any]],
    expected_evidence: Sequence[dict[str, Any]],
    k: int = 5,
) -> float:
    """Reciprocal rank of the first chunk matching stable evidence locators."""

    if not expected_evidence:
        return 0.0
    for rank, source in enumerate(sources[:k], start=1):
        if any(_source_matches_evidence(source, evidence) for evidence in expected_evidence):
            return 1.0 / rank
    return 0.0


def evidence_text_coverage_at_k(
    sources: Sequence[dict[str, Any]],
    expected_evidence: Sequence[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of required evidence phrases present in matching top-k chunks."""

    required: list[tuple[dict[str, Any], str]] = []
    for evidence in expected_evidence:
        required.extend((evidence, str(value)) for value in evidence.get("required_text", []) if value)
    if not required:
        return evidence_recall_at_k(sources, expected_evidence, k)
    hits = 0
    for evidence, phrase in required:
        matching_text = "\n".join(
            str(source.get("content", "")) for source in sources[:k] if _source_matches_locator(source, evidence)
        )
        if _normalize_match_text(phrase) in _normalize_match_text(matching_text):
            hits += 1
    return hits / len(required)


def chunk_structure_metrics(
    chunks: Sequence[Any],
    *,
    source_element_ids: Sequence[str],
    hard_token_limit: int,
    tiny_token_limit: int = 80,
) -> dict[str, float | int]:
    """Deterministic structural health metrics for a produced chunk plan."""

    children = [chunk for chunk in chunks if getattr(chunk, "chunk_type", "child") == "child"]
    if not children:
        return {
            "chunk_count": 0,
            "element_coverage": 0.0,
            "heading_path_coverage": 0.0,
            "duplicate_chunk_ratio": 0.0,
            "tiny_chunk_ratio": 0.0,
            "hard_limit_violations": 0,
            "token_p50": 0.0,
            "token_p95": 0.0,
        }

    token_counts = sorted(int(getattr(chunk, "metadata", {}).get("token_count", 0) or 0) for chunk in children)
    expected = set(source_element_ids)
    covered = {
        str(element_id) for chunk in children for element_id in getattr(chunk, "metadata", {}).get("element_ids", [])
    }
    hashes = [hashlib.sha256(str(getattr(chunk, "text", "")).encode()).hexdigest() for chunk in children]
    heading_count = sum(1 for chunk in children if getattr(chunk, "metadata", {}).get("heading_path"))
    return {
        "chunk_count": len(children),
        "element_coverage": len(expected & covered) / len(expected) if expected else 1.0,
        "heading_path_coverage": heading_count / len(children),
        "duplicate_chunk_ratio": 1.0 - (len(set(hashes)) / len(hashes)),
        "tiny_chunk_ratio": sum(value < tiny_token_limit for value in token_counts) / len(token_counts),
        "hard_limit_violations": sum(value > hard_token_limit for value in token_counts),
        "token_p50": _percentile(token_counts, 0.50),
        "token_p95": _percentile(token_counts, 0.95),
    }


def _evidence_covered(evidence: dict[str, Any], sources: Sequence[dict[str, Any]]) -> bool:
    matching = [source for source in sources if _source_matches_locator(source, evidence)]
    if not matching:
        return False
    expected_ids = {str(value) for value in evidence.get("element_ids", [])}
    actual_ids = {str(value) for source in matching for value in source.get("element_ids", [])}
    if expected_ids and expected_ids & actual_ids:
        return True
    required = [_normalize_match_text(str(value)) for value in evidence.get("required_text", []) if value]
    if required:
        combined = _normalize_match_text("\n".join(str(source.get("content", "")) for source in matching))
        return all(value in combined for value in required)
    return any(_source_matches_evidence(source, evidence) for source in matching)


def _source_matches_evidence(source: dict[str, Any], evidence: dict[str, Any]) -> bool:
    if not _source_matches_locator(source, evidence):
        return False
    expected_ids = {str(value) for value in evidence.get("element_ids", [])}
    source_ids = {str(value) for value in source.get("element_ids", [])}
    if expected_ids and expected_ids & source_ids:
        return True
    required = [_normalize_match_text(str(value)) for value in evidence.get("required_text", []) if value]
    content = _normalize_match_text(str(source.get("content", "")))
    if required:
        return any(value in content for value in required)
    return True


def _source_matches_locator(source: dict[str, Any], evidence: dict[str, Any]) -> bool:
    """Match stable structural locators, excluding the evidence text itself."""

    if not _same_document(source, evidence):
        return False
    expected_ids = {str(value) for value in evidence.get("element_ids", [])}
    source_ids = {str(value) for value in source.get("element_ids", [])}
    if expected_ids and not (expected_ids & source_ids):
        return False
    # Parsers may normalize typographic variants such as Chinese full-width
    # parentheses to ASCII. Treat formatting-only differences as equivalent.
    expected_heading = [_normalize_match_text(str(value)) for value in evidence.get("heading_path", [])]
    actual_heading = [_normalize_match_text(str(value)) for value in source.get("heading_path", [])]
    if expected_heading and not all(value in actual_heading for value in expected_heading):
        return False
    expected_type = str(evidence.get("element_type") or "")
    if expected_type and expected_type not in {str(value) for value in source.get("element_types", [])}:
        return False
    page = evidence.get("page")
    start, end = source.get("page_start"), source.get("page_end")
    return not page or bool(start and end and int(start) <= int(page) <= int(end))


def _same_document(source: dict[str, Any], evidence: dict[str, Any]) -> bool:
    expected = str(evidence.get("document_id") or evidence.get("document_key") or "").casefold()
    if not expected:
        return True
    filename = str(source.get("filename", "")).replace("\\", "/").rsplit("/", 1)[-1]
    stem = filename.rsplit(".", 1)[0].casefold()
    actual = {
        str(source.get("document_id", "")).casefold(),
        str(source.get("source", "")).casefold(),
        stem,
    }
    return expected in actual


def _normalize_match_text(value: str) -> str:
    """Normalize formatting-only differences without fuzzy semantic matching."""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", "", normalized)


def _percentile(values: Sequence[int], fraction: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, round((len(values) - 1) * fraction)))
    return float(values[index])

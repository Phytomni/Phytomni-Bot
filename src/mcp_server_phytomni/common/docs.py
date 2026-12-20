# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Prompt context formatting and canonical document-digest helpers.

Functions: format_upload_context, format_retrieved_doc_context,
    format_retrieved_doc_fragment, canonical_doc_digest_entry,
    canonical_documents_digest.
"""

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..contracts.canonical_json import canonical_sha256
from .responses import join_limited_fragments


def format_upload_context(
    upload_texts: Iterable[str],
    max_tokens: int,
    initial_length: int = 0,
) -> tuple[str, int]:
    """Format uploaded file texts as bounded prompt context.

    Args:
        upload_texts: Iterable of text content from uploaded files.
        max_tokens: Maximum combined character length allowed.
        initial_length: Starting length before processing (default 0).

    Returns:
        tuple[str, int]: Formatted context string with file markers
        and total length.
    """
    fragments = (
        f"[user upload file {index + 1} begin]\n"
        f"{text}\n[user upload file {index + 1} end]"
        for index, text in enumerate(upload_texts)
    )
    return join_limited_fragments(
        fragments,
        max_tokens=max_tokens,
        initial_length=initial_length,
    )


def format_retrieved_doc_context(
    docs: Iterable[Mapping[str, Any]],
    max_tokens: int,
    initial_length: int = 0,
) -> tuple[str, int]:
    """Format retrieved documents as bounded prompt context.

    Args:
        docs: Iterable of document dicts with 'title', 'content',
            and optional 'subtitle'.
        max_tokens: Maximum combined character length allowed.
        initial_length: Starting length before processing (default 0).

    Returns:
        tuple[str, int]: Formatted context string with document markers
        and total length.
    """
    fragments = (
        format_retrieved_doc_fragment(doc, index)
        for index, doc in enumerate(docs)
    )
    return join_limited_fragments(
        fragments,
        max_tokens=max_tokens,
        initial_length=initial_length,
    )


def format_retrieved_doc_fragment(
    doc: Mapping[str, Any],
    index: int,
    label: str = "document",
) -> str:
    """Format one retrieved document fragment for prompt context.

    Args:
        doc: Document dict with 'title' and 'content' or 'big_content' fields.
        index: Zero-based index for numbering the fragment.
        label: Label for the fragment type (default 'document').

    Returns:
        str: Formatted fragment with title, body, and markers.
    """
    header = f"[{label} {index + 1} begin] {doc['title']}"
    content_field = doc.get("big_content") or doc.get("content") or ""
    body = (
        f"{doc['subtitle']}\n{content_field}"
        if doc.get("subtitle")
        else content_field
    )
    return f"{header}\n{body} [{label} {index + 1} end]"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_doc_digest_entry(
    doc: Mapping[str, Any],
    *,
    content_sha256_override: str | None = None,
) -> dict[str, Any]:
    """Build a canonical digest entry matching rendered document fragments.

    Mirrors rendered precedence (``big_content`` over ``content``) and includes
    ``subtitle``, raw ``content``, and ``big_content`` hashes so tampering with
    any rendered field changes the digest.
    """
    raw_content = doc.get("content")
    raw_big = doc.get("big_content")
    raw_subtitle = doc.get("subtitle")
    raw_doc_id = doc.get("doc_id")
    raw_score = doc.get("score")
    rendered = (
        raw_big
        if isinstance(raw_big, str) and raw_big
        else (raw_content if isinstance(raw_content, str) else None)
    )
    if content_sha256_override is not None:
        content_sha = content_sha256_override
    elif rendered is not None:
        content_sha = _sha256_text(rendered)
    elif isinstance(doc.get("content_sha256"), str):
        content_sha = str(doc["content_sha256"])
    else:
        content_sha = _sha256_text("")
    score_val: float | None = None
    if (
        isinstance(raw_score, (int, float))
        and not isinstance(raw_score, bool)
        and math.isfinite(raw_score)
    ):
        score_val = float(raw_score)
    return {
        "chunk_id": str(doc.get("chunk_id", "")),
        "doc_id": str(raw_doc_id) if raw_doc_id is not None else None,
        "title_sha256": _sha256_text(str(doc.get("title", ""))),
        "subtitle_sha256": (
            _sha256_text(raw_subtitle)
            if isinstance(raw_subtitle, str)
            else None
        ),
        "content_sha256": content_sha,
        "raw_content_sha256": (
            _sha256_text(raw_content) if isinstance(raw_content, str) else None
        ),
        "big_content_sha256": (
            _sha256_text(raw_big) if isinstance(raw_big, str) else None
        ),
        "score": score_val,
    }


def canonical_documents_digest(
    documents: Sequence[Mapping[str, Any]],
    *,
    evidence_version: str | None = None,
    truncation_boundary: Mapping[str, Any] | None = None,
) -> str:
    """Compute a canonical SHA-256 digest over ordered evidence documents."""
    entries = [canonical_doc_digest_entry(item) for item in documents]
    return canonical_sha256(
        {
            "documents": entries,
            "evidence_version": evidence_version,
            "truncation_boundary": (
                dict(truncation_boundary)
                if truncation_boundary is not None
                else None
            ),
        }
    )

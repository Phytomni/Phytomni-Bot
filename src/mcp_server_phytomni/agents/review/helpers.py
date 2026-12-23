# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure helpers shared across the review workflow mixins.

JSON extraction, document fragment formatting, and citation
normalization helpers consumed by planning, report, and summary mixins
without going through the DeepResearchAgent class instance.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from json import loads
from typing import Any

from ...graphs.chat_adapters import build_chat_kwargs_for
from ...mcp.formatting.cited import validate_claim_evidence_bindings
from ...runtime.locale import SupportedLocale
from ..shared.claim_verification.materials import (
    _resolve_doc_id,
    classify_doc_identity,
)

CITATION_PATTERN = (
    r"\[(?:add )?document [^\]]+\]|\[[Ss]?\d+-\d{3}\]|\[[sS]?\d{3}\]"
)
_CITATION_BLOCK_SORT_PATTERN = re.compile(
    r"\[document:\d+\](?:[\s,]*\[document:\d+\])+",
    re.ASCII,
)
_NUMBERED_TAG_PATTERN = re.compile(
    r"\[document:(\d+)\]|<sup>\[?(\d+)\]?</sup>|\[(\d+)\]",
    re.ASCII,
)

type TextEdit = tuple[int, int, str]


def build_review_chat_kwargs(
    config: Any,
    sensitive_config: Any,
    locale: SupportedLocale | None,
    *,
    with_follow_up: bool = False,
) -> dict[str, Any]:
    """Build the shared review Chat options for one workflow node."""
    return build_chat_kwargs_for(
        config,
        sensitive_config,
        with_follow_up=with_follow_up,
        locale=locale,
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output."""
    start_index = text.find("{")
    end_index = text.rfind("}") + 1
    if start_index == -1 or end_index <= start_index:
        return {}
    try:
        parsed = loads(text[start_index:end_index])
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _doc_content(doc: dict[str, Any]) -> str:
    """Return the best available document text field."""
    return str(doc.get("big_content") or doc.get("content") or "")


def _format_doc_fragment(doc: dict[str, Any], doc_id: str) -> str:
    """Format a retrieved document as a prompt fragment."""
    title = doc.get("title", "")
    subtitle = doc.get("subtitle", "")
    content = _doc_content(doc)
    body = f"{subtitle}\n{content}" if subtitle else content
    return f"[{doc_id} begin] {title}\n{body} [{doc_id} end]"


def _normalize_citation_id(raw_id: str) -> str:
    """Normalize short citation aliases to internal document IDs."""
    if re.match(r"^[Ss]\d+-\d{3}$", raw_id):
        return f"add document {raw_id.upper()}"
    if re.match(r"^\d{3}$", raw_id):
        return f"document {raw_id}"
    if re.match(r"^[Ss]\d{3}$", raw_id):
        return f"document {raw_id[1:]}"
    return raw_id


def _copy_doc_with_number(
    source_doc: dict[str, Any] | None, current_ref_number: int
) -> dict[str, Any]:
    if source_doc is None:
        return {
            "doc_id": current_ref_number,
            "title": "Unknown Document",
            "content": "Content missing due to invalid reference.",
        }
    doc_copy = source_doc.copy()
    stable_id = source_doc.get("source_doc_id") or source_doc.get("doc_id")
    if isinstance(stable_id, str) and stable_id.strip():
        doc_copy.setdefault("source_doc_id", stable_id.strip())
    elif (
        isinstance(source_doc.get("file_id"), str)
        and source_doc["file_id"].strip()
    ):
        doc_copy.setdefault("source_doc_id", source_doc["file_id"].strip())
    doc_copy["doc_id"] = current_ref_number
    return doc_copy


def _collect_renumber_tags(
    summary_text: str,
) -> tuple[dict[str, int], tuple[str, ...]]:
    tag_to_number: dict[str, int] = {}
    ordered_norm_ids: list[str] = []
    for tag in dict.fromkeys(re.findall(CITATION_PATTERN, summary_text)):
        norm_id = _normalize_citation_id(tag.strip("[]"))
        norm_tag = f"[{norm_id}]"
        if norm_tag in tag_to_number:
            continue
        tag_to_number[norm_tag] = len(ordered_norm_ids) + 1
        ordered_norm_ids.append(norm_id)
    return tag_to_number, tuple(ordered_norm_ids)


def _apply_renumber_pass1(
    summary_text: str, tag_to_number: Mapping[str, int]
) -> tuple[str, tuple[TextEdit, ...], dict[str, str]]:
    edits: list[TextEdit] = []
    parts: list[str] = []
    ref_map: dict[str, str] = {}
    cursor = 0
    for match in re.finditer(CITATION_PATTERN, summary_text):
        raw_tag = match.group(0)
        norm_id = _normalize_citation_id(raw_tag.strip("[]"))
        ref_number = tag_to_number.get(f"[{norm_id}]", "?")
        repl = f"[document:{ref_number}]"
        ref_map[raw_tag] = repl
        ref_map[f"[{norm_id}]"] = repl
        parts.append(summary_text[slice(cursor, match.start())])
        parts.append(repl)
        if repl != raw_tag:
            edits.append((match.start(), match.end(), repl))
        cursor = match.end()
    parts.append(summary_text[cursor:])
    return "".join(parts), tuple(edits), ref_map


def _apply_renumber_pass2(step1_text: str) -> tuple[str, tuple[TextEdit, ...]]:
    edits: list[TextEdit] = []
    parts: list[str] = []
    cursor = 0
    for match in _CITATION_BLOCK_SORT_PATTERN.finditer(step1_text):
        nums = [
            int(num)
            for num in re.findall(r"\[document:(\d+)\]", match.group(0))
        ]
        repl = "".join(f"[document:{num}]" for num in sorted(set(nums)))
        parts.append(step1_text[slice(cursor, match.start())])
        parts.append(repl)
        if repl != match.group(0):
            edits.append((match.start(), match.end(), repl))
        cursor = match.end()
    parts.append(step1_text[cursor:])
    return "".join(parts), tuple(edits)


def compute_renumber_edits(
    summary_text: str,
) -> tuple[
    str,
    tuple[str, ...],
    tuple[tuple[TextEdit, ...], tuple[TextEdit, ...]],
    dict[str, str],
]:
    """Renumber Review tags to ``[document:N]`` and return exact edit passes.

    Returns ``(formatted_text, ordered_norm_ids, (pass1, pass2), ref_map)``
    where ``pass1`` records tag replacements and ``pass2`` records adjacent
    citation-cluster sorting/deduplication without consuming trailing space.
    """
    tag_to_number, ordered_norm_ids = _collect_renumber_tags(summary_text)
    step1_text, pass1_edits, ref_map = _apply_renumber_pass1(
        summary_text, tag_to_number
    )
    formatted_text, pass2_edits = _apply_renumber_pass2(step1_text)
    return (
        formatted_text,
        ordered_norm_ids,
        (pass1_edits, pass2_edits),
        ref_map,
    )


def _renumber_citations(
    summary_text: str, doc_list: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """Convert internal citation IDs to public [document:N] references."""
    final_doc_lookup = {
        str(doc.get("doc_id", "")): doc
        for doc in doc_list
        if doc.get("doc_id")
    }
    formatted_text, ordered_norm_ids, _passes, _ref_map = (
        compute_renumber_edits(summary_text)
    )
    ordered_doc_list = [
        _copy_doc_with_number(final_doc_lookup.get(norm_id), idx)
        for idx, norm_id in enumerate(ordered_norm_ids, start=1)
    ]
    return formatted_text, ordered_doc_list


def renumber_citations_with_evidence(
    summary_text: str,
    doc_list: list[dict[str, Any]],
    claim_evidence: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, list[dict[str, Any]], tuple[dict[str, Any], ...]]:
    """Renumber citations while preserving stable claim-evidence bindings."""
    formatted_text, ordered_doc_list = _renumber_citations(
        summary_text, doc_list
    )
    if not claim_evidence:
        return formatted_text, ordered_doc_list, ()
    rebound = validate_claim_evidence_bindings(
        claim_evidence, ordered_doc_list
    )
    return formatted_text, ordered_doc_list, rebound


def _is_database_doc(doc: Mapping[str, Any]) -> bool:
    mat_type, _ = classify_doc_identity(doc)
    return mat_type == "database_annotation"


def _index_review_docs(
    doc_list: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[str, tuple[int, Mapping[str, Any]]],
    dict[int, tuple[int, Mapping[str, Any]]],
]:
    by_id: dict[str, tuple[int, Mapping[str, Any]]] = {}
    by_num: dict[int, tuple[int, Mapping[str, Any]]] = {}
    for idx, doc in enumerate(doc_list, start=1):
        raw_id = doc.get("doc_id")
        if isinstance(raw_id, int) and not isinstance(raw_id, bool):
            by_num.setdefault(raw_id, (idx, doc))
        elif isinstance(raw_id, str) and raw_id.strip():
            by_id.setdefault(raw_id.strip(), (idx, doc))
    return by_id, by_num


def extract_review_raw_citation_bindings(
    summary_text: str,
    doc_list: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, str], ...]:
    """Capture pre- or post-renumbering Review citation bindings.

    Excludes ``database_annotation`` records so database notes are never
    promoted into checkable literature citations.
    """
    if not summary_text or not doc_list:
        return ()
    by_id, by_num = _index_review_docs(doc_list)
    bindings: list[tuple[str, str]] = []
    seen: set[str] = set()
    for tag in re.findall(CITATION_PATTERN, summary_text):
        if tag in seen:
            continue
        seen.add(tag)
        raw_inner = tag.strip("[]")
        hit = by_id.get(_normalize_citation_id(raw_inner)) or by_id.get(
            raw_inner
        )
        if hit is not None and not _is_database_doc(hit[1]):
            bindings.append((tag, _resolve_doc_id(hit[1], hit[0])))
    for match in _NUMBERED_TAG_PATTERN.finditer(summary_text):
        tag = match.group(0)
        raw_num = match.group(1) or match.group(2) or match.group(3)
        if tag in seen or (
            match.group(3) is not None and raw_num.startswith("0")
        ):
            continue
        num = int(raw_num)
        hit = by_num.get(num) or (
            (num, doc_list[num - 1]) if 1 <= num <= len(doc_list) else None
        )
        if hit is not None and not _is_database_doc(hit[1]):
            bindings.append((tag, _resolve_doc_id(hit[1], hit[0])))
            seen.add(tag)
    return tuple(bindings)

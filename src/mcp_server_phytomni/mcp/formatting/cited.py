# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Format chat and citation-bearing MCP responses."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...agents.shared.citation_enrichment import CITATION_BIBLIO_FIELDS
from ...agents.shared.citation_metadata import (
    CITATION_STATUS_KEY,
    CITATION_STATUS_LOOKUP_FAILED,
    CITATION_STATUS_MISSING,
    canonical_doi_urls,
    normalize_doi,
)
from ...common.responses import message_content, parse_json_object_fragment
from ...config import CitationConfig
from ..universal_failures import project_universal_failure_metadata
from ._claim_delivery_codec import (
    extract_v2_delivery_mapping,
    is_v2_claim_delivery,
    reconstruct_delivery_payload,
)
from ._shared import (
    first_message,
    follow_up_questions,
    mapping_sequence,
    phytomni_state,
)
from .models import (
    VALID_CLAIM_RELATIONS,
    VALID_VERIFICATION_ORIGINS,
    ClaimEvidenceRelation,
    ClaimVerificationOrigin,
    ClaimVersionSource,
    FormattedToolResult,
    bound_snippet,
    build_claim_evidence_artifact_descriptor,
    clean_document_title,
    clean_retrieval_title,
    compute_content_hash_version,
    dedupe_claim_bindings,
    document_has_segment,
    extract_document_segments,
    extract_document_text,
    resolve_document_version,
    resolve_stable_doc_id,
    select_best_segment,
    validate_claim_evidence_bindings,
)
from .redaction import (
    coerce_claim_relation,
    coerce_verification_origin,
    redact_claim_evidence,
    unsupported_claim_binding,
)

_CITATION_ITEM_PATTERN = r"(?:[A-Za-z]+[:\s]*)?\d+"
_CITATION_TOKEN_PATTERN = (
    rf"\[{_CITATION_ITEM_PATTERN}(?:,\s*{_CITATION_ITEM_PATTERN})*\]"
)
_CITATION_PATTERN = re.compile(
    rf"\[({_CITATION_ITEM_PATTERN}(?:,\s*{_CITATION_ITEM_PATTERN})*)\]"
)
_CITATION_BLOCK_PATTERN = re.compile(
    rf"{_CITATION_TOKEN_PATTERN}" rf"(?:[ \t]*{_CITATION_TOKEN_PATTERN})*"
)
_SUP_INNER_PATTERN = r"\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*"
_SUP_PATTERN = re.compile(
    rf"<sup(?:\s[^>]*)?>({_SUP_INNER_PATTERN})</sup>",
    re.IGNORECASE,
)
_CITATION_OR_SUP_PATTERN = re.compile(
    rf"(?P<lead>[ \t]*)"
    rf"(?:(?:{_CITATION_BLOCK_PATTERN.pattern})"
    rf"|(?:{_SUP_PATTERN.pattern}))",
    re.IGNORECASE,
)
_ANNOTATION_MARKER_PATTERN = re.compile(
    r"[ \t]*\[annotation(?:\s+data)?(?::[^\]]*)?\]",
    re.IGNORECASE,
)
_AUTHOR_SUFFIXES = frozenset(("Jr", "Sr", "II", "III", "IV"))
_MARKDOWN_CONTROL_PATTERN = re.compile(r"([\\`*_\[\]{}()#+!|])")
_DISPLAY_CONTROL_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


@dataclass(frozen=True, slots=True)
class _CitationNormalization:
    """Detailed cited projection used by the canonical result formatter."""

    answer: str
    references: tuple[Mapping[str, Any], ...]
    metadata_degraded: bool
    claim_evidence: tuple[Mapping[str, Any], ...] = ()


def format_message_result(
    content: Mapping[str, Any],
    *,
    arguments: Mapping[str, Any] | None = None,
) -> FormattedToolResult:
    """Format an OpenAI-style response with one assistant message."""
    del arguments
    message = first_message(content)
    return FormattedToolResult(
        answer=str(message.get("content", "")),
        follow_up_questions=follow_up_questions(message),
    )


def _v2_formatted_result(
    answer: str,
    message: Mapping[str, Any],
    metadata: dict[str, Any],
    references: tuple[Mapping[str, Any], ...] = (),
) -> FormattedToolResult | None:
    delivery = extract_v2_delivery_mapping(message)
    if delivery is None:
        raw_nested = message.get("claim_delivery")
        if is_v2_claim_delivery(raw_nested) and isinstance(
            raw_nested, Mapping
        ):
            delivery = extract_v2_delivery_mapping(raw_nested)
    if delivery is None:
        return None
    delivery = reconstruct_delivery_payload(delivery)
    if delivery.get("delivery_state") == "inline":
        inv = tuple(mapping_sequence(delivery.get("claim_inventory")))
        rows = tuple(mapping_sequence(delivery.get("claim_evidence")))
        return FormattedToolResult(
            answer=answer,
            follow_up_questions=follow_up_questions(message),
            metadata=metadata,
            references=references,
            claim_evidence=rows,
            claim_inventory=inv,
            claim_delivery=delivery,
        )
    return FormattedToolResult(
        answer=answer,
        follow_up_questions=follow_up_questions(message),
        metadata=metadata,
        references=references,
        claim_delivery=delivery,
    )


def format_cited_message_result(
    content: Mapping[str, Any],
    *,
    arguments: Mapping[str, Any] | None = None,
) -> FormattedToolResult:
    """Format an OpenAI-style response and normalize cited documents.

    The answer text stays as markdown with inline HTML superscript citation
    markers; deduplicated citation documents flow through the structured
    ``references`` field. ReviewAgent fan-out failures on
    ``phytomni_state.failures`` surface as universal failure keys.
    """
    del arguments
    message = first_message(content)
    raw_content = message.get("content")
    answer = "" if raw_content is None else str(raw_content)
    state = phytomni_state(content)
    metadata: dict[str, Any] = (
        project_universal_failure_metadata(state)
        if state.get("failures")
        else {}
    )
    doc_list = tuple(mapping_sequence(message.get("doc_list")))
    if not doc_list:
        clean_answer = _ANNOTATION_MARKER_PATTERN.sub("", answer)
        v2_result = _v2_formatted_result(clean_answer, message, metadata)
        if v2_result is not None:
            return v2_result
        raw_claims = tuple(mapping_sequence(message.get("claim_evidence")))
        claim_evidence = (
            redact_claim_evidence(
                validate_claim_evidence_bindings(raw_claims, ())
            )
            if raw_claims
            else ()
        )
        return FormattedToolResult(
            answer=clean_answer,
            follow_up_questions=follow_up_questions(message),
            metadata=metadata,
            claim_evidence=claim_evidence,
        )
    has_v2 = is_v2_claim_delivery(message) or is_v2_claim_delivery(
        message.get("claim_delivery")
    )
    raw_claims = (
        ()
        if has_v2
        else tuple(mapping_sequence(message.get("claim_evidence")))
    )
    normalized = _normalize_citations_detailed(
        answer, doc_list, raw_claims=raw_claims
    )
    if normalized.metadata_degraded:
        metadata["citation_metadata_degraded"] = True
    v2_result = _v2_formatted_result(
        normalized.answer, message, metadata, normalized.references
    )
    if v2_result is not None:
        return v2_result
    return FormattedToolResult(
        answer=normalized.answer,
        follow_up_questions=follow_up_questions(message),
        metadata=metadata,
        references=normalized.references,
        claim_evidence=normalized.claim_evidence,
    )


def _omit_unmatched_enabled() -> bool:
    """Return whether unmatched cited documents should be omitted."""
    return bool(CitationConfig().CITATION_OMIT_UNMATCHED)


def normalize_citations(
    answer: str,
    doc_list: Sequence[Mapping[str, Any]],
) -> tuple[str, tuple[Mapping[str, Any], ...]]:
    """Deduplicate cited documents and rewrite citation indices."""
    normalized = _normalize_citations_detailed(answer, doc_list)
    return normalized.answer, normalized.references


def _reconcile_claim_evidence(
    answer: str,
    doc_list: Sequence[Mapping[str, Any]],
    selected_pairs: Sequence[tuple[int, Mapping[str, Any]]],
    raw_claims: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Rebind, validate, and redact claim evidence after citation norm."""
    candidates = (
        raw_claims
        if raw_claims
        else extract_deterministic_claim_evidence(answer, doc_list)
    )
    if not candidates:
        return ()
    allowed_doc_keys: set[tuple[str, str | None]] = set()
    for old_index, doc in selected_pairs:
        stable_id = resolve_stable_doc_id(doc, fallback_index=old_index)
        if stable_id is not None:
            doc_ver, _ = resolve_document_version(doc)
            allowed_doc_keys.add((stable_id, doc_ver))
    validated = validate_claim_evidence_bindings(
        candidates,
        doc_list,
        allowed_doc_keys=allowed_doc_keys,
    )
    return redact_claim_evidence(validated)


def _replace_citation_cluster(
    match: re.Match[str], old_to_new: Mapping[int, int]
) -> str:
    lead = match.group("lead") or ""
    token = match.group(0).removeprefix(lead)
    if token.lower().startswith("<sup"):
        sup_match = _SUP_PATTERN.fullmatch(token)
        inner = sup_match.group(1) if sup_match is not None else ""
        source_numbers = list(numbers_from_compact(inner))
    else:
        source_numbers = [
            old_index
            for citation in _CITATION_PATTERN.finditer(token)
            for old_index in numbers_from_match(citation)
        ]
    new_numbers = [
        old_to_new[old_index]
        for old_index in source_numbers
        if old_index in old_to_new
    ]
    compacted = compact_citation_numbers(new_numbers)
    if compacted:
        return f"{lead}<sup>{compacted}</sup>"
    return ""


def _rewrite_citation_tokens(
    answer: str, old_to_new: Mapping[int, int]
) -> str:
    return _CITATION_OR_SUP_PATTERN.sub(
        lambda match: _replace_citation_cluster(match, old_to_new),
        answer,
    )


def _select_cited_documents(
    answer: str,
    doc_list: Sequence[Mapping[str, Any]],
    *,
    omit_unmatched: bool | None = None,
) -> tuple[
    list[Mapping[str, Any]],
    list[tuple[int, Mapping[str, Any]]],
    dict[int, int],
    bool,
]:
    """Select deduplicated references and build old-to-new index map."""
    if omit_unmatched is None:
        omit_unmatched = _omit_unmatched_enabled()
    selected_docs: list[Mapping[str, Any]] = []
    selected_pairs: list[tuple[int, Mapping[str, Any]]] = []
    old_to_new: dict[int, int] = {}
    seen_keys: dict[str, int] = {}
    metadata_degraded = False

    for old_index in citation_order_for(answer):
        if old_index < 1 or old_index > len(doc_list):
            continue
        doc = doc_list[old_index - 1]
        if (
            omit_unmatched
            and doc.get(CITATION_STATUS_KEY) == CITATION_STATUS_MISSING
        ):
            continue
        doc_key = document_key(doc, old_index)
        if doc_key in seen_keys:
            old_to_new[old_index] = seen_keys[doc_key]
            continue
        if doc.get(CITATION_STATUS_KEY) in {
            CITATION_STATUS_MISSING,  # switch off only reaches here
            CITATION_STATUS_LOOKUP_FAILED,
        }:
            metadata_degraded = True
        selected_docs.append(reference_payload(doc))
        selected_pairs.append((old_index, doc))
        seen_keys[doc_key] = len(selected_docs)
        old_to_new[old_index] = len(selected_docs)

    return selected_docs, selected_pairs, old_to_new, metadata_degraded


def _normalize_citations_detailed(
    answer: str,
    doc_list: Sequence[Mapping[str, Any]],
    *,
    omit_unmatched: bool | None = None,
    raw_claims: Sequence[Mapping[str, Any]] = (),
) -> _CitationNormalization:
    """Return normalized citations plus selected metadata status."""
    selected_docs, selected_pairs, old_to_new, metadata_degraded = (
        _select_cited_documents(
            answer,
            doc_list,
            omit_unmatched=omit_unmatched,
        )
    )

    rewritten = _rewrite_citation_tokens(answer, old_to_new)
    return _CitationNormalization(
        answer=_ANNOTATION_MARKER_PATTERN.sub("", rewritten),
        references=tuple(selected_docs),
        metadata_degraded=metadata_degraded,
        claim_evidence=_reconcile_claim_evidence(
            answer, doc_list, selected_pairs, raw_claims
        ),
    )


def citation_order_for(answer: str) -> tuple[int, ...]:
    """Return cited document indices in first-appearance order."""
    events: list[tuple[int, int]] = []
    for match in _CITATION_PATTERN.finditer(answer):
        for number in numbers_from_match(match):
            events.append((match.start(), number))
    for match in _SUP_PATTERN.finditer(answer):
        for number in numbers_from_compact(match.group(1)):
            events.append((match.start(), number))
    events.sort(key=lambda item: item[0])
    seen_indices: set[int] = set()
    ordered_indices: list[int] = []
    for _, number in events:
        if number not in seen_indices:
            seen_indices.add(number)
            ordered_indices.append(number)
    return tuple(ordered_indices)


def numbers_from_match(match: re.Match[str]) -> tuple[int, ...]:
    """Return numeric citation values from a regex match."""
    numbers: list[int] = []
    for raw_number in re.findall(r"\d+", match.group(1)):
        try:
            numbers.append(int(raw_number))
        except ValueError:
            continue
    return tuple(numbers)


def numbers_from_compact(inner: str) -> tuple[int, ...]:
    """Return indices encoded in a client ``<sup>1-3,5</sup>`` body."""
    numbers: list[int] = []
    for raw_part in inner.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            ends = [piece.strip() for piece in part.split("-", 1)]
            if len(ends) != 2:
                continue
            try:
                start = int(ends[0])
                end = int(ends[1])
            except ValueError:
                continue
            low, high = (start, end) if start <= end else (end, start)
            numbers.extend(range(low, high + 1))
            continue
        try:
            numbers.append(int(part))
        except ValueError:
            continue
    return tuple(numbers)


def compact_citation_numbers(numbers: Sequence[int]) -> str:
    """Deduplicate, sort, and compact runs of three or more references."""
    ordered_numbers = sorted(set(numbers))
    if not ordered_numbers:
        return ""

    fragments: list[str] = []
    run_start = ordered_numbers[0]
    run_end = run_start
    for number in ordered_numbers[1:]:
        if number == run_end + 1:
            run_end = number
            continue
        fragments.extend(_citation_run_fragments(run_start, run_end))
        run_start = run_end = number
    fragments.extend(_citation_run_fragments(run_start, run_end))
    return ",".join(fragments)


def _citation_run_fragments(start: int, end: int) -> tuple[str, ...]:
    """Render one citation run using ranges only for three-plus numbers."""
    if start == end:
        return (str(start),)
    if end == start + 1:
        return (str(start), str(end))
    return (f"{start}-{end}",)


def document_key(doc: Mapping[str, Any], index: int) -> str:
    """Return a stable deduplication key for a cited document."""
    identity = (
        doc.get("file_id")
        or doc.get("source_doc_id")
        or (doc.get("doc_id") if isinstance(doc.get("doc_id"), str) else None)
    )
    doc_ver, _ = resolve_document_version(doc)
    base = identity if identity else (doc.get("title") or index)
    if doc_ver is not None:
        return f"{base}@{doc_ver}"
    return str(base)


def reference_payload(doc: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the reference metadata exposed to clients."""
    file_id = doc.get("file_id")
    title = clean_retrieval_title(doc.get("title"))
    payload: dict[str, Any] = {"file_id": file_id, "title": title}
    for key in CITATION_BIBLIO_FIELDS:
        value = doc.get(key)
        if value is not None:
            payload[key] = value
    payload["formatted_citation"] = format_nature_citation(doc, title)
    if _preferred_doi(doc) is None or _is_title_only_status(doc):
        payload["doi_missing"] = True
    return payload


def format_authors(value: object) -> str:
    """Conservatively format semicolon-delimited author metadata."""
    authors = _formatted_author_tokens(value)
    return _join_authors(authors)


def _formatted_author_tokens(value: object) -> list[str]:
    """Parse raw author separators before any display escaping."""
    if not isinstance(value, str) or not value.strip():
        return []
    return [
        formatted
        for token in _single_line_text(value).split(";")
        if (formatted := _format_author_token(token.strip()))
    ]


def _join_authors(authors: list[str]) -> str:
    """Join already formatted author tokens conservatively."""
    if not authors:
        return ""
    if len(authors) > 5:
        return f"{authors[0]} et al."
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return " & ".join(authors)
    return f"{', '.join(authors[:-1])} & {authors[-1]}"


def _escaped_authors(value: object) -> str:
    """Escape parsed author tokens without escaping owned separators."""
    return _join_authors(
        [
            _markdown_escape(author)
            for author in _formatted_author_tokens(value)
        ]
    )


def format_nature_citation(doc: Mapping[str, Any], title: str) -> str:
    """Assemble one escaped Nature-style display citation."""
    if _is_title_only_status(doc):
        return _markdown_escape(title)

    authors = _escaped_authors(doc.get("au"))
    citation_title = _markdown_escape(str(doc.get("ti") or title))
    source = _markdown_escape_optional(doc.get("so"))
    volume = _markdown_escape_optional(doc.get("vl"))
    locator = _page_or_article_number(doc)
    year = _markdown_escape_optional(doc.get("py"))
    doi = _preferred_doi(doc)

    fragments: list[str] = []
    if authors:
        fragments.append(_sentence(authors))
    if citation_title:
        fragments.append(_sentence(citation_title))

    publication: list[str] = []
    if source:
        publication.append(f"*{source}*")
    if volume:
        publication.append(f"**{volume + ',' if locator else volume}**")
    if locator:
        publication.append(locator)
    if year:
        publication.append(f"({year})")
    if publication:
        fragments.append(_sentence(" ".join(publication)))

    if doi is not None:
        visible, target = canonical_doi_urls(doi)
        fragments.append(f"[{visible}]({target})")
    return " ".join(fragments)


def _format_author_token(token: str) -> str:
    """Format one standard author token or preserve it unchanged."""
    if not token:
        return ""
    parts = [part.strip() for part in token.split(",")]
    if len(parts) not in {2, 3}:
        return token
    surname, initials = parts[:2]
    suffix = parts[2] if len(parts) == 3 else None
    if not surname or not initials:
        return token
    if suffix is not None and suffix not in _AUTHOR_SUFFIXES:
        return token
    compact_initials = initials.replace(".", "").replace(" ", "")
    groups = compact_initials.split("-")
    if not groups or any(
        not group or not group.isalpha() or not group.isupper()
        for group in groups
    ):
        return token
    formatted_groups = [
        " ".join(f"{char}." for char in group) for group in groups
    ]
    formatted_initials = "-".join(formatted_groups)
    result = f"{surname}, {formatted_initials}"
    return f"{result} {suffix}" if suffix is not None else result


def _page_or_article_number(doc: Mapping[str, Any]) -> str:
    """Return escaped pages, one endpoint, or an article number."""
    beginning = _markdown_escape_optional(doc.get("bp"))
    ending = _markdown_escape_optional(doc.get("ep"))
    if beginning and ending:
        return beginning if beginning == ending else f"{beginning}–{ending}"
    if beginning or ending:
        return beginning or ending
    return _markdown_escape_optional(doc.get("ar"))


def _preferred_doi(doc: Mapping[str, Any]) -> str | None:
    """Prefer DI and use only an approved resolver URL from DL."""
    raw_di = doc.get("di")
    if raw_di is not None:
        if not isinstance(raw_di, str):
            return None
        if raw_di.strip():
            return normalize_doi(raw_di)
    return normalize_doi(doc.get("dl"), require_resolver_url=True)


def _is_title_only_status(doc: Mapping[str, Any]) -> bool:
    """Return whether lookup status requires title-only degradation."""
    return doc.get(CITATION_STATUS_KEY) in {
        CITATION_STATUS_MISSING,
        CITATION_STATUS_LOOKUP_FAILED,
    }


def _markdown_escape_optional(value: object) -> str:
    """Escape one optional source value as display text."""
    return _markdown_escape(str(value)) if value is not None else ""


def _markdown_escape(value: str) -> str:
    """Escape HTML and Markdown controls before adding owned markup."""
    escaped = html.escape(_single_line_text(value), quote=False)
    return _MARKDOWN_CONTROL_PATTERN.sub(r"\\\1", escaped)


def _single_line_text(value: str) -> str:
    """Replace source-controlled controls before display formatting."""
    return _DISPLAY_CONTROL_PATTERN.sub(" ", value)


def _sentence(value: str) -> str:
    """Add one terminal period without duplicating existing punctuation."""
    return value if value.endswith((".", "?", "!")) else f"{value}."


__all__ = [
    "ClaimEvidenceRelation",
    "ClaimVerificationOrigin",
    "ClaimVersionSource",
    "VALID_CLAIM_RELATIONS",
    "VALID_VERIFICATION_ORIGINS",
    "build_claim_evidence_artifact_descriptor",
    "clean_document_title",
    "clean_retrieval_title",
    "compute_content_hash_version",
    "document_has_segment",
    "extract_deterministic_claim_evidence",
    "extract_document_segments",
    "extract_document_text",
    "format_authors",
    "format_cited_message_result",
    "format_message_result",
    "format_nature_citation",
    "reference_payload",
    "normalize_citations",
    "resolve_document_version",
    "resolve_stable_doc_id",
    "select_best_segment",
    "validate_claim_evidence_bindings",
    "verify_claim_evidence_post_hoc",
]


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_REF_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:references?|bibliography|参考文献)\s*[:：]?\s*$",
    re.IGNORECASE,
)
_DUAL_ID_HEADER_RE = re.compile(r"^\|\s*Symbol\s*\|\s*RAP-DB ID\s*\|", re.I)
_REVIEW_TAG_RE = re.compile(
    r"\[(?:add )?document [^\]]+\]|\[[Ss]?\d+-\d{3}\]|\[[sS]?\d{3}\]"
)
_NUMERIC_BRACKET_RE = re.compile(
    r"\[(?:[A-Za-z]+[:\s]*)?(\d+(?:\s*,\s*(?:[A-Za-z]+[:\s]*)?\d+)*)\]"
)
_SUP_TAG_RE = re.compile(
    r"<sup(?:\s[^>]*)?>(\d+(?:\s*[-,]\s*\d+)*)</sup>",
    re.IGNORECASE,
)
_ANY_CITE_RE = re.compile(
    r"(?:<sup(?:\s[^>]*)?>\d+(?:\s*[-,]\s*\d+)*</sup>"
    r"|\[(?:add )?document [^\]]+\]"
    r"|\[[Ss]?\d+-\d{3}\]"
    r"|\[[sS]?\d{3}\]"
    r"|\[(?:[A-Za-z]+[:\s]*)?\d+(?:\s*,\s*(?:[A-Za-z]+[:\s]*)?\d+)*\])",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?。！？])\s+(?=[A-Z0-9\u4e00-\u9fff])"
)


def _strip_answer_scaffolding(answer_text: str) -> str:
    body = _THINK_BLOCK_RE.sub("", answer_text)
    lines: list[str] = []
    for line in body.splitlines():
        if _REF_HEADING_RE.match(line) or _DUAL_ID_HEADER_RE.match(line):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _normalize_review_tag(raw_id: str) -> str:
    stripped = raw_id.strip()
    if re.fullmatch(r"[Ss]\d+-\d{3}", stripped):
        return f"add document {stripped.upper()}"
    if re.fullmatch(r"[Ss]\d{3}", stripped):
        return f"document {stripped[1:]}"
    if re.fullmatch(r"\d{3}", stripped):
        return f"document {stripped}"
    return stripped


def _expand_compact_nums(inner: str) -> list[int]:
    nums: list[int] = []
    for part in inner.split(","):
        piece = part.strip()
        if "-" in piece:
            ends = [end.strip() for end in piece.split("-", 1)]
            if len(ends) == 2 and ends[0].isdigit() and ends[1].isdigit():
                lo, hi = int(ends[0]), int(ends[1])
                nums.extend(range(min(lo, hi), max(lo, hi) + 1))
        elif piece.isdigit():
            nums.append(int(piece))
    return nums


def _cited_docs_for_sentence(
    sentence: str,
    doc_list: Sequence[Mapping[str, Any]],
) -> list[tuple[int | None, Mapping[str, Any] | None]]:
    by_tag = {
        str(doc.get("source_doc_id") or doc.get("doc_id") or ""): (idx, doc)
        for idx, doc in enumerate(doc_list, start=1)
        if isinstance(doc.get("doc_id"), str) or doc.get("source_doc_id")
    }
    by_int = {
        doc["doc_id"]: (idx, doc)
        for idx, doc in enumerate(doc_list, start=1)
        if isinstance(doc.get("doc_id"), int)
    }
    resolved: list[tuple[int | None, Mapping[str, Any] | None]] = []
    for match in _ANY_CITE_RE.finditer(sentence):
        token = match.group(0)
        if _REVIEW_TAG_RE.fullmatch(token):
            norm = _normalize_review_tag(token.strip("[]"))
            if norm in by_tag:
                resolved.append(by_tag[norm])
            elif (num_m := re.search(r"(\d+)$", norm)) is not None:
                num = int(num_m.group(1))
                resolved.append(_doc_by_number(num, doc_list, by_int))
            else:
                resolved.append((None, None))
        elif (sup_m := _SUP_TAG_RE.fullmatch(token)) is not None:
            for num in _expand_compact_nums(sup_m.group(1)):
                resolved.append(_doc_by_number(num, doc_list, by_int))
        elif (num_m := _NUMERIC_BRACKET_RE.fullmatch(token)) is not None:
            for raw_n in re.findall(r"\d+", num_m.group(1)):
                resolved.append(_doc_by_number(int(raw_n), doc_list, by_int))
    return resolved


def _doc_by_number(
    num: int,
    doc_list: Sequence[Mapping[str, Any]],
    by_int: Mapping[int, tuple[int, Mapping[str, Any]]],
) -> tuple[int | None, Mapping[str, Any] | None]:
    if num in by_int:
        return by_int[num]
    if 1 <= num <= len(doc_list):
        return num, doc_list[num - 1]
    return None, None


def _binding_for_doc(
    doc: Mapping[str, Any] | None,
    idx: int | None,
    claim_text: str,
) -> dict[str, Any]:
    if doc is None:
        return unsupported_claim_binding("auto_suggested")
    doc_id = resolve_stable_doc_id(doc, fallback_index=idx)
    doc_ver, ver_src = resolve_document_version(doc)
    locator, snippet = select_best_segment(doc, claim_text)
    relation = coerce_claim_relation(
        doc.get("relation"), default="related_only"
    )
    origin = coerce_verification_origin(doc.get("verification_origin"))
    if relation == "unsupported":
        return unsupported_claim_binding(origin)
    return {
        "doc_id": doc_id,
        "doc_title": clean_document_title(doc),
        "doc_version": doc_ver,
        "version_source": ver_src,
        "locator": locator,
        "snippet": snippet,
        "relation": relation,
        "verification_origin": origin,
    }


def extract_deterministic_claim_evidence(
    answer_text: str,
    doc_list: Sequence[Mapping[str, Any]],
    *,
    max_claims: int = 16,
) -> tuple[dict[str, Any], ...]:
    """Deterministically bind cited sentences to doc versions/locators."""
    cleaned = _strip_answer_scaffolding(answer_text)
    if not cleaned:
        return ()
    sentences = [
        part.strip()
        for para in cleaned.splitlines()
        for part in _SENTENCE_SPLIT_RE.split(para)
        if part.strip()
    ]
    claims: list[dict[str, Any]] = []
    for sentence in sentences:
        if len(claims) >= max_claims:
            break
        if not _ANY_CITE_RE.search(sentence):
            continue
        cited = _cited_docs_for_sentence(sentence, doc_list)
        if not cited:
            continue
        claim_text = " ".join(_ANY_CITE_RE.sub("", sentence).split()).strip()
        claim_text = re.sub(r"\s+([.,;!?。！？])", r"\1", claim_text)
        if len(claim_text) < 3:
            continue
        bindings = dedupe_claim_bindings(
            [_binding_for_doc(doc, idx, claim_text) for idx, doc in cited]
        )
        claims.append(
            {
                "claim_id": f"claim-{len(claims) + 1:03d}",
                "claim_text": claim_text,
                "evidence": bindings,
            }
        )
    return tuple(claims)


def _verifier_prompt(
    answer_text: str,
    doc_list: Sequence[Mapping[str, Any]],
    *,
    max_claims: int,
) -> str:
    doc_entries: list[dict[str, Any]] = []
    for idx, doc in enumerate(doc_list, start=1):
        doc_id = resolve_stable_doc_id(doc, fallback_index=idx)
        doc_ver, _src = resolve_document_version(doc)
        segments = [
            {"locator": loc, "snippet": bound_snippet(txt) or ""}
            for loc, txt in extract_document_segments(doc)
        ]
        doc_entries.append(
            {
                "doc_id": doc_id,
                "doc_title": clean_document_title(doc),
                "doc_version": doc_ver,
                "segments": segments,
            }
        )
    return (
        "Extract up to "
        f"{max_claims} factual claims from the answer below and classify each "
        "claim against the candidate document segments.\n"
        'Return strict JSON: {"claims": [{"claim_text": str, "bindings": '
        '[{"doc_id": str|null, "doc_version": str|null, "locator": str|null, '
        '"snippet": str|null, "relation": '
        '"supports|contradicts|related_only|unsupported"}]}]}.\n'
        "Never mark contradicts, related_only, or unsupported as supports.\n\n"
        f"Answer:\n{_strip_answer_scaffolding(answer_text)}\n\n"
        f"Documents JSON:\n{json.dumps(doc_entries, ensure_ascii=False)}"
    )


def _parse_verifier_claims(
    response: Any, max_claims: int
) -> list[dict[str, Any]]:
    if isinstance(response, Mapping) and "claims" in response:
        parsed: dict[str, Any] = dict(response)
    else:
        raw_text = (
            response
            if isinstance(response, str)
            else message_content(response or "")
        )
        parsed = parse_json_object_fragment(raw_text)
    raw_claims = parsed.get("claims")
    if not isinstance(raw_claims, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_claims[:max_claims], start=1):
        if not isinstance(item, Mapping):
            continue
        raw_bindings = item.get("bindings", item.get("evidence", ()))
        normalized.append(
            {
                "claim_id": f"claim-{idx:03d}",
                "claim_text": item.get("claim_text", ""),
                "evidence": (
                    list(raw_bindings)
                    if isinstance(raw_bindings, Sequence)
                    and not isinstance(raw_bindings, (str, bytes))
                    else []
                ),
            }
        )
    return normalized


async def verify_claim_evidence_post_hoc(
    *,
    answer_text: str,
    doc_list: Sequence[Mapping[str, Any]],
    verifier_chat: Callable[[str], Awaitable[Any]] | None,
    verify_enabled: bool = False,
    verify_limits: tuple[int, int] = (16, 8),
) -> tuple[dict[str, Any], ...]:
    """Run opt-in post-hoc verification or deterministic citation binding."""
    max_claims, max_calls = verify_limits
    if not verify_enabled or verifier_chat is None or max_calls < 1:
        return extract_deterministic_claim_evidence(
            answer_text, doc_list, max_claims=max_claims
        )
    if not _strip_answer_scaffolding(answer_text):
        return ()
    prompt = _verifier_prompt(answer_text, doc_list, max_claims=max_claims)
    try:
        response = await verifier_chat(prompt)
    except (RuntimeError, ValueError, TypeError, LookupError, OSError):
        return ()
    normalized = _parse_verifier_claims(response, max_claims)
    return (
        validate_claim_evidence_bindings(normalized, doc_list)
        if normalized
        else ()
    )

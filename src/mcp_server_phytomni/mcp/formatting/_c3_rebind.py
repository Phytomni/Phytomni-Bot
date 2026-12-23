# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Deterministic C3 bundle rebinding across cited-message formatting."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from pydantic import ValidationError

from ...agents.shared.claim_verification._primary_hooks import (
    current_primary_verification,
)
from ...agents.shared.claim_verification._service_support import (
    resolve_verification_id,
)
from ...agents.shared.claim_verification.types import (
    FrozenAnswer,
    VerificationRun,
)
from ...contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    ClaimEvidenceContractError,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceBundle,
    OriginalCitationCheck,
    validate_against_answer,
)
from ._shared import first_message, mapping_sequence
from .cited import (
    _ANNOTATION_MARKER_PATTERN,
    _CITATION_OR_SUP_PATTERN,
    _replace_citation_cluster,
    _select_cited_documents,
)

type _TextEdit = tuple[int, int, str]

_REF_INDEX_RE = re.compile(
    r"^(?:\[(?:(?:document|doc)[:\s]*)?(\d+)\]|<sup>(\d+)</sup>|(\d+))$",
    re.IGNORECASE,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()


def _build_citation_edits(
    answer: str, old_to_new: Mapping[int, int]
) -> tuple[str, tuple[_TextEdit, ...]]:
    edits: list[_TextEdit] = []
    parts: list[str] = []
    cursor = 0
    for match in _CITATION_OR_SUP_PATTERN.finditer(answer):
        repl = _replace_citation_cluster(match, old_to_new)
        start, end = match.start(), match.end()
        parts.append(answer[cursor:start])
        parts.append(repl)
        if repl != match.group(0):
            edits.append((start, end, repl))
        cursor = end
    parts.append(answer[cursor:])
    return "".join(parts), tuple(edits)


def _build_annotation_edits(text: str) -> tuple[str, tuple[_TextEdit, ...]]:
    edits: list[_TextEdit] = []
    parts: list[str] = []
    cursor = 0
    for match in _ANNOTATION_MARKER_PATTERN.finditer(text):
        start, end = match.start(), match.end()
        parts.append(text[cursor:start])
        edits.append((start, end, ""))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), tuple(edits)


def _map_bound(pos: int, edits: Sequence[_TextEdit], *, is_end: bool) -> int:
    delta = 0
    for es, ee, repl in edits:
        if ee <= pos:
            delta += len(repl) - (ee - es)
            continue
        if es < pos < ee:
            return es + delta + (len(repl) if is_end else 0)
        break
    return pos + delta


def _map_span_passes(
    span: tuple[int, int],
    passes: Sequence[Sequence[_TextEdit]],
) -> tuple[int, int]:
    start, end = span
    for edits in passes:
        if not edits:
            continue
        start = _map_bound(start, edits, is_end=False)
        end = _map_bound(end, edits, is_end=True)
    return start, end


def _trim_mapped_span(
    text: str, start: int, end: int
) -> tuple[int, int] | None:
    lo = max(0, min(start, len(text)))
    hi = max(lo, min(end, len(text)))
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi - 1].isspace():
        hi -= 1
    return (lo, hi) if lo < hi else None


def _remap_citation_ref(
    citation_ref: str, old_to_new: Mapping[int, int]
) -> str:
    match = _REF_INDEX_RE.fullmatch(citation_ref.strip())
    if match is None:
        return citation_ref
    raw_num = match.group(1) or match.group(2) or match.group(3)
    if raw_num is None:
        return citation_ref
    mapped = old_to_new.get(int(raw_num))
    return f"<sup>{mapped}</sup>" if mapped is not None else citation_ref


def _remap_context(
    raw_answer: str,
    formatted_answer: str,
    occ: ClaimOccurrence,
    passes: Sequence[Sequence[_TextEdit]],
    fallback_quote: str,
) -> str:
    if not occ.context:
        return fallback_quote
    hint = max(0, occ.start - len(occ.context))
    pos = raw_answer.find(occ.context, hint, occ.end + len(occ.context))
    if pos < 0:
        pos = raw_answer.find(occ.context)
    if pos < 0:
        return fallback_quote
    mapped = _map_span_passes((pos, pos + len(occ.context)), passes)
    trimmed = _trim_mapped_span(formatted_answer, mapped[0], mapped[1])
    if trimmed is None:
        return fallback_quote
    return formatted_answer[slice(trimmed[0], trimmed[1])]


def _remap_original_citations(
    citations: Sequence[OriginalCitationCheck],
    old_to_new: Mapping[int, int],
) -> tuple[OriginalCitationCheck, ...]:
    """Remap citation refs and collapse multi-chunk duplicates per paper."""
    deduped: list[OriginalCitationCheck] = []
    seen: set[tuple[str, str, str | None]] = set()
    for cit in citations:
        new_ref = _remap_citation_ref(cit.citation_ref, old_to_new)
        key = (new_ref, cit.doc_id, cit.version)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cit.model_copy(update={"citation_ref": new_ref}))
    return tuple(deduped)


def _remap_occurrence(
    occ: ClaimOccurrence,
    raw_answer: str,
    formatted_answer: str,
    passes: Sequence[Sequence[_TextEdit]],
    old_to_new: Mapping[int, int],
) -> ClaimOccurrence | None:
    mapped = _map_span_passes((occ.start, occ.end), passes)
    trimmed = _trim_mapped_span(formatted_answer, mapped[0], mapped[1])
    if trimmed is None:
        return None
    new_start, new_end = trimmed
    new_quote = formatted_answer[new_start:new_end]
    new_context = _remap_context(
        raw_answer, formatted_answer, occ, passes, new_quote
    )
    new_cits = _remap_original_citations(occ.original_citations, old_to_new)
    fields: dict[str, Any] = {
        "context": new_context,
        "original_citations": new_cits,
        "quote": new_quote,
        "start": new_start,
        "end": new_end,
    }
    return occ.model_copy(update=fields)


def _with_answer_sha(
    identity: AnswerIdentity, answer_sha256: str
) -> AnswerIdentity:
    if isinstance(identity, AnswerIdentityV2):
        return identity.model_copy(update={"answer_sha256": answer_sha256})
    return AnswerIdentityNonV2(
        kind="non_v2",
        answer_id=identity.answer_id,
        answer_sha256=answer_sha256,
    )


def _compute_cited_rewrites(
    raw_content: str,
    doc_list: Sequence[Mapping[str, Any]],
    *,
    omit_unmatched: bool | None = None,
) -> tuple[
    str, tuple[tuple[_TextEdit, ...], tuple[_TextEdit, ...]], dict[int, int]
]:
    if doc_list:
        _, _, old_to_new, _ = _select_cited_documents(
            raw_content, doc_list, omit_unmatched=omit_unmatched
        )
        rewritten, edits_1 = _build_citation_edits(raw_content, old_to_new)
    else:
        old_to_new = {}
        rewritten, edits_1 = raw_content, ()
    formatted_answer, edits_2 = _build_annotation_edits(rewritten)
    return formatted_answer, (edits_1, edits_2), old_to_new


def _remap_claims(
    claims: Sequence[ClaimInventoryItem],
    raw_content: str,
    formatted_answer: str,
    passes: Sequence[Sequence[_TextEdit]],
    old_to_new: Mapping[int, int],
) -> tuple[ClaimInventoryItem, ...] | None:
    new_claims: list[ClaimInventoryItem] = []
    for item in claims:
        remapped_occs: list[ClaimOccurrence] = []
        for occ in item.occurrences:
            remapped = _remap_occurrence(
                occ, raw_content, formatted_answer, passes, old_to_new
            )
            if remapped is None:
                return None
            remapped_occs.append(remapped)
        new_claims.append(
            item.model_copy(update={"occurrences": tuple(remapped_occs)})
        )
    return tuple(new_claims)


def _rebuild_run_with_bundle(
    run: VerificationRun,
    formatted_answer: str,
    new_claims: tuple[ClaimInventoryItem, ...],
    old_to_new: Mapping[int, int],
) -> VerificationRun:
    assert run.bundle is not None and run.answer is not None
    new_sha = _sha256_text(formatted_answer)
    new_identity = _with_answer_sha(run.bundle.answer_identity, new_sha)
    bundle_updates: dict[str, Any] = {
        "answer_identity": new_identity,
        "claim_inventory": new_claims,
    }
    next_meta = run.meta
    if run.answer.agent == "review" and run.verification_id is not None:
        fresh_ver_id = resolve_verification_id(
            None, "ver", avoid=run.verification_id
        )
        bundle_updates["verification_id"] = fresh_ver_id
        next_meta = replace(run.meta, verification_id=fresh_ver_id)
    rebound_bundle = run.bundle.model_copy(update=bundle_updates)
    try:
        validated_bundle = EvidenceBundle.model_validate(
            rebound_bundle.model_dump(mode="python")
        )
        validate_against_answer(validated_bundle, formatted_answer)
    except (ClaimEvidenceContractError, ValidationError):
        return run
    remapped_raw_map = tuple(
        dict.fromkeys(
            (_remap_citation_ref(ref, old_to_new), doc_id)
            for ref, doc_id in run.answer.raw_citation_map
        )
    )
    new_frozen = FrozenAnswer(
        answer_identity=new_identity,
        text=formatted_answer,
        answer_sha256=new_sha,
        agent=run.answer.agent,
        section_spans=(),
        raw_citation_map=remapped_raw_map,
    )
    outputs = run.outputs
    return replace(
        run,
        answer=new_frozen,
        outputs=replace(
            outputs,
            inventory=(
                replace(
                    outputs.inventory,
                    claims=validated_bundle.claim_inventory,
                )
                if outputs.inventory is not None
                else None
            ),
            checks=(
                replace(
                    outputs.checks,
                    claim_outcomes=validated_bundle.claim_inventory,
                )
                if outputs.checks is not None
                else None
            ),
            bundle=validated_bundle,
        ),
        meta=next_meta,
    )


def rebind_run_for_cited_payload(
    run: VerificationRun,
    raw_payload: Mapping[str, Any],
    *,
    omit_unmatched: bool | None = None,
) -> VerificationRun:
    """Remap ``run`` from raw ``[document:N]`` text to formatted ``<sup>``."""
    if run.bundle is None or run.answer is None:
        return run
    message = first_message(raw_payload)
    raw_content = message.get("content")
    if not isinstance(raw_content, str) or not raw_content:
        return run
    raw_sha = _sha256_text(raw_content)
    if (
        run.answer.answer_sha256 != raw_sha
        or run.bundle.answer_identity.answer_sha256 != raw_sha
    ):
        return run
    doc_list = tuple(mapping_sequence(message.get("doc_list")))
    formatted_answer, passes, old_to_new = _compute_cited_rewrites(
        raw_content, doc_list, omit_unmatched=omit_unmatched
    )
    if formatted_answer == raw_content:
        return run
    new_claims = _remap_claims(
        run.bundle.claim_inventory,
        raw_content,
        formatted_answer,
        passes,
        old_to_new,
    )
    if new_claims is None:
        return run
    return _rebuild_run_with_bundle(
        run, formatted_answer, new_claims, old_to_new
    )


def rebind_primary_run_for_cited_payload(
    raw_payload: Any,
    *,
    omit_unmatched: bool | None = None,
) -> None:
    """Rebind the latest recorded primary run in-place when cited-formatted."""
    if not isinstance(raw_payload, Mapping):
        return
    ctx = current_primary_verification()
    if ctx is None or not ctx.recorded_runs:
        return
    latest = ctx.recorded_runs[-1]
    rebound = rebind_run_for_cited_payload(
        latest, raw_payload, omit_unmatched=omit_unmatched
    )
    if rebound is not latest:
        ctx.recorded_runs[-1] = rebound


__all__ = [
    "rebind_primary_run_for_cited_payload",
    "rebind_run_for_cited_payload",
]

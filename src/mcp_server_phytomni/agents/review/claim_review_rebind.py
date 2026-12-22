# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure citation-renumbering equivalence and offset remapping for Review."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ...contracts.claim_evidence import (
    ClaimEvidenceContractError,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceBundle,
    OriginalCitationCheck,
    validate_against_answer,
)
from ..shared.claim_verification._service_support import (
    resolve_verification_id,
)
from ..shared.claim_verification.outcomes import assess_delivery
from ..shared.claim_verification.types import (
    Corpus,
    FrozenAnswer,
    VerificationRecordMeta,
    VerificationRun,
)
from .helpers import _normalize_citation_id

_CITATION_TOKEN_RE = re.compile(
    r"<sup>\[?\d+\]?</sup>"
    r"|\[document:\d+\]"
    r"|\[(?:add )?document [^\]]+\]"
    r"|\[[Ss]?\d+-\d{3}\]"
    r"|\[[sS]?\d{3}\]"
    r"|\[\d+\]",
    re.ASCII,
)
_SUP_NUM_RE = re.compile(r"^<sup>\[?(\d+)\]?</sup>$", re.ASCII)
_DOC_NUM_RE = re.compile(r"^\[document:(\d+)\]$", re.ASCII)

type _MaterialTarget = tuple[str, str | None]
type _TokenSpan = tuple[str, int, int]


@dataclass(frozen=True, slots=True)
class _RebindPlan:
    prev_spans: tuple[_TokenSpan, ...]
    curr_spans: tuple[_TokenSpan, ...]
    ref_map: dict[str, str]


def _scan_tokens(text: str) -> tuple[bytes, tuple[_TokenSpan, ...]]:
    pieces: list[str] = []
    spans: list[_TokenSpan] = []
    cursor = 0
    for match in _CITATION_TOKEN_RE.finditer(text):
        pieces.append(text[slice(cursor, match.start())])
        spans.append((match.group(0), match.start(), match.end()))
        cursor = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces).encode("utf-8", "strict"), tuple(spans)


def _lookup_aliases(token: str) -> tuple[str, ...]:
    candidates = [token]
    sup_match = _SUP_NUM_RE.fullmatch(token)
    if sup_match is not None:
        num = sup_match.group(1)
        candidates.extend((f"[{num}]", num))
        return tuple(candidates)
    doc_match = _DOC_NUM_RE.fullmatch(token)
    if doc_match is not None:
        num = doc_match.group(1)
        candidates.extend((f"document:{num}", f"[{num}]", num))
        return tuple(candidates)
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1].strip()
        if inner:
            candidates.append(inner)
            norm = _normalize_citation_id(inner)
            if norm != inner:
                candidates.extend((f"[{norm}]", norm))
    return tuple(dict.fromkeys(candidates))


def _build_ref_to_doc_map(
    raw_map: Sequence[tuple[str, str]],
) -> dict[str, str] | None:
    resolved: dict[str, str] = {}
    for ref, doc_id in raw_map:
        if not isinstance(ref, str) or not isinstance(doc_id, str):
            return None
        clean_ref, clean_doc = ref.strip(), doc_id.strip()
        if not clean_ref or not clean_doc:
            return None
        prior = resolved.get(clean_ref)
        if prior is not None and prior != clean_doc:
            return None
        resolved[clean_ref] = clean_doc
    return resolved


def _resolve_target_from_corpus(
    doc_id: str,
    corpus: Corpus | None,
) -> tuple[bool, _MaterialTarget]:
    if corpus is None:
        return True, (doc_id, None)
    matches = [rec for rec in corpus.records if rec.entry.doc_id == doc_id]
    if len(matches) == 1:
        return True, (doc_id, matches[0].entry.version)
    if len(matches) > 1:
        return False, (doc_id, None)
    mat_matches = [
        entry for entry in corpus.materials if entry.doc_id == doc_id
    ]
    if len(mat_matches) == 1:
        return True, (doc_id, mat_matches[0].version)
    return False, (doc_id, None)


def _resolve_token_target(
    token: str,
    ref_map: Mapping[str, str],
    corpus: Corpus | None,
    *,
    check_mappings: bool = True,
) -> tuple[bool, _MaterialTarget]:
    doc_id: str | None = None
    for alias in _lookup_aliases(token):
        hit = ref_map.get(alias)
        if hit is not None:
            if doc_id is not None and doc_id != hit:
                return False, ("", None)
            doc_id = hit
    if doc_id is None:
        return False, ("", None)
    if corpus is not None and check_mappings:
        for alias in _lookup_aliases(token):
            for mapping in corpus.citation_mappings:
                if mapping.citation_ref == alias:
                    if mapping.ambiguous:
                        return False, ("", None)
                    if mapping.doc_id != doc_id:
                        return False, ("", None)
    return _resolve_target_from_corpus(doc_id, corpus)


def _match_token_bijection(
    prev_spans: Sequence[_TokenSpan],
    curr_spans: Sequence[_TokenSpan],
    maps: tuple[Mapping[str, str], Mapping[str, str]],
    corpora: tuple[Corpus | None, Corpus | None],
) -> dict[str, str] | None:
    prev_corpus, current_corpus = corpora
    eff_curr = current_corpus if current_corpus is not None else prev_corpus
    fwd: dict[str, str] = {}
    rev: dict[str, str] = {}
    for (p_tok, _, _), (c_tok, _, _) in zip(prev_spans, curr_spans):
        p_ok, p_target = _resolve_token_target(
            p_tok, maps[0], prev_corpus, check_mappings=True
        )
        c_ok, c_target = _resolve_token_target(
            c_tok,
            maps[1],
            eff_curr,
            check_mappings=(current_corpus is not None),
        )
        if not p_ok or not c_ok or p_target != c_target:
            return None
        if fwd.get(p_tok, c_tok) != c_tok or rev.get(c_tok, p_tok) != p_tok:
            return None
        fwd[p_tok] = c_tok
        rev[c_tok] = p_tok
    return fwd


def _build_rebind_plan(
    previous: FrozenAnswer,
    current: FrozenAnswer,
    *,
    previous_corpus: Corpus | None = None,
    current_corpus: Corpus | None = None,
) -> _RebindPlan | None:
    if previous.agent != current.agent:
        return None
    prev_bytes, prev_spans = _scan_tokens(previous.text)
    curr_bytes, curr_spans = _scan_tokens(current.text)
    if prev_bytes != curr_bytes or len(prev_spans) != len(curr_spans):
        return None
    prev_map = _build_ref_to_doc_map(previous.raw_citation_map)
    curr_map = _build_ref_to_doc_map(current.raw_citation_map)
    if prev_map is None or curr_map is None:
        return None
    if not prev_spans:
        return _RebindPlan((), (), {}) if prev_map == curr_map else None
    fwd = _match_token_bijection(
        prev_spans,
        curr_spans,
        (prev_map, curr_map),
        (previous_corpus, current_corpus),
    )
    if fwd is None:
        return None
    return _RebindPlan(prev_spans, curr_spans, fwd)


def can_rebind(
    previous: FrozenAnswer,
    current: FrozenAnswer,
    *,
    previous_corpus: Corpus | None = None,
    current_corpus: Corpus | None = None,
) -> bool:
    """Return True only for byte-exact 1-to-1 citation renumbering.

    Stripping pure citation tokens must leave identical UTF-8 bytes, every
    citation occurrence must resolve unambiguously to the same
    ``(doc_id, version)`` material target, and distinct citation tokens
    must map bijectively between ``previous`` and ``current``.
    """
    return (
        _build_rebind_plan(
            previous,
            current,
            previous_corpus=previous_corpus,
            current_corpus=current_corpus,
        )
        is not None
    )


def _map_offset(
    pos: int,
    prev_spans: Sequence[_TokenSpan],
    curr_spans: Sequence[_TokenSpan],
    *,
    allow_interior: bool = False,
) -> int | None:
    delta = 0
    for (_, p_start, p_end), (_, c_start, c_end) in zip(
        prev_spans, curr_spans
    ):
        if pos < p_start:
            return pos + delta
        if pos == p_start:
            return c_start
        if pos == p_end:
            return c_end
        if p_start < pos < p_end:
            if not allow_interior:
                return None
            return c_start if (pos - p_start) <= (p_end - pos) else c_end
        delta += (c_end - c_start) - (p_end - p_start)
    return pos + delta


def _remap_ref(citation_ref: str, ref_map: Mapping[str, str]) -> str | None:
    for alias in _lookup_aliases(citation_ref):
        hit = ref_map.get(alias)
        if hit is not None:
            return hit
    return None


def _remap_context(
    occ: ClaimOccurrence,
    previous_text: str,
    current_text: str,
    plan: _RebindPlan,
    new_bounds: tuple[int, int],
) -> str:
    search_start = max(0, occ.start - len(occ.context))
    search_end = min(len(previous_text), occ.end + len(occ.context))
    ctx_pos = previous_text.find(occ.context, search_start, search_end)
    if ctx_pos < 0:
        return current_text[slice(new_bounds[0], new_bounds[1])]
    ctx_end = ctx_pos + len(occ.context)
    new_ctx_start = _map_offset(
        ctx_pos, plan.prev_spans, plan.curr_spans, allow_interior=True
    )
    new_ctx_end = _map_offset(
        ctx_end, plan.prev_spans, plan.curr_spans, allow_interior=True
    )
    if new_ctx_start is None or new_ctx_end is None:
        return current_text[slice(new_bounds[0], new_bounds[1])]
    return current_text[new_ctx_start:new_ctx_end]


def _remap_occurrence(
    occ: ClaimOccurrence,
    previous_text: str,
    current_text: str,
    plan: _RebindPlan,
) -> ClaimOccurrence | None:
    new_start = _map_offset(occ.start, plan.prev_spans, plan.curr_spans)
    new_end = _map_offset(occ.end, plan.prev_spans, plan.curr_spans)
    if new_start is None or new_end is None or new_end <= new_start:
        return None
    new_quote = current_text[new_start:new_end]
    new_ctx = _remap_context(
        occ, previous_text, current_text, plan, (new_start, new_end)
    )
    remapped_cits: list[OriginalCitationCheck] = []
    for cit in occ.original_citations:
        new_ref = _remap_ref(cit.citation_ref, plan.ref_map)
        if new_ref is None:
            return None
        remapped_cits.append(cit.model_copy(update={"citation_ref": new_ref}))
    return occ.model_copy(
        update={
            "start": new_start,
            "end": new_end,
            "quote": new_quote,
            "context": new_ctx,
            "original_citations": tuple(remapped_cits),
        }
    )


def _remap_bundle(
    bundle: EvidenceBundle,
    previous: FrozenAnswer,
    current: FrozenAnswer,
    plan: _RebindPlan,
    new_verification_id: str,
) -> EvidenceBundle | None:
    new_claims: list[ClaimInventoryItem] = []
    for item in bundle.claim_inventory:
        new_occs: list[ClaimOccurrence] = []
        for occ in item.occurrences:
            remapped = _remap_occurrence(
                occ, previous.text, current.text, plan
            )
            if remapped is None:
                return None
            new_occs.append(remapped)
        new_claims.append(
            item.model_copy(update={"occurrences": tuple(new_occs)})
        )
    try:
        rebound = bundle.model_copy(
            update={
                "answer_identity": current.answer_identity,
                "verification_id": new_verification_id,
                "record_kind": "recheck",
                "parent_verification_id": bundle.verification_id,
                "claim_inventory": tuple(new_claims),
            }
        )
        validate_against_answer(rebound, current.text)
    except ClaimEvidenceContractError:
        return None
    return rebound


def _remap_section_spans(
    section_spans: Sequence[tuple[str, int, int]],
    plan: _RebindPlan,
) -> tuple[tuple[str, int, int], ...] | None:
    new_spans: list[tuple[str, int, int]] = []
    for sec_id, start, end in section_spans:
        mapped_s = _map_offset(start, plan.prev_spans, plan.curr_spans)
        mapped_e = _map_offset(end, plan.prev_spans, plan.curr_spans)
        if mapped_s is None or mapped_e is None or mapped_e < mapped_s:
            return None
        new_spans.append((sec_id, mapped_s, mapped_e))
    return tuple(new_spans)


def _assemble_rebound_run(
    run: VerificationRun,
    rebound_answer: FrozenAnswer,
    rebound_bundle: EvidenceBundle,
    new_ver_id: str,
    human_approved: bool | None,
) -> VerificationRun:
    rebound_inv = (
        replace(run.inventory, claims=rebound_bundle.claim_inventory)
        if run.inventory is not None
        else None
    )
    rebound_checks = (
        replace(run.checks, claim_outcomes=rebound_bundle.claim_inventory)
        if run.checks is not None
        else None
    )
    draft = VerificationRun(
        plan=run.plan,
        answer=rebound_answer,
        outputs=replace(
            run.outputs,
            inventory=rebound_inv,
            checks=rebound_checks,
            bundle=rebound_bundle,
        ),
        meta=VerificationRecordMeta(
            verification_id=new_ver_id,
            record_kind="recheck",
            parent_verification_id=run.verification_id,
        ),
    )
    approved_flag = (
        run.delivery.human_approved
        if human_approved is None and run.delivery is not None
        else bool(human_approved)
    )
    retrievable = (
        run.delivery.delivery_state != "unavailable"
        if run.delivery is not None
        else True
    )
    delivery = assess_delivery(
        run.plan, draft, retrievable, human_approved=approved_flag
    )
    return replace(draft, outputs=replace(draft.outputs, delivery=delivery))


def rebind_verification_run(
    run: VerificationRun,
    current: FrozenAnswer,
    *,
    current_corpus: Corpus | None = None,
    human_approved: bool | None = None,
) -> VerificationRun | None:
    """Re-map offsets for a pure citation renumbering without re-verifying.

    Returns ``None`` whenever rebinding preconditions or post-remap
    ``validate_against_answer`` checks fail.
    """
    if run.answer is None or run.bundle is None or run.verification_id is None:
        return None
    plan = _build_rebind_plan(
        run.answer,
        current,
        previous_corpus=run.corpus,
        current_corpus=current_corpus,
    )
    if plan is None:
        return None
    new_ver_id = resolve_verification_id(
        None, "ver", avoid=run.verification_id
    )
    rebound_bundle = _remap_bundle(
        run.bundle, run.answer, current, plan, new_ver_id
    )
    new_spans = _remap_section_spans(run.answer.section_spans, plan)
    if rebound_bundle is None or new_spans is None:
        return None
    target_run = (
        replace(run, outputs=replace(run.outputs, corpus=current_corpus))
        if current_corpus is not None
        else run
    )
    return _assemble_rebound_run(
        target_run,
        replace(current, section_spans=new_spans),
        rebound_bundle,
        new_ver_id,
        human_approved,
    )


__all__ = ["can_rebind", "rebind_verification_run"]

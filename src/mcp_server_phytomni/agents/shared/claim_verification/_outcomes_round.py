# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Round alignment, citation dedup, and §6.1 supplement pairing helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from ....contracts.claim_evidence import (
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    OriginalCitationCheck,
)
from .types import (
    CheckResult,
    Inventory,
    MetricRatioStatus,
    SupplementPairingMetrics,
)

MISSED_TASK_STATES: Final[frozenset[str]] = frozenset(
    {"cancelled", "unexecuted"}
)
_FAILED_TASK_STATES: Final[frozenset[str]] = frozenset(
    {"timed_out", "transient_failure", "invalid_response"}
)

type _CitKey = tuple[str, str, str, str | None]
type _CitState = tuple[str, str | None, str | None]


@dataclass(frozen=True, slots=True)
class AlignedRound:
    """Validated inventory, effective claim outcomes, rows, and task flags."""

    inventory: Inventory
    claims: tuple[ClaimInventoryItem, ...]
    by_id: dict[str, ClaimInventoryItem]
    selected: dict[str, tuple[ClaimOccurrence, ...]]
    rows_by_claim: dict[str, tuple[ClaimEvidenceRow, ...]]
    task_flags: dict[str, tuple[bool, bool]]


@dataclass(slots=True)
class CitationTally:
    """Deduplicated original-citation counters across selected occurrences."""

    denominator: int = 0
    supported: int = 0
    contradicted: int = 0
    inaccessible: int = 0
    unverified: int = 0
    uncited_claims: int = 0
    unverified_claim_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _PairingContext:
    parent: AlignedRound
    supp: AlignedRound
    parent_unverified: frozenset[str]
    supp_unverified: frozenset[str]
    shas: tuple[str | None, str | None]
    binding_counts: Counter[str]


def compute_ratio(
    numerator: int, denominator: int, *, inventory_complete: bool
) -> tuple[float | None, MetricRatioStatus]:
    """Compute a guarded ratio, withholding partial or zero denominators."""
    if not inventory_complete:
        return None, "withheld_incomplete_inventory"
    if denominator == 0:
        return None, "not_applicable"
    return numerator / denominator, "applicable"


def _selected_occurrences(
    claim: ClaimInventoryItem, selected_set: frozenset[str]
) -> tuple[ClaimOccurrence, ...]:
    selected = (
        tuple(o for o in claim.occurrences if o.occurrence_id in selected_set)
        if selected_set
        else claim.occurrences
    )
    if selected_set and not selected:
        raise ValueError(
            f"in_scope claim {claim.claim_id} has no selected occurrences"
        )
    return selected


def _index_rows(
    checks: CheckResult, by_id: Mapping[str, ClaimInventoryItem]
) -> dict[str, tuple[ClaimEvidenceRow, ...]]:
    grouped: dict[str, list[ClaimEvidenceRow]] = {}
    seen_keys: set[tuple[str, str | None, str | None, str | None]] = set()
    seen_rels: dict[str, set[str]] = {}
    for row in checks.evidence_rows:
        claim = by_id.get(row.claim_id)
        if claim is None:
            raise ValueError(
                f"evidence row references unknown claim_id {row.claim_id}"
            )
        row_key = (row.claim_id, row.doc_id, row.version, row.locator)
        if row_key in seen_keys:
            raise ValueError(f"duplicate evidence row key for {row.claim_id}")
        seen_keys.add(row_key)
        rels = seen_rels.setdefault(row.claim_id, set())
        if (row.relation == "unsupported" and rels) or (
            row.relation != "unsupported" and "unsupported" in rels
        ):
            raise ValueError(
                f"unsupported row conflicts with other rows for {row.claim_id}"
            )
        rels.add(row.relation)
        known_occs = {occ.occurrence_id for occ in claim.occurrences}
        for assoc in row.associations:
            if (
                assoc.occurrence_id is not None
                and assoc.occurrence_id not in known_occs
            ):
                raise ValueError(
                    "evidence association references unknown occurrence_id "
                    f"{assoc.occurrence_id}"
                )
        grouped.setdefault(row.claim_id, []).append(row)
    return {cid: tuple(rows) for cid, rows in grouped.items()}


def _index_task_flags(checks: CheckResult) -> dict[str, tuple[bool, bool]]:
    flags: dict[str, list[bool]] = {}
    for record in checks.accounting.task_records:
        entry = flags.setdefault(record.claim_id, [False, False])
        if record.state in MISSED_TASK_STATES:
            entry[0] = True
        elif record.state in _FAILED_TASK_STATES:
            entry[1] = True
    return {cid: (pair[0], pair[1]) for cid, pair in flags.items()}


def align_round(inventory: Inventory, checks: CheckResult) -> AlignedRound:
    """Validate and align ``inventory`` claims with ``checks`` outcomes."""
    inv_ids: set[str] = set()
    for claim in inventory.claims:
        if claim.claim_id in inv_ids:
            raise ValueError(
                f"duplicate claim_id in inventory: {claim.claim_id}"
            )
        inv_ids.add(claim.claim_id)
    outcomes_by_id: dict[str, ClaimInventoryItem] = {}
    for outcome in checks.claim_outcomes:
        if outcome.claim_id in outcomes_by_id:
            raise ValueError(
                f"duplicate claim_id in claim_outcomes: {outcome.claim_id}"
            )
        if outcome.claim_id not in inv_ids:
            raise ValueError(
                "claim_outcomes references unknown claim_id "
                f"{outcome.claim_id}"
            )
        outcomes_by_id[outcome.claim_id] = outcome
    effective = tuple(
        outcomes_by_id.get(claim.claim_id, claim) for claim in inventory.claims
    )
    by_id = {claim.claim_id: claim for claim in effective}
    selected_set = frozenset(inventory.selected_occurrence_ids)
    selected = {
        claim.claim_id: _selected_occurrences(claim, selected_set)
        for claim in effective
        if claim.in_target_scope
    }
    return AlignedRound(
        inventory=inventory,
        claims=effective,
        by_id=by_id,
        selected=selected,
        rows_by_claim=_index_rows(checks, by_id),
        task_flags=_index_task_flags(checks),
    )


def _record_citation(
    claim_id: str,
    occ_id: str,
    cit: OriginalCitationCheck,
    seen: dict[_CitKey, _CitState],
    tally: CitationTally,
) -> bool:
    key = (occ_id, cit.citation_ref, cit.doc_id, cit.version)
    state = (cit.accessibility, cit.relation, cit.inaccessible_reason)
    if key in seen:
        if seen[key] != state:
            raise ValueError(
                f"conflicting duplicate original citation for {occ_id} "
                f"{cit.citation_ref}"
            )
        return False
    seen[key] = state
    tally.denominator += 1
    if cit.accessibility == "accessible":
        if cit.relation == "supports":
            tally.supported += 1
        elif cit.relation == "contradicts":
            tally.contradicted += 1
        return True
    tally.unverified += 1
    tally.unverified_claim_ids.add(claim_id)
    if cit.accessibility == "inaccessible":
        tally.inaccessible += 1
    return True


def collect_citations(aligned: AlignedRound) -> CitationTally:
    """Count deduplicated selected occurrence x original citation entries."""
    tally = CitationTally()
    seen: dict[_CitKey, _CitState] = {}
    for claim in aligned.claims:
        if not claim.in_target_scope:
            continue
        found = False
        for occ in aligned.selected[claim.claim_id]:
            for cit in occ.original_citations:
                if _record_citation(
                    claim.claim_id, occ.occurrence_id, cit, seen, tally
                ):
                    found = True
        if not found:
            tally.uncited_claims += 1
    return tally


def _occurrence_signatures(
    occs: Sequence[ClaimOccurrence],
) -> tuple[tuple[int, int, str | None, str], ...]:
    return tuple(
        sorted((occ.start, occ.end, occ.section_id, occ.quote) for occ in occs)
    )


def _is_decidable(
    claim: ClaimInventoryItem,
    aligned: AlignedRound,
    unverified_claims: frozenset[str],
) -> bool:
    if claim.check_status != "complete" or claim.incomplete_reason is not None:
        return False
    if claim.claim_id in unverified_claims:
        return False
    missed, failed = aligned.task_flags.get(claim.claim_id, (False, False))
    return not (missed or failed) and bool(
        aligned.rows_by_claim.get(claim.claim_id)
    )


def _resolve_bound_parent(
    s_claim: ClaimInventoryItem, ctx: _PairingContext
) -> tuple[ClaimInventoryItem | None, str | None]:
    binding = s_claim.parent_binding
    parent_sha, supp_sha = ctx.shas
    if binding is None:
        return None, "missing_parent_binding"
    if parent_sha is None or supp_sha is None:
        return None, "missing_answer_sha256"
    if parent_sha != supp_sha or binding.answer_sha256 != parent_sha:
        return None, "answer_sha256_mismatch"
    if ctx.binding_counts[binding.parent_claim_id] > 1:
        return None, "split_or_merged_parent"
    p_claim = ctx.parent.by_id.get(binding.parent_claim_id)
    if p_claim is None or not p_claim.in_target_scope:
        return None, "unknown_parent_claim"
    return p_claim, None


def check_binding_drift(
    s_claim: ClaimInventoryItem,
    p_claim: ClaimInventoryItem,
    p_occs: Sequence[ClaimOccurrence],
    s_occs: Sequence[ClaimOccurrence],
) -> str | None:
    """Return the first drift reason between bound parent and supplement."""
    binding = s_claim.parent_binding
    assert binding is not None
    p_occ_ids = frozenset(occ.occurrence_id for occ in p_occs)
    checks = (
        (
            frozenset(binding.selected_occurrence_ids) != p_occ_ids,
            "occurrence_scope_drift",
        ),
        (
            tuple(sorted(s_claim.qualifiers))
            != tuple(sorted(p_claim.qualifiers)),
            "qualifier_drift",
        ),
        (s_claim.text != p_claim.text, "claim_text_mismatch"),
        (
            _occurrence_signatures(s_occs) != _occurrence_signatures(p_occs),
            "occurrence_span_mismatch",
        ),
    )
    return next((reason for failed, reason in checks if failed), None)


def _binding_drift_reason(
    s_claim: ClaimInventoryItem,
    p_claim: ClaimInventoryItem,
    ctx: _PairingContext,
) -> str | None:
    return check_binding_drift(
        s_claim,
        p_claim,
        ctx.parent.selected[p_claim.claim_id],
        ctx.supp.selected[s_claim.claim_id],
    )


def _pair_one_claim(
    s_claim: ClaimInventoryItem, ctx: _PairingContext
) -> tuple[str | None, str | None, bool]:
    p_claim, reason = _resolve_bound_parent(s_claim, ctx)
    if p_claim is None:
        return None, reason or "unpaired", False
    drift = _binding_drift_reason(s_claim, p_claim, ctx)
    if drift is not None:
        return None, drift, False
    if not _is_decidable(p_claim, ctx.parent, ctx.parent_unverified):
        return None, "parent_not_decidable", False
    if not _is_decidable(s_claim, ctx.supp, ctx.supp_unverified):
        return None, "supplement_not_decidable", False
    p_sup = any(
        row.relation == "supports"
        for row in ctx.parent.rows_by_claim.get(p_claim.claim_id, ())
    )
    s_sup = any(
        row.relation == "supports"
        for row in ctx.supp.rows_by_claim.get(s_claim.claim_id, ())
    )
    return p_claim.claim_id, None, s_sup and not p_sup


def _build_pairing_result(
    paired_ids: list[str],
    unpaired: list[tuple[str, str]],
    new_support: int,
    both_complete: bool,
) -> SupplementPairingMetrics:
    den = len(paired_ids)
    ratio, r_status = compute_ratio(
        new_support, den, inventory_complete=both_complete
    )
    unpaired_sorted = sorted(unpaired)
    return SupplementPairingMetrics(
        paired_common_denominator=den,
        paired_new_support_numerator=new_support,
        paired_new_support_ratio=ratio,
        paired_new_support_status=r_status,
        paired_claims=tuple(sorted(paired_ids)),
        unpaired_supplement_claims=tuple(cid for cid, _ in unpaired_sorted),
        unpaired_reasons=tuple(unpaired_sorted),
    )


def compute_pairing(
    supp: AlignedRound,
    supp_unverified: frozenset[str],
    parent_pair: tuple[Inventory, CheckResult],
    shas: tuple[str | None, str | None],
) -> SupplementPairingMetrics:
    """Pair supplement claims 1-to-1 with parent claims over decidable set."""
    parent = align_round(parent_pair[0], parent_pair[1])
    supp_targets = [c for c in supp.claims if c.in_target_scope]
    ctx = _PairingContext(
        parent=parent,
        supp=supp,
        parent_unverified=frozenset(
            collect_citations(parent).unverified_claim_ids
        ),
        supp_unverified=supp_unverified,
        shas=shas,
        binding_counts=Counter(
            c.parent_binding.parent_claim_id
            for c in supp_targets
            if c.parent_binding is not None
        ),
    )
    paired_ids: list[str] = []
    unpaired: list[tuple[str, str]] = []
    new_support = 0
    for s_claim in supp_targets:
        parent_id, reason, is_new = _pair_one_claim(s_claim, ctx)
        if parent_id is None:
            unpaired.append((s_claim.claim_id, reason or "unpaired"))
            continue
        paired_ids.append(parent_id)
        new_support += int(is_new)
    return _build_pairing_result(
        paired_ids,
        unpaired,
        new_support,
        (
            parent.inventory.inventory_status == "complete"
            and supp.inventory.inventory_status == "complete"
        ),
    )

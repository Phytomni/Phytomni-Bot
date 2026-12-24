# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Method validation, live auth, material checks, and late selection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ._continuation_models import (
    OPTION_KIND_SELECT_LATE_SOURCE,
    OPTION_KIND_SELECT_PUBLISHED,
    Decision,
    MaterialIssue,
    MaterialRef,
    MaterialStatus,
    MethodBaseline,
    MethodCheckResult,
    MigrationCandidate,
    PendingContinuation,
    PendingOption,
    is_pinned_version,
    material_key,
    normalize_material_digest,
)
from ._qualification_checks import normalize_bare_digest
from ._references_sql import fetch_artifact_row
from ._selection_models import SelectionError, UserChoiceDecision
from ._selection_sql import fetch_selection
from .exit_obligations import table_exists
from .incidents import get_child_violation_state, is_artifact_frozen
from .records import Tx
from .selection import confirm_user_choice

__all__ = [
    "LateSelectionOutcome",
    "MaterialCheckOutcome",
    "check_actor_and_auth",
    "check_bound_materials",
    "check_method_confirmation_gate",
    "evaluate_late_source_selection",
    "validate_method_rerun_or_migration",
]

_BREACH_CLASSES = frozenset({"suspected_breach", "confirmed_breach"})


class MaterialCheckOutcome(NamedTuple):
    """Per-material verification summary preserving unaffected choices."""

    affected: tuple[MaterialIssue, ...]
    unaffected: tuple[str, ...]
    reasons: tuple[str, ...]


class LateSelectionOutcome(NamedTuple):
    """Result of evaluating a pre-cutoff or post-cutoff source selection."""

    allowed: bool
    selection_status: str | None
    usable_as_input: bool
    rejection_reasons: tuple[str, ...]


def _canonical_params_digest(params: Mapping[str, Any]) -> str:
    return canonical_sha256(dict(params))


def _baseline_digest(baseline: MethodBaseline) -> str:
    return canonical_sha256(
        {
            "method_id": baseline.method_id,
            "method_version": baseline.method_version,
            "primary_parameters": dict(baseline.primary_parameters),
            "metrics": sorted(set(baseline.metrics)),
            "assumptions": sorted(set(baseline.assumptions)),
            "input_schema": dict(baseline.input_schema),
            "data_provenance_digests": list(baseline.data_provenance_digests),
            "evidence_complete": baseline.evidence_complete,
        }
    )


def _check_baseline_evidence(
    baseline: MethodBaseline, candidate: MigrationCandidate
) -> list[str]:
    reasons: list[str] = []
    if not baseline.method_id or not baseline.method_id.strip():
        reasons.append("incomplete_method_evidence")
    if not is_pinned_version(baseline.method_version):
        reasons.append("unpinned_method_version")
    if not is_pinned_version(candidate.method_version):
        reasons.append("unpinned_method_version")
    if not baseline.evidence_complete or not baseline.data_provenance_digests:
        reasons.append("incomplete_method_evidence")
    if not baseline.primary_parameters and candidate.mode == "rerun":
        reasons.append("incomplete_method_evidence")
    return list(dict.fromkeys(reasons))


def _detect_substantive_changes(
    baseline: MethodBaseline, candidate: MigrationCandidate
) -> list[str]:
    changes: list[str] = []
    if (
        baseline.method_id != candidate.method_id
        or baseline.method_version != candidate.method_version
    ):
        changes.append("method_changed")
    if _canonical_params_digest(
        baseline.primary_parameters
    ) != _canonical_params_digest(candidate.primary_parameters):
        changes.append("primary_parameters_changed")
    if set(baseline.metrics) != set(candidate.metrics):
        changes.append("metrics_changed")
    if set(baseline.assumptions) != set(candidate.assumptions):
        changes.append("assumptions_changed")
    return changes


def _detect_adaptations(
    baseline: MethodBaseline, candidate: MigrationCandidate
) -> tuple[list[str], list[str]]:
    adaptations: list[str] = []
    issues: list[str] = []
    mapping = dict(candidate.column_mapping or {})
    if candidate.format_adaptation:
        adaptations.append(f"format:{candidate.format_adaptation}")
    if mapping:
        adaptations.append("column_mapping")
    if dict(baseline.input_schema) != dict(candidate.input_schema):
        covered_baseline: set[str] = set()
        for dst, src in mapping.items():
            if (
                src not in baseline.input_schema
                or dst not in candidate.input_schema
            ):
                issues.append("input_schema_incompatible")
                continue
            if baseline.input_schema[src] != candidate.input_schema[dst]:
                issues.append("input_schema_incompatible")
                continue
            covered_baseline.add(src)
        unmapped = set(baseline.input_schema) - covered_baseline
        for col in unmapped:
            if (
                col not in candidate.input_schema
                or candidate.input_schema[col] != baseline.input_schema[col]
            ):
                issues.append("input_schema_incompatible")
        if not issues and "column_mapping" not in adaptations:
            adaptations.append("schema_compatible")
    return adaptations, list(dict.fromkeys(issues))


def validate_method_rerun_or_migration(
    baseline: MethodBaseline, candidate: MigrationCandidate
) -> MethodCheckResult:
    """Validate rerun evidence or migration compatibility (D58, D59)."""
    ev_reasons = _check_baseline_evidence(baseline, candidate)
    sub_changes = _detect_substantive_changes(baseline, candidate)
    adaptations, schema_issues = _detect_adaptations(baseline, candidate)
    base_digest = _baseline_digest(baseline)
    new_data = (
        normalize_material_digest(candidate.new_data_digest)
        if candidate.new_data_digest is not None
        else None
    )
    ev_ok = not ev_reasons
    warnings: list[str] = []
    if not ev_ok:
        warnings.append("incomplete_evidence_reproduction_not_promised")
    warnings.append("full_environment_reproduction_not_promised")
    reasons = tuple(dict.fromkeys([*ev_reasons, *sub_changes, *schema_issues]))
    if sub_changes or schema_issues:
        classification = "substantive_change"
        auto_adapt = False
        needs_confirm = True
    elif not ev_ok:
        classification = "incomplete_evidence"
        auto_adapt = False
        needs_confirm = True
    elif adaptations or candidate.mode == "migrate":
        classification = "non_substantive_adaptation"
        auto_adapt = True
        needs_confirm = False
    else:
        classification = "exact_rerun"
        auto_adapt = True
        needs_confirm = False
    return MethodCheckResult(
        mode=candidate.mode,
        classification=classification,
        method_evidence_sufficient=ev_ok,
        reproducibility_promised=False,
        full_env_reproducible=False,
        auto_adapt_permitted=auto_adapt,
        requires_confirmation=needs_confirm,
        substantive_changes=tuple(sub_changes + schema_issues),
        non_substantive_adaptations=tuple(adaptations),
        reason_codes=reasons,
        warnings=tuple(warnings),
        new_data_digest=new_data,
        baseline_digest=base_digest,
    )


def _live_parent_auth_and_cancel(
    tx: Tx, owner_id: str, parent_id: str
) -> tuple[int | None, str | None]:
    if not table_exists(tx.conn, "ge_parent_publications"):
        return None, None
    rows = tx.conn.execute(
        "SELECT auth_generation, cancel_state "
        "FROM ge_parent_publications "
        "WHERE owner_id = ? AND parent_id = ?",
        (owner_id, parent_id),
    ).fetchall()
    if not rows:
        return None, None
    max_gen = max(int(str(row[0])) for row in rows)
    states = {str(row[1]) for row in rows if row[1] is not None}
    for state in ("confirmed", "conflict", "pending"):
        if state in states:
            return max_gen, state
    return max_gen, "none"


def check_actor_and_auth(
    tx: Tx, pending: PendingContinuation, decision: Decision
) -> tuple[str, ...]:
    """Re-verify owner authorization, revocation, generation, and cancel."""
    reasons: list[str] = []
    if decision.actor_id != pending.owner_id or not decision.actor_authorized:
        return ("unauthorized_actor",)
    if decision.auth_revoked:
        reasons.append("authorization_revoked")
    if (
        decision.expected_auth_generation is not None
        and decision.expected_auth_generation != pending.auth_generation
    ):
        reasons.append("auth_generation_mismatch")
    if (
        decision.current_auth_generation is not None
        and decision.current_auth_generation != pending.auth_generation
    ):
        reasons.append("auth_generation_mismatch")
    live_gen, cancel_state = _live_parent_auth_and_cancel(
        tx, pending.owner_id, pending.parent_id
    )
    if live_gen is not None and live_gen != pending.auth_generation:
        reasons.append("auth_generation_mismatch")
    if cancel_state == "confirmed":
        reasons.append("parent_cancelled")
    elif cancel_state in {"pending", "conflict"}:
        reasons.append("parent_cancel_unresolved")
    return tuple(dict.fromkeys(reasons))


def check_method_confirmation_gate(
    pending: PendingContinuation, decision: Decision
) -> tuple[MethodCheckResult | None, tuple[str, ...]]:
    """Enforce confirmation over substantive changes and drift."""
    effective = pending.method_check
    if decision.method_candidate is not None:
        if decision.method_baseline is not None:
            effective = validate_method_rerun_or_migration(
                decision.method_baseline, decision.method_candidate
            )
        else:
            return effective, ("missing_method_baseline",)
    if effective is None:
        return None, ()
    reasons: list[str] = []
    if effective.substantive_changes:
        if decision.acknowledge_substantive_change is False:
            reasons.append("substantive_change_unconfirmed")
        elif (
            pending.method_check is not None
            and set(effective.substantive_changes)
            - set(pending.method_check.substantive_changes)
            and decision.acknowledge_substantive_change is not True
        ):
            reasons.append("substantive_change_drift")
    if (
        not effective.method_evidence_sufficient
        and decision.acknowledge_incomplete_evidence is False
    ):
        reasons.append("incomplete_evidence_unconfirmed")
    return effective, tuple(dict.fromkeys(reasons))


def _check_invalidation(tx: Tx, owner_id: str, mat: MaterialRef) -> str | None:
    if not table_exists(tx.conn, "ge_reuse_invalidations"):
        return None
    mkey = material_key(mat)
    row = tx.conn.execute(
        "SELECT reason FROM ge_reuse_invalidations "
        "WHERE target_id IN (?, ?) AND owner_id IN (?, '*') LIMIT 1",
        (mat.artifact_id, mkey, owner_id),
    ).fetchone()
    return "material_invalidated" if row is not None else None


def _check_material_db(
    tx: Tx, pending: PendingContinuation, mat: MaterialRef
) -> str | None:
    if table_exists(tx.conn, "ge_artifact_versions"):
        row = fetch_artifact_row(
            tx.conn, mat.artifact_id, mat.logical_version, mat.file_version
        )
        checks: tuple[tuple[bool, str], ...] = (
            (row is None, "material_missing"),
            (
                row is not None and row.deleted_at is not None,
                "material_deleted",
            ),
            (row is not None and not row.available, "material_unavailable"),
            (row is not None and row.contaminated, "material_contaminated"),
            (
                row is not None
                and normalize_bare_digest(row.content_digest)
                != mat.content_digest,
                "material_version_changed",
            ),
        )
        hit = next((code for bad, code in checks if bad), None)
        if hit is not None:
            return hit
    if table_exists(tx.conn, "ge_containment_holds") and is_artifact_frozen(
        tx,
        artifact_id=mat.artifact_id,
        content_digest=mat.content_digest,
        owner_id=pending.owner_id,
        child_id=pending.child_id,
        is_historical=True,
    ):
        return "material_frozen_by_hold"
    if pending.child_id is not None and table_exists(
        tx.conn, "ge_child_violation_state"
    ):
        st = get_child_violation_state(
            tx, pending.owner_id, pending.parent_id, pending.child_id
        )
        if st.classification in _BREACH_CLASSES:
            return "containment_breach_active"
    return _check_invalidation(tx, pending.owner_id, mat)


def _check_material_override(
    mat: MaterialRef, override: MaterialStatus | None
) -> str | None:
    if override is None:
        return None
    digest_drift = (
        override.content_digest is not None
        and normalize_material_digest(override.content_digest)
        != mat.content_digest
    )
    checks: tuple[tuple[bool, str], ...] = (
        (override.deleted, override.reason or "material_deleted"),
        (not override.available, override.reason or "material_unavailable"),
        (override.contaminated, override.reason or "material_contaminated"),
        (override.frozen, override.reason or "material_frozen_by_hold"),
        (override.invalidated, override.reason or "material_invalidated"),
        (digest_drift, override.reason or "material_version_changed"),
    )
    return next((code for bad, code in checks if bad), None)


def check_bound_materials(
    tx: Tx, pending: PendingContinuation, decision: Decision
) -> MaterialCheckOutcome:
    """Verify every bound material version without touching unaffected ones."""
    affected: list[MaterialIssue] = []
    unaffected: list[str] = []
    reasons: list[str] = []
    overrides = decision.material_statuses or {}
    for mat in pending.materials:
        mkey = material_key(mat)
        reason = _check_material_db(tx, pending, mat)
        if reason is None:
            override = overrides.get(mkey) or overrides.get(mat.artifact_id)
            reason = _check_material_override(mat, override)
        if reason is not None:
            affected.append(
                MaterialIssue(
                    artifact_id=mat.artifact_id,
                    logical_version=mat.logical_version,
                    file_version=mat.file_version,
                    material_key=mkey,
                    reason=reason,
                )
            )
            reasons.append(reason)
        else:
            unaffected.append(mkey)
    if (
        decision.expected_evidence_generation is not None
        and decision.expected_evidence_generation
        != pending.evidence_generation
    ):
        reasons.append("evidence_generation_mismatch")
    return MaterialCheckOutcome(
        affected=tuple(affected),
        unaffected=tuple(unaffected),
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _authoritative_cutoff(tx: Tx, pending: PendingContinuation) -> int | None:
    cutoffs: list[int] = []
    if pending.late_delivery_cutoff_utc is not None:
        cutoffs.append(pending.late_delivery_cutoff_utc)
    if pending.child_id is not None and table_exists(
        tx.conn, "ge_source_selections"
    ):
        stored = fetch_selection(
            tx.conn, pending.owner_id, pending.parent_id, pending.child_id
        )
        if stored is not None:
            cutoffs.append(stored.choice.late_delivery_cutoff)
    if table_exists(tx.conn, "ge_late_delivery_budgets"):
        row = tx.conn.execute(
            "SELECT MIN(cutoff_utc) FROM ge_late_delivery_budgets "
            "WHERE owner_id = ? AND parent_id = ?",
            (pending.owner_id, pending.parent_id),
        ).fetchone()
        if row is not None and row[0] is not None:
            cutoffs.append(int(str(row[0])))
    return min(cutoffs) if cutoffs else None


def _is_group_published(
    tx: Tx,
    owner_id: str,
    group_id: str | None,
    cutoff: int | None,
    fallback: bool | None,
) -> bool:
    if group_id is not None and table_exists(tx.conn, "ge_publication_refs"):
        row = tx.conn.execute(
            "SELECT visibility, downloadable, staged_only "
            "FROM ge_publication_refs "
            "WHERE owner_id = ? AND group_id = ? "
            "ORDER BY updated_at DESC, group_revision DESC LIMIT 1",
            (owner_id, group_id),
        ).fetchone()
        if row is not None:
            return (
                str(row[0]) == "visible"
                and int(str(row[1])) == 1
                and int(str(row[2])) == 0
            )
    if group_id is not None and table_exists(
        tx.conn, "ge_late_delivery_deliveries"
    ):
        row = tx.conn.execute(
            "SELECT effective_at FROM ge_late_delivery_deliveries "
            "WHERE owner_id = ? AND group_id = ? "
            "ORDER BY effective_at DESC LIMIT 1",
            (owner_id, group_id),
        ).fetchone()
        if row is not None and row[0] is not None:
            return cutoff is None or int(str(row[0])) < cutoff
    return bool(fallback)


def _eval_published_option(
    tx: Tx,
    pending: PendingContinuation,
    option: PendingOption,
    decision: Decision,
) -> LateSelectionOutcome:
    group_id = decision.candidate_group_id or option.target_ref
    cutoff = _authoritative_cutoff(tx, pending)
    fallback = (
        True
        if decision.candidate_published is None
        else decision.candidate_published
    )
    if not _is_group_published(
        tx, pending.owner_id, group_id, cutoff, fallback
    ):
        return LateSelectionOutcome(
            False, None, False, ("published_version_not_visible",)
        )
    return LateSelectionOutcome(True, "published_version_selected", True, ())


def _eval_pre_cutoff_selection(
    tx: Tx,
    pending: PendingContinuation,
    option: PendingOption,
    decision: Decision,
    now: int,
) -> LateSelectionOutcome:
    can_lock = (
        pending.child_id is not None
        and pending.manifest_digest is not None
        and option.target_ref is not None
        and table_exists(tx.conn, "ge_source_selections")
    )
    if not can_lock:
        return LateSelectionOutcome(True, "selected_pre_cutoff", False, ())
    assert pending.child_id is not None
    assert pending.manifest_digest is not None
    assert option.target_ref is not None
    stored = fetch_selection(
        tx.conn, pending.owner_id, pending.parent_id, pending.child_id
    )
    if stored is None:
        return LateSelectionOutcome(True, "selected_pre_cutoff", False, ())
    base_rev = (
        pending.selection_base_revision
        if pending.selection_base_revision is not None
        else stored.choice.base_revision
    )
    try:
        locked = confirm_user_choice(
            tx,
            UserChoiceDecision(
                owner_id=pending.owner_id,
                parent_id=pending.parent_id,
                child_id=pending.child_id,
                expected_manifest_digest=pending.manifest_digest,
                expected_contract_version=pending.contract_version,
                expected_base_revision=base_rev,
                selected_source_id=option.target_ref,
                confirmation_key=decision.confirmation_key,
            ),
            now,
        )
    except SelectionError as exc:
        return LateSelectionOutcome(False, None, False, (exc.code,))
    return LateSelectionOutcome(True, locked.status, False, ())


def evaluate_late_source_selection(
    tx: Tx,
    pending: PendingContinuation,
    option: PendingOption,
    decision: Decision,
    now: int,
) -> LateSelectionOutcome:
    """Enforce pre-cutoff vs post-cutoff late source selection rules."""
    if option.kind == OPTION_KIND_SELECT_PUBLISHED:
        return _eval_published_option(tx, pending, option, decision)
    if option.kind != OPTION_KIND_SELECT_LATE_SOURCE:
        return LateSelectionOutcome(True, None, False, ())
    cutoff = _authoritative_cutoff(tx, pending)
    if cutoff is None:
        return LateSelectionOutcome(
            False, None, False, ("missing_late_delivery_cutoff",)
        )
    if now >= cutoff:
        group_id = decision.candidate_group_id or option.target_ref
        if _is_group_published(
            tx,
            pending.owner_id,
            group_id,
            cutoff,
            decision.candidate_published,
        ):
            return LateSelectionOutcome(
                True, "published_version_selected", True, ()
            )
        return LateSelectionOutcome(
            False,
            None,
            False,
            ("late_selection_after_cutoff_unpublished",),
        )
    return _eval_pre_cutoff_selection(tx, pending, option, decision, now)

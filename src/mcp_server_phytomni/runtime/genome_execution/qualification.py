# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Independent file qualification, freeze, staging, and cutoff recovery.

Implements D08, D15, D16, D17, D38, R5, and R6: execution runtime ``X`` only
nominates files; trusted proofs recorded outside task code gate writer drain,
dual-end SHA-256 verification, redaction, report grounding, and Tier 1 cutoffs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...storage.obs_storage import (
    VerifiedReadError,
    freeze_verified_file,
    read_verified_object_snapshot,
)
from ._qualification_checks import (
    check_exclusion_and_paths,
    check_format_and_readability,
    check_purpose_and_item,
    check_redaction,
    is_sha256_prefixed,
    read_checked_bytes,
    record_check,
    validate_pinned_version,
)
from ._qualification_models import (
    ALLOWED_DELIVERABLE_PURPOSES,
    DISPOSITION_PENDING,
    DISPOSITION_QUALIFIED,
    DISPOSITION_UNQUALIFIED,
    QUALIFICATION_SCHEMA_VERSION,
    REPORT_PURPOSES,
    TRUSTED_PROOF_AUTHORITIES,
    Candidate,
    Checked,
    CheckResult,
    CutoffEvidence,
    QualificationContext,
    QualificationError,
    QualificationProof,
    candidate_from_nomination,
    sign_qualification_proof,
    verify_qualification_proof_signature,
)
from .admission_record import Parent
from .dispatch import is_workspace_writable
from .exit_obligations import get_exit_obligation, table_exists
from .incidents import (
    MAX_PROVEN_BLOCKED_VIOLATIONS,
    get_child_violation_state,
    is_artifact_frozen,
)
from .platform import TrustedAuthority
from .records import deterministic_id
from .references import check_pin_access

Proof = QualificationProof

__all__ = [
    "qualify",
    "freeze_checked",
    "stage_checked",
    "candidate_from_nomination",
    "sign_qualification_proof",
    "verify_qualification_proof_signature",
    "Parent",
    "Proof",
    "QualificationProof",
    "QualificationContext",
    "QualificationError",
    "Candidate",
    "Checked",
    "CheckResult",
    "CutoffEvidence",
    "TRUSTED_PROOF_AUTHORITIES",
    "REPORT_PURPOSES",
    "QUALIFICATION_SCHEMA_VERSION",
    "DISPOSITION_UNQUALIFIED",
    "DISPOSITION_QUALIFIED",
    "DISPOSITION_PENDING",
    "ALLOWED_DELIVERABLE_PURPOSES",
]


class _EvalState(NamedTuple):
    checks: list[CheckResult]
    hard: set[str]
    pending: set[str]
    warnings: list[str]


def _candidate_id(file: Candidate, parent: Parent) -> str:
    return deterministic_id(
        "cand",
        {
            "owner_id": parent.owner_id,
            "parent_id": parent.id,
            "child_id": file.child_id,
            "start_digest": file.start_digest,
            "relative_path": file.relative_path,
        },
    )


def _bindings_match(
    file: Candidate, proof: QualificationProof, parent: Parent
) -> bool:
    pairs = (
        (proof.owner_id, parent.owner_id),
        (proof.parent_id, parent.id),
        (proof.execution_id, parent.execution_id),
        (file.owner_id or parent.owner_id, parent.owner_id),
        (file.parent_id or parent.id, parent.id),
        (proof.child_id, file.child_id),
        (proof.attempt_seq, file.attempt_seq),
        (proof.generation, file.generation),
        (proof.dispatch_key, file.dispatch_key),
        (proof.start_digest, file.start_digest),
        (proof.relative_path, file.relative_path),
    )
    return all(left == right for left, right in pairs)


def _check_proof_basics(
    file: Candidate,
    proof: QualificationProof,
    parent: Parent,
    authority: TrustedAuthority | None,
    state: _EvalState,
) -> bool:
    bad_before = len(state.hard) + len(state.pending)
    if not proof.recorded_outside_task_code:
        state.hard.add("proof_not_outside_task_code")
    if proof.source_authority_kind not in TRUSTED_PROOF_AUTHORITIES:
        state.hard.add("untrusted_proof_authority")
    if not verify_qualification_proof_signature(proof, authority):
        state.hard.add("proof_attestation_invalid")
    if (
        not proof.independent_identity
        or not proof.execution_identity
        or proof.independent_identity == proof.execution_identity
    ):
        state.hard.add("identity_not_independent")
    if not _bindings_match(file, proof, parent):
        state.hard.add("binding_mismatch")
    if not validate_pinned_version(proof.content_version):
        state.hard.add("invalid_content_version")
    if not is_sha256_prefixed(proof.content_digest):
        state.hard.add("invalid_proof_digest")
    if (
        isinstance(proof.size_bytes, bool)
        or not isinstance(proof.size_bytes, int)
        or proof.size_bytes < 0
    ):
        state.hard.add("invalid_proof_size")
    if proof.finalized_at is None:
        state.pending.add("missing_finalization_time")
    elif (
        isinstance(proof.finalized_at, bool)
        or not isinstance(proof.finalized_at, int)
        or proof.finalized_at < 0
    ):
        state.hard.add("invalid_finalization_time")
    ok = (len(state.hard) + len(state.pending)) == bad_before
    record_check(
        state.checks,
        "trusted_proof",
        "pass" if ok else ("fail" if state.hard else "pending"),
    )
    return ok


def _check_writers_and_writeback(
    file: Candidate,
    proof: QualificationProof,
    ctx: QualificationContext,
    state: _EvalState,
) -> tuple[bool, bool]:
    drained = bool(proof.writer_exited and proof.recreate_disabled)
    flushed = bool(proof.writeback_flushed)
    if not proof.writer_exited:
        state.pending.add("writers_not_drained")
    if not proof.recreate_disabled:
        state.pending.add("recreate_not_disabled")
    if not proof.writeback_flushed:
        state.pending.add("writebacks_not_flushed")
    if ctx.tx is not None and table_exists(ctx.tx.conn, "ge_exit_obligations"):
        obl = get_exit_obligation(ctx.tx, file.dispatch_key)
        if obl is not None:
            if not obl.writer_exited:
                drained = False
                state.pending.add("writers_not_drained")
            if not obl.recreate_disabled:
                drained = False
                state.pending.add("recreate_not_disabled")
            if not obl.writeback_flushed:
                flushed = False
                state.pending.add("writebacks_not_flushed")
            if not obl.workspace_unlocked:
                drained = False
                state.pending.add("pending_exit_obligation")
        if is_workspace_writable(ctx.tx, file.dispatch_key):
            drained = False
            state.pending.add("workspace_still_writable")
    ok = drained and flushed
    record_check(
        state.checks,
        "writer_drain",
        "pass" if ok else "pending",
        None if ok else "writers_not_drained",
    )
    return drained, flushed


def _apply_cutoff_record(
    proof: QualificationProof,
    cutoff: CutoffEvidence,
    state: _EvalState,
) -> bool:
    hard_code: str | None = None
    if cutoff.violation_classification in {
        "suspected_breach",
        "confirmed_breach",
    }:
        hard_code = "containment_breach_active"
    elif cutoff.artifact_frozen:
        hard_code = "artifact_frozen_by_hold"
    elif (
        not cutoff.cutoff_active
        and cutoff.distinct_blocked_count < MAX_PROVEN_BLOCKED_VIOLATIONS
    ):
        return True
    elif (
        not cutoff.all_violations_proven_blocked
        or not cutoff.blocked_before_write_or_leak
        or cutoff.distinct_blocked_count < MAX_PROVEN_BLOCKED_VIOLATIONS
    ):
        hard_code = "unproven_blocked_violations"
    elif (
        proof.depends_on_violation
        or proof.related_to_violation_or_contamination
        or proof.contaminated
    ):
        hard_code = "violation_or_contamination_related"
    elif proof.finalized_at is None:
        state.pending.add("missing_finalization_time")
        return False
    elif cutoff.stopped_at is None or proof.finalized_at >= cutoff.stopped_at:
        hard_code = "finalized_at_or_after_cutoff"
    if hard_code is not None:
        state.hard.add(hard_code)
        return False
    return True


def _check_live_containment(
    file: Candidate,
    proof: QualificationProof,
    parent: Parent,
    ctx: QualificationContext,
    state: _EvalState,
) -> bool:
    if ctx.tx is None:
        return True
    eligible = True
    if table_exists(
        ctx.tx.conn, "ge_containment_holds"
    ) and is_artifact_frozen(
        ctx.tx,
        artifact_id=file.artifact_id,
        content_digest=proof.content_digest,
        owner_id=parent.owner_id,
        child_id=file.child_id,
        is_historical=True,
    ):
        state.hard.add("artifact_frozen_by_hold")
        eligible = False
    if table_exists(ctx.tx.conn, "ge_child_violation_state"):
        st = get_child_violation_state(
            ctx.tx, parent.owner_id, parent.id, file.child_id
        )
        if st.classification in {"suspected_breach", "confirmed_breach"}:
            state.hard.add("containment_breach_active")
            eligible = False
        elif st.stopped and st.classification == "blocked_proven":
            live_cut = CutoffEvidence(
                cutoff_active=True,
                stopped_at=st.stopped_at,
                distinct_blocked_count=st.distinct_blocked_count,
                all_violations_proven_blocked=(
                    st.all_violations_proven_blocked
                ),
                blocked_before_write_or_leak=(
                    st.all_violations_proven_blocked
                ),
                stop_execution_id=st.stop_execution_id,
                stop_decision_seq=st.stop_decision_seq,
                violation_classification=st.classification,
            )
            eligible = (
                _apply_cutoff_record(proof, live_cut, state) and eligible
            )
    return eligible


def _check_dependencies_and_contamination(
    file: Candidate,
    proof: QualificationProof,
    ctx: QualificationContext,
    state: _EvalState,
) -> bool:
    clean = True
    if (
        proof.contaminated
        or proof.depends_on_violation
        or proof.related_to_violation_or_contamination
    ):
        state.hard.add("violation_or_contamination_related")
        clean = False
    flagged = set(ctx.contaminated_inputs)
    if proof.cutoff_evidence is not None:
        flagged.update(proof.cutoff_evidence.contaminated_inputs)
    if ctx.cutoff is not None:
        flagged.update(ctx.cutoff.contaminated_inputs)
    refs = (
        set(file.input_pins)
        | set(proof.input_pin_digests)
        | set(file.declared_dependencies)
    )
    if flagged & refs:
        state.hard.add("contaminated_input_dependency")
        clean = False
    if ctx.tx is not None and ctx.pin_group_id is not None:
        status = check_pin_access(ctx.tx, ctx.pin_group_id)
        if not status.can_finish:
            state.hard.add("input_pin_blocked")
            state.hard.update(status.rejection_reasons)
            clean = False
    if (
        ctx.tx is not None
        and refs
        and table_exists(ctx.tx.conn, "ge_artifact_versions")
    ):
        placeholders = ",".join("?" for _ in refs)
        ordered = tuple(sorted(refs))
        row = ctx.tx.conn.execute(
            f"SELECT 1 FROM ge_artifact_versions "
            f"WHERE contaminated = 1 AND ("
            f"artifact_id IN ({placeholders}) "
            f"OR content_digest IN ({placeholders})) LIMIT 1",
            (*ordered, *ordered),
        ).fetchone()
        if row is not None:
            state.hard.add("contaminated_input_dependency")
            clean = False
    record_check(
        state.checks,
        "dependencies",
        "pass" if clean else "fail",
        None if clean else "contaminated_input_dependency",
    )
    return clean


def _check_d08_and_d38(
    file: Candidate,
    proof: QualificationProof,
    ctx: QualificationContext,
    state: _EvalState,
) -> tuple[bool, bool]:
    degraded = False
    if (
        proof.cross_domain_detected
        or proof.unexplained_writes
        or not proof.isolation_verified
    ):
        state.hard.add("isolation_incident_escalated")
        record_check(
            state.checks, "isolation", "fail", "isolation_incident_escalated"
        )
    elif proof.snapshot_index_corrupt:
        if file.is_snapshot_artifact or ctx.snapshot_promised:
            state.hard.add("promised_snapshot_unavailable")
            record_check(
                state.checks,
                "snapshot_index",
                "fail",
                "promised_snapshot_unavailable",
            )
        else:
            degraded = True
            state.warnings.append(
                "latest_snapshot_index_corrupt: non-snapshot delivery allowed"
            )
            record_check(state.checks, "snapshot_index", "pass")
    repro_ok = bool(proof.repro_bundle_complete)
    if not repro_ok:
        if file.repro_promised or ctx.repro_promised:
            state.hard.add("promised_repro_material_missing")
            record_check(
                state.checks,
                "repro_materials",
                "fail",
                "promised_repro_material_missing",
            )
        else:
            state.warnings.append("repro_material_missing")
            record_check(state.checks, "repro_materials", "pass")
    return degraded, repro_ok


def _check_report_grounding(
    file: Candidate,
    purpose: str | None,
    item: str | None,
    ctx: QualificationContext,
    state: _EvalState,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    is_report = purpose in REPORT_PURPOSES or item == "report"
    if not is_report:
        return (), ()
    qualified = tuple(
        entry
        for entry in ctx.qualified_grounding
        if entry.allowed
        and entry.disposition == DISPOSITION_QUALIFIED
        and entry.contamination_free
        and entry.digest
    )
    required = file.grounding_refs or ctx.required_grounding
    matched_digests: set[str] = set()
    matched_items: set[str] = set()
    if not required:
        non_report = [
            entry
            for entry in qualified
            if entry.purpose not in REPORT_PURPOSES
            and entry.deliverable_item != "report"
        ]
        if not non_report:
            state.hard.add("ungrounded_report")
            record_check(
                state.checks, "report_grounding", "fail", "ungrounded_report"
            )
            return (), ()
        for entry in non_report:
            matched_digests.add(entry.digest)
            if entry.deliverable_item:
                matched_items.add(entry.deliverable_item)
        record_check(state.checks, "report_grounding", "pass")
        return tuple(sorted(matched_digests)), tuple(sorted(matched_items))
    for ref in required:
        match = next(
            (
                entry
                for entry in qualified
                if ref
                in {
                    entry.relative_path,
                    entry.digest,
                    entry.deliverable_item,
                    entry.candidate_id,
                }
            ),
            None,
        )
        if match is None:
            state.hard.add("ungrounded_report")
            state.hard.add("missing_grounding_dependency")
            record_check(
                state.checks, "report_grounding", "fail", "ungrounded_report"
            )
            return (), ()
        matched_digests.add(match.digest)
        if match.deliverable_item:
            matched_items.add(match.deliverable_item)
    record_check(state.checks, "report_grounding", "pass")
    return tuple(sorted(matched_digests)), tuple(sorted(matched_items))


def _verify_file_bytes(
    file: Candidate,
    proof: QualificationProof,
    purpose: str | None,
    ctx: QualificationContext,
    state: _EvalState,
) -> tuple[str, int | None, str | None]:
    src = Path(file.source_path)
    try:
        snap = read_verified_object_snapshot(
            src,
            authorized_root=file.authorized_root,
            allow_symlink=False,
            allow_hardlink=False,
            read_twice=True,
            untrusted_etag=file.declared_etag,
        )
    except VerifiedReadError as exc:
        state.hard.add(exc.code)
        record_check(state.checks, "object_read", "fail", exc.code)
        return "", None, None
    if snap.physical_object_id != proof.physical_object_id:
        state.hard.add("physical_object_mismatch")
    if snap.size_bytes != proof.size_bytes:
        state.hard.add("size_mismatch")
    if snap.sha256 != proof.content_digest:
        state.hard.add("digest_mismatch")
    if (
        file.declared_size_bytes is not None
        and snap.size_bytes != file.declared_size_bytes
    ):
        state.hard.add("declared_size_mismatch")
    if (
        file.declared_digest is not None
        and snap.sha256 != file.declared_digest
    ):
        state.hard.add("declared_digest_mismatch")
    raw = read_checked_bytes(src)
    if raw is None:
        state.hard.add("source_unreadable")
        record_check(state.checks, "object_read", "fail", "source_unreadable")
        return "", snap.size_bytes, snap.physical_object_id
    if len(raw) != snap.size_bytes:
        state.hard.add("unstable_read")
        record_check(state.checks, "object_read", "fail", "unstable_read")
        return "", snap.size_bytes, snap.physical_object_id
    raw_digest = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    if raw_digest != snap.sha256:
        state.hard.add("unstable_read")
        record_check(state.checks, "object_read", "fail", "unstable_read")
        return "", snap.size_bytes, snap.physical_object_id
    check_format_and_readability(raw, file, purpose, state.checks, state.hard)
    check_redaction(raw, ctx.secret_markers, state.checks, state.hard)
    ok = not (
        state.hard
        & {
            "physical_object_mismatch",
            "size_mismatch",
            "digest_mismatch",
            "declared_size_mismatch",
            "declared_digest_mismatch",
        }
    )
    record_check(
        state.checks,
        "integrity",
        "pass" if ok else "fail",
        None if ok else "digest_mismatch",
    )
    return snap.sha256, snap.size_bytes, snap.physical_object_id


def _reject_without_proof(
    file: Candidate, parent: Parent, state: _EvalState, excluded: bool
) -> Checked:
    state.pending.add("missing_trusted_proof")
    record_check(
        state.checks, "trusted_proof", "pending", "missing_trusted_proof"
    )
    disp = DISPOSITION_UNQUALIFIED if state.hard else DISPOSITION_PENDING
    reasons = tuple(sorted(state.hard | state.pending))
    return Checked(
        allowed=False,
        disposition=disp,
        digest="",
        reason_codes=reasons,
        warnings=tuple(state.warnings),
        candidate_id=_candidate_id(file, parent),
        owner_id=parent.owner_id,
        parent_id=parent.id,
        child_id=file.child_id,
        execution_id=parent.execution_id,
        attempt_seq=file.attempt_seq,
        generation=file.generation,
        dispatch_key=file.dispatch_key,
        start_digest=file.start_digest,
        relative_path=file.relative_path,
        source_path=file.source_path,
        physical_object_id=None,
        content_version=None,
        finalized_at=None,
        size_bytes=None,
        purpose=file.declared_purpose,
        deliverable_item=file.declared_item,
        nominated_from_manifest=file.nominated_from_manifest,
        unmanifested_recovery=False,
        frozen_path=None,
        staged_path=None,
        frozen_digest=None,
        staged_digest=None,
        equivalency_basis=None,
        grounding_digests=(),
        grounding_items=(),
        dependencies=file.declared_dependencies,
        check_results=tuple(state.checks),
        eligible_before_deadline=False,
        eligible_before_cutoff=False,
        snapshot_index_degraded=False,
        repro_complete=True,
        is_draft_or_excluded=excluded,
        contamination_free=True,
        writers_drained=False,
        writebacks_flushed=False,
        stage="rejected" if state.hard else "pending",
    )


class _CheckedInputs(NamedTuple):
    digest: str
    size_bytes: int | None
    phys_id: str | None
    purpose: str | None
    item: str | None
    unmanifested: bool
    ground_digests: tuple[str, ...]
    ground_items: tuple[str, ...]
    before_deadline: bool
    cutoff_ok: bool
    degraded: bool
    repro_ok: bool
    excluded: bool
    clean_deps: bool
    drained: bool
    flushed: bool


def _build_checked(
    file: Candidate,
    proof: QualificationProof,
    parent: Parent,
    state: _EvalState,
    info: _CheckedInputs,
) -> Checked:
    if state.hard:
        disp, allowed, stage = DISPOSITION_UNQUALIFIED, False, "rejected"
    elif state.pending:
        disp, allowed, stage = DISPOSITION_PENDING, False, "pending"
    else:
        disp, allowed, stage = DISPOSITION_QUALIFIED, True, "verified"
    basis = (
        canonical_sha256(
            {
                "content_digest": info.digest,
                "grounding_digests": list(info.ground_digests),
                "input_versions": sorted(parent.input_versions),
                "method_constraints": sorted(parent.method_constraints),
                "purpose": info.purpose,
            }
        )
        if allowed and info.digest
        else None
    )
    return Checked(
        allowed=allowed,
        disposition=disp,
        digest=info.digest if allowed else "",
        reason_codes=tuple(sorted(state.hard | state.pending)),
        warnings=tuple(state.warnings),
        candidate_id=_candidate_id(file, parent),
        owner_id=parent.owner_id,
        parent_id=parent.id,
        child_id=file.child_id,
        execution_id=parent.execution_id,
        attempt_seq=file.attempt_seq,
        generation=file.generation,
        dispatch_key=file.dispatch_key,
        start_digest=file.start_digest,
        relative_path=file.relative_path,
        source_path=file.source_path,
        physical_object_id=info.phys_id,
        content_version=proof.content_version,
        finalized_at=proof.finalized_at,
        size_bytes=info.size_bytes,
        purpose=info.purpose,
        deliverable_item=info.item,
        nominated_from_manifest=file.nominated_from_manifest,
        unmanifested_recovery=info.unmanifested and allowed,
        frozen_path=None,
        staged_path=None,
        frozen_digest=None,
        staged_digest=None,
        equivalency_basis=basis,
        grounding_digests=info.ground_digests,
        grounding_items=info.ground_items,
        dependencies=tuple(
            sorted(
                set(file.declared_dependencies)
                | set(proof.expected_dependencies)
            )
        ),
        check_results=tuple(state.checks),
        eligible_before_deadline=info.before_deadline,
        eligible_before_cutoff=info.cutoff_ok,
        snapshot_index_degraded=info.degraded,
        repro_complete=info.repro_ok,
        is_draft_or_excluded=info.excluded,
        contamination_free=info.clean_deps,
        writers_drained=info.drained,
        writebacks_flushed=info.flushed,
        stage=stage,
    )


def _eval_gate_flags(
    file: Candidate,
    proof: QualificationProof,
    parent: Parent,
    ctx: QualificationContext,
    state: _EvalState,
) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
    before_deadline = (
        isinstance(proof.finalized_at, int)
        and not isinstance(proof.finalized_at, bool)
        and proof.finalized_at <= parent.deadline
    )
    if proof.finalized_at is not None and not before_deadline:
        state.hard.add("finalized_after_deadline")
    drained, flushed = _check_writers_and_writeback(file, proof, ctx, state)
    cutoff_ok = _check_live_containment(file, proof, parent, ctx, state)
    for cut in (proof.cutoff_evidence, ctx.cutoff):
        if cut is not None:
            cutoff_ok = _apply_cutoff_record(proof, cut, state) and cutoff_ok
    clean_deps = _check_dependencies_and_contamination(file, proof, ctx, state)
    degraded, repro_ok = _check_d08_and_d38(file, proof, ctx, state)
    return (
        before_deadline,
        cutoff_ok,
        degraded,
        repro_ok,
        clean_deps,
        drained,
        flushed,
    )


def _evaluate_inputs(
    file: Candidate,
    proof: QualificationProof,
    parent: Parent,
    ctx: QualificationContext,
    pair: tuple[_EvalState, bool],
) -> _CheckedInputs:
    state, excluded = pair
    flags = _eval_gate_flags(file, proof, parent, ctx, state)
    meta = check_purpose_and_item(file, proof, state.checks, state.hard)
    ground = _check_report_grounding(file, meta[0], meta[1], ctx, state)
    skip_read = excluded or bool(
        state.hard & {"path_traversal_forbidden", "outside_authorized_root"}
    )
    obj = (
        ("", None, None)
        if skip_read
        else _verify_file_bytes(file, proof, meta[0], ctx, state)
    )
    return _CheckedInputs(
        *obj,
        *meta,
        *ground,
        flags[0],
        flags[1],
        flags[2],
        flags[3],
        excluded,
        flags[4],
        flags[5],
        flags[6],
    )


def qualify(
    file: Candidate,
    proof: QualificationProof | None,
    parent: Parent,
    *,
    authority: TrustedAuthority | None = None,
    context: QualificationContext | None = None,
) -> Checked:
    """Independently qualify one nominated candidate file against ``proof``."""
    ctx = context or QualificationContext()
    state = _EvalState(checks=[], hard=set(), pending=set(), warnings=[])
    excluded = check_exclusion_and_paths(
        file, ctx.expected_output_root, state.checks, state.hard
    )
    if proof is None:
        return _reject_without_proof(file, parent, state, excluded)
    _check_proof_basics(file, proof, parent, authority, state)
    info = _evaluate_inputs(file, proof, parent, ctx, (state, excluded))
    result = _build_checked(file, proof, parent, state, info)
    if result.allowed and ctx.freeze_dir is not None:
        result = freeze_checked(
            result, file, proof, freeze_dir=ctx.freeze_dir, authority=authority
        )
        if ctx.stage_dir is not None:
            result = stage_checked(
                result,
                stage_dir=ctx.stage_dir,
                authorized_freeze_root=ctx.freeze_dir,
            )
    return result


def freeze_checked(
    checked: Checked,
    candidate: Candidate,
    proof: QualificationProof,
    *,
    freeze_dir: str | Path,
    authority: TrustedAuthority | None = None,
) -> Checked:
    """Freeze a qualified candidate with dual-end SHA-256 verification."""
    if not checked.allowed or checked.disposition != DISPOSITION_QUALIFIED:
        raise QualificationError(
            "candidate_not_qualified", checked.relative_path
        )
    if not checked.writers_drained or not checked.writebacks_flushed:
        raise QualificationError("writers_not_drained", checked.relative_path)
    if not verify_qualification_proof_signature(proof, authority):
        raise QualificationError("proof_attestation_invalid", proof.proof_id)
    if checked.digest != proof.content_digest:
        raise QualificationError("digest_mismatch", checked.relative_path)
    try:
        snap = freeze_verified_file(
            candidate.source_path,
            freeze_dir,
            authorized_root=candidate.authorized_root,
            expected_sha256=checked.digest,
            expected_size_bytes=checked.size_bytes,
            allow_symlink=False,
            allow_hardlink=False,
            read_twice=True,
            untrusted_etag=candidate.declared_etag,
        )
    except VerifiedReadError as exc:
        raise QualificationError(exc.code, exc.detail) from exc
    if snap.frozen_sha256 != checked.digest or snap.frozen_path is None:
        raise QualificationError("digest_mismatch", checked.relative_path)
    return checked._replace(
        digest=snap.frozen_sha256,
        frozen_path=snap.frozen_path,
        frozen_digest=snap.frozen_sha256,
        stage="frozen",
    )


def stage_checked(
    checked: Checked,
    *,
    stage_dir: str | Path,
    authorized_freeze_root: str | Path,
) -> Checked:
    """Stage a previously frozen candidate and verify tri-end SHA-256."""
    if not checked.allowed or checked.disposition != DISPOSITION_QUALIFIED:
        raise QualificationError(
            "candidate_not_qualified", checked.relative_path
        )
    if (
        checked.frozen_path is None
        or checked.frozen_digest is None
        or checked.frozen_digest != checked.digest
    ):
        raise QualificationError("not_frozen", checked.relative_path)
    try:
        snap = freeze_verified_file(
            checked.frozen_path,
            stage_dir,
            authorized_root=authorized_freeze_root,
            expected_sha256=checked.frozen_digest,
            expected_size_bytes=checked.size_bytes,
            allow_symlink=False,
            allow_hardlink=False,
            read_twice=True,
        )
    except VerifiedReadError as exc:
        raise QualificationError(exc.code, exc.detail) from exc
    if snap.frozen_sha256 != checked.digest or snap.frozen_path is None:
        raise QualificationError("digest_mismatch", checked.relative_path)
    return checked._replace(
        digest=snap.frozen_sha256,
        staged_path=snap.frozen_path,
        staged_digest=snap.frozen_sha256,
        stage="staged",
    )

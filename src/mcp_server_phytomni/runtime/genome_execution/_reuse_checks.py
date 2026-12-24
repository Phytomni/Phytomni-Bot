# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Eligibility, coverage, authorization, and publish-time reuse checks."""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from typing import NamedTuple

from ._admission_sql import manifest_digest_for_parts
from ._corrections_sql import find_correction_block_for_group
from ._groups_models import (
    GROUP_CATEGORY_FORMAL,
    Group,
    GroupDigestInput,
    GroupMember,
    compute_group_digest,
)
from ._incidents_sql import is_artifact_frozen
from ._publication_checks import check_dependencies
from ._publication_models import RunKey
from ._qualification_checks import normalize_bare_digest
from ._qualification_models import REPORT_PURPOSES
from ._reuse_models import (
    REUSE_TERMINAL_ELIGIBLE_STATUSES,
    REUSE_VISIBILITY_PRIVATE,
    REUSE_VISIBILITY_PUBLIC,
    AuthChecker,
    InvalidationChecker,
    ReuseCandidateSummary,
    ReuseFingerprintInput,
    ReuseQuerySpec,
    VersionProvenance,
    build_reuse_fingerprint,
    fingerprint_from_query,
    normalize_hex_digest,
    resolve_required_deliverables,
)
from ._reuse_sql import (
    fetch_source_publication_block,
    find_reuse_invalidation,
    is_member_artifact_invalid,
)
from .admission_record import Parent
from .exit_obligations import table_exists
from .records import Tx
from .references import Pins

__all__ = [
    "CandidateCheckContext",
    "PublishGuardRequest",
    "build_reused_target_group",
    "check_candidate_eligibility",
    "check_input_pins",
    "check_publish_time_guards",
    "check_target_environment",
    "check_version_invalidation",
    "make_candidate_summary",
    "parent_manifest_digest",
]


class PublishGuardRequest(NamedTuple):
    """Inputs for authoritative publish-time reuse re-verification."""

    parent: Parent
    run: RunKey
    source_group: Group
    target_fp: str
    spec: ReuseQuerySpec
    provenance: Mapping[str, VersionProvenance] | None = None
    invalidation_checker: InvalidationChecker | None = None
    auth_checker: AuthChecker | None = None
    pins: Pins | None = None


class CandidateCheckContext(NamedTuple):
    """Shared context for evaluating one candidate group independently."""

    parent: Parent
    target_fp: str
    spec: ReuseQuerySpec
    required_deliverables: tuple[str, ...]
    tx: Tx | None = None
    invalidation_checker: InvalidationChecker | None = None
    auth_checker: AuthChecker | None = None


def check_input_pins(parent: Parent, pins: Pins) -> tuple[str, ...]:
    """Validate that input pins belong to ``parent`` and remain usable."""
    if not isinstance(pins, Pins):
        return ("invalid_pins",)
    if not pins.allowed:
        return pins.rejection_reasons or ("pins_rejected",)
    if pins.owner_id != parent.owner_id or pins.parent_id != parent.id:
        return ("pins_scope_mismatch",)
    if not pins.can_finish:
        return pins.rejection_reasons or ("pins_cannot_finish",)
    return ()


def check_target_environment(spec: ReuseQuerySpec) -> tuple[str, ...]:
    """Reject target queries pinned to historical or disallowed envs."""
    if spec.is_historical_environment:
        return ("historical_environment",)
    target_env = normalize_hex_digest(spec.environment_digest)
    if target_env is None:
        return ("invalid_environment_digest",)
    historical = {
        norm
        for item in spec.historical_env_digests
        if (norm := normalize_hex_digest(item)) is not None
    }
    if target_env in historical:
        return ("historical_environment",)
    if spec.allowed_env_digests:
        allowed = {
            norm
            for item in spec.allowed_env_digests
            if (norm := normalize_hex_digest(item)) is not None
        }
        if target_env not in allowed:
            return ("environment_not_allowed",)
    return ()


def _is_report_member(member: GroupMember) -> bool:
    return (
        member.purpose in REPORT_PURPOSES
        or member.deliverable_item == "report"
    )


def parent_manifest_digest(parent: Parent) -> str:
    """Compute the canonical locked manifest digest for ``parent``."""
    parts = (
        parent.required_deliverables,
        parent.optional_deliverables,
        parent.input_versions,
        parent.method_constraints,
    )
    return manifest_digest_for_parts(*parts)


def _member_order_key(member: GroupMember) -> tuple[str, str, str, str]:
    return (
        member.relative_path,
        member.content_version,
        member.digest,
        member.candidate_id,
    )


def _covered_for(
    members: tuple[GroupMember, ...], allowed: set[str]
) -> tuple[str, ...]:
    items = {
        m.deliverable_item for m in members if m.deliverable_item in allowed
    }
    return tuple(sorted(items))


def _check_single_source_group(group: Group) -> str | None:
    if not isinstance(group, Group):
        return "invalid_group"
    if not (group.ready and group.transfer_complete and group.members):
        return "group_not_delivered"
    if not group.visible:
        return "group_not_visible"
    group_scope = (
        group.source,
        group.generation,
        group.owner_id,
        group.parent_id,
        group.child_id,
        group.execution_id,
    )
    for member in group.members:
        member_scope = (
            member.attempt_seq,
            member.generation,
            member.owner_id,
            member.parent_id,
            member.child_id,
            member.execution_id,
        )
        if member_scope != group_scope:
            return "combined_groups_forbidden"
    return None


def _check_single_group_coverage(
    group: Group, required_deliverables: tuple[str, ...]
) -> str | None:
    covered: set[str] = set()
    for member in group.members:
        if not (
            member.deliverable_item
            and member.digest
            and member.content_version
            and member.relative_path
        ):
            continue
        if _is_report_member(member) and not member.grounding_digests:
            continue
        covered.add(member.deliverable_item)
    if not set(required_deliverables).issubset(covered):
        return "no_single_group_covers_required"
    return None


def _check_provenance_flags(prov: VersionProvenance) -> list[str]:
    reasons: list[str] = []
    if prov.in_flight:
        reasons.append("candidate_in_flight")
    if prov.staged_only:
        reasons.append("candidate_staged_only")
    if not prov.delivered:
        reasons.append("candidate_not_delivered")
    if not prov.owner_readable:
        reasons.append("candidate_not_readable")
    if prov.source_terminal_status not in REUSE_TERMINAL_ELIGIBLE_STATUSES:
        reasons.append("source_non_terminal")
    if prov.deleted:
        reasons.append("source_deleted")
    if prov.contaminated:
        reasons.append("source_contaminated")
    if prov.invalidated:
        reasons.append("version_invalidated")
    if prov.has_unresolved_conflict:
        reasons.append("unresolved_conflict")
    if not prov.traceable:
        reasons.append("untraceable_provenance")
    if prov.is_historical_environment:
        reasons.append("historical_environment")
    return reasons


def _check_authorization(
    group: Group,
    prov: VersionProvenance,
    caller_owner: str,
    tx: Tx | None,
    auth_checker: AuthChecker | None,
) -> list[str]:
    if prov.auth_revoked:
        return ["authorization_revoked"]
    if prov.visibility == REUSE_VISIBILITY_PRIVATE:
        allowed = (
            group.owner_id == caller_owner
            or caller_owner in prov.authorized_owners
        )
        if not allowed:
            return ["cross_tenant_unauthorized"]
    elif prov.visibility == REUSE_VISIBILITY_PUBLIC:
        if not prov.platform_approved_public:
            return ["public_approval_required"]
    else:
        return ["invalid_visibility"]
    if auth_checker is not None and not auth_checker(tx, group, caller_owner):
        return ["authorization_revoked"]
    return []


def _check_candidate_env(
    prov: VersionProvenance, spec: ReuseQuerySpec
) -> list[str]:
    if prov.fingerprint_input is None:
        return []
    cand_env = normalize_hex_digest(prov.fingerprint_input.environment_digest)
    if cand_env is None:
        return ["invalid_environment_digest"]
    historical = {
        norm
        for item in spec.historical_env_digests
        if (norm := normalize_hex_digest(item)) is not None
    }
    if cand_env in historical:
        return ["historical_environment"]
    if spec.allowed_env_digests:
        allowed = {
            norm
            for item in spec.allowed_env_digests
            if (norm := normalize_hex_digest(item)) is not None
        }
        if cand_env not in allowed:
            return ["environment_not_allowed"]
    return []


def _check_candidate_fingerprint(
    prov: VersionProvenance, target_fp: str
) -> list[str]:
    if prov.fingerprint_input is None:
        return ["incomplete_reuse_evidence"]
    computed, errs = build_reuse_fingerprint(prov.fingerprint_input)
    if errs or computed is None:
        return list(errs or ("incomplete_reuse_evidence",))
    if prov.reuse_fingerprint is not None:
        supplied = normalize_hex_digest(prov.reuse_fingerprint)
        if supplied is None or not hmac.compare_digest(supplied, computed):
            return ["candidate_fingerprint_tampered"]
    if not hmac.compare_digest(computed, target_fp):
        return ["reuse_fingerprint_mismatch"]
    return []


def check_version_invalidation(
    tx: Tx,
    group: Group,
    *,
    extra_target_ids: tuple[str, ...] = (),
) -> str | None:
    """Check logical invalidations scoped to ``group.owner_id`` or ``'*'``.

    Same-byte content digests are intentionally excluded so unrelated
    versions sharing physical storage are never invalidated by scientific
    corrections.
    """
    extra: list[str] = list(extra_target_ids)
    if group.source_id.startswith("reuse:"):
        extra.append(group.source_id.removeprefix("reuse:"))
    targets = tuple(
        dict.fromkeys(
            (
                group.id,
                *(member.candidate_id for member in group.members),
                *extra,
            )
        )
    )
    inv = find_reuse_invalidation(
        tx.conn, owner_id=group.owner_id, target_ids=targets
    )
    if inv is not None:
        return inv
    return find_correction_block_for_group(
        tx.conn,
        owner_id=group.owner_id,
        group_id=group.id,
        parent_id=group.parent_id,
        target_ids=targets,
    )


def _check_tx_holds_and_artifacts(tx: Tx, group: Group) -> list[str]:
    reasons: list[str] = []
    pub_err = fetch_source_publication_block(
        tx.conn, group.owner_id, group.parent_id, group.id
    )
    if pub_err is not None:
        reasons.append(pub_err)
    has_holds = table_exists(tx.conn, "ge_containment_holds")
    for member in group.members:
        if is_member_artifact_invalid(tx.conn, group.owner_id, member):
            reasons.append("source_deleted")
            break
        if not has_holds:
            continue
        bare = normalize_bare_digest(member.digest)
        if is_artifact_frozen(
            tx,
            artifact_id=member.candidate_id,
            content_digest=bare,
            owner_id=group.owner_id,
            child_id=group.child_id,
            is_historical=True,
        ):
            reasons.append("artifact_frozen_by_hold")
            break
        if any(
            is_artifact_frozen(
                tx,
                artifact_id=None,
                content_digest=normalize_bare_digest(ground),
                owner_id=group.owner_id,
                child_id=group.child_id,
                is_historical=True,
            )
            for ground in member.grounding_digests
        ):
            reasons.append("artifact_frozen_by_hold")
            break
    inv = check_version_invalidation(tx, group)
    if inv is not None:
        reasons.append(inv)
    return reasons


def check_candidate_eligibility(
    ctx: CandidateCheckContext,
    group: Group,
    prov: VersionProvenance | None,
) -> tuple[bool, tuple[str, ...]]:
    """Verify every equivalence, delivery, auth, hold, and coverage rule."""
    group_err = _check_single_source_group(group)
    if group_err is not None:
        return False, (group_err,)
    if prov is None:
        return False, ("missing_candidate_provenance",)
    reasons: list[str] = []
    reasons.extend(_check_provenance_flags(prov))
    reasons.extend(
        _check_authorization(
            group, prov, ctx.parent.owner_id, ctx.tx, ctx.auth_checker
        )
    )
    reasons.extend(_check_candidate_env(prov, ctx.spec))
    reasons.extend(_check_candidate_fingerprint(prov, ctx.target_fp))
    cov_err = _check_single_group_coverage(group, ctx.required_deliverables)
    if cov_err is not None:
        reasons.append(cov_err)
    if ctx.tx is not None:
        reasons.extend(_check_tx_holds_and_artifacts(ctx.tx, group))
        if ctx.invalidation_checker is not None:
            hook_err = ctx.invalidation_checker(ctx.tx, group)
            if hook_err is not None:
                reasons.append(hook_err)
    deduped = tuple(dict.fromkeys(reasons))
    return not deduped, deduped


def make_candidate_summary(
    group: Group, prov: VersionProvenance
) -> ReuseCandidateSummary:
    """Project an authorized eligible group onto a leak-safe summary."""
    return ReuseCandidateSummary(
        group_id=group.id,
        category=group.category,
        owner_scope=prov.visibility,
        group_digest=group.group_digest,
        equivalency_basis=prov.equivalency_basis,
        variant_summary=prov.variant_summary,
    )


def _clone_reused_members(
    parent: Parent,
    source_group: Group,
    new_logical_id: str,
    target_child_id: str,
) -> tuple[tuple[GroupMember, ...], tuple[tuple[str, str, str], ...]]:
    dispatch_key = f"reuse:{new_logical_id}"
    ordered = sorted(source_group.members, key=_member_order_key)
    members = tuple(
        member._replace(
            candidate_id=f"{new_logical_id}-m{idx}",
            attempt_seq=0,
            generation=1,
            dispatch_key=dispatch_key,
            owner_id=parent.owner_id,
            parent_id=parent.id,
            child_id=target_child_id,
            execution_id=parent.execution_id,
        )
        for idx, member in enumerate(ordered)
    )
    digests = tuple(
        sorted((m.relative_path, m.content_version, m.digest) for m in members)
    )
    return members, digests


def _reused_coverage(
    parent: Parent, members: tuple[GroupMember, ...]
) -> tuple[tuple[str, ...], tuple[str, ...], frozenset[str]]:
    req_set = set(parent.required_deliverables)
    cov_req = _covered_for(members, req_set)
    cov_opt = _covered_for(members, set(parent.optional_deliverables))
    return cov_req, cov_opt, frozenset(req_set - set(cov_req))


def build_reused_target_group(
    parent: Parent,
    source_group: Group,
    new_logical_id: str,
    target_child_id: str,
) -> Group:
    """Materialize a new logical target ``Group`` without mutating source."""
    dispatch_key = f"reuse:{new_logical_id}"
    manifest_digest = parent_manifest_digest(parent)
    members, member_digests = _clone_reused_members(
        parent, source_group, new_logical_id, target_child_id
    )
    cov_req, cov_opt, missing = _reused_coverage(parent, members)
    digest_input = GroupDigestInput(
        category=GROUP_CATEGORY_FORMAL,
        group_revision=1,
        manifest_digest=manifest_digest,
        source=0,
        source_id=f"reuse:{source_group.id}",
        generation=1,
        dispatch_key=dispatch_key,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        child_id=target_child_id,
        execution_id=parent.execution_id,
        required_items=parent.required_deliverables,
        optional_items=parent.optional_deliverables,
        covered_required=cov_req,
        covered_optional=cov_opt,
        missing=missing,
        members=members,
    )
    return Group(
        id=new_logical_id,
        category=GROUP_CATEGORY_FORMAL,
        group_revision=1,
        manifest_digest=manifest_digest,
        source=0,
        source_id=f"reuse:{source_group.id}",
        owner_id=parent.owner_id,
        parent_id=parent.id,
        child_id=target_child_id,
        execution_id=parent.execution_id,
        generation=1,
        dispatch_key=dispatch_key,
        sources=frozenset({0}),
        collapsed_sources=frozenset(),
        required_items=parent.required_deliverables,
        optional_items=parent.optional_deliverables,
        covered_required=cov_req,
        covered_optional=cov_opt,
        missing=missing,
        covered=len(cov_req),
        members=members,
        member_digests=member_digests,
        ready=True,
        transfer_complete=True,
        visible=False,
        group_digest=compute_group_digest(digest_input),
    )


def _check_publish_pins_binding(req: PublishGuardRequest) -> tuple[str, ...]:
    if req.pins is None:
        return ()
    pin_errs = check_input_pins(req.parent, req.pins)
    if pin_errs:
        return pin_errs
    query_fp, query_errs = fingerprint_from_query(
        req.parent, req.pins, req.spec
    )
    if query_errs or query_fp is None:
        return query_errs or ("incomplete_reuse_evidence",)
    if not hmac.compare_digest(query_fp, req.target_fp):
        return ("spec_pins_fingerprint_mismatch",)
    return ()


def _check_publish_spec_binding(
    req: PublishGuardRequest,
    required: tuple[str, ...],
    prov: VersionProvenance | None,
) -> tuple[str, ...]:
    if prov is None or prov.fingerprint_input is None:
        return ("incomplete_reuse_evidence",)
    if req.spec.input_roles is not None:
        cand_roles = tuple(
            role.strip()
            for role, _digest in prov.fingerprint_input.input_roles
        )
        spec_roles = tuple(role.strip() for role in req.spec.input_roles)
        if spec_roles != cand_roles:
            return ("spec_input_roles_mismatch",)
    spec_fp_in = ReuseFingerprintInput(
        rule_version=req.spec.rule_version,
        goal=req.spec.goal,
        input_roles=prov.fingerprint_input.input_roles,
        semantic_params=(
            req.spec.semantic_params
            if req.spec.semantic_params is not None
            else {}
        ),
        method=req.spec.method,
        software_versions=req.spec.software_versions,
        reference_versions=req.spec.reference_versions,
        environment_digest=req.spec.environment_digest,
        randomness_policy=req.spec.randomness_policy,
        required_deliverables=required,
    )
    spec_fp, spec_errs = build_reuse_fingerprint(spec_fp_in)
    if spec_errs or spec_fp is None:
        return spec_errs or ("incomplete_reuse_evidence",)
    if not hmac.compare_digest(spec_fp, req.target_fp):
        return ("spec_target_fingerprint_mismatch",)
    return _check_publish_pins_binding(req)


def check_publish_time_guards(
    tx: Tx, req: PublishGuardRequest
) -> tuple[str, ...]:
    """Re-verify auth, deletion, holds, pins, and invalidation at publish."""
    required, req_err = resolve_required_deliverables(req.parent, req.spec)
    if req_err is not None or required is None:
        return (req_err or "missing_required_deliverables",)
    env_errs = check_target_environment(req.spec)
    if env_errs:
        return env_errs
    ctx = CandidateCheckContext(
        parent=req.parent,
        target_fp=req.target_fp,
        spec=req.spec,
        required_deliverables=required,
        tx=tx,
        invalidation_checker=req.invalidation_checker,
        auth_checker=req.auth_checker,
    )
    prov = (
        req.provenance.get(req.source_group.id)
        if req.provenance is not None
        else None
    )
    eligible, reasons = check_candidate_eligibility(
        ctx, req.source_group, prov
    )
    if not eligible:
        return reasons
    binding_errs = _check_publish_spec_binding(req, required, prov)
    if binding_errs:
        return binding_errs
    pin_reasons: list[str] = []
    check_dependencies(tx, req.run, (), pin_reasons)
    return tuple(dict.fromkeys(pin_reasons))

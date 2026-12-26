# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Neutral GenomeAgent delivery projection and consumer contract facade.

Exports immutable delivery models, versioned consumer negotiation, independent
control-intent parsing, private-field stripping, conflation guards, and
``project(view, actor) -> DeliveryView`` enforcing per-surface authorization.
"""

from __future__ import annotations

from typing import Literal

from ._genome_delivery_intents import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    advertised_delivery_contract,
    assert_no_consumer_conflation,
    build_consumer_negotiation,
    build_control_params_payload,
    classify_active_delivery_controls,
    extract_delivery_view_from_payload,
    find_transport_private_fields,
    negotiate_consumer,
    parse_control_request,
    parse_delivery_contract_headers,
    require_compatible_consumer,
    sanitize_mcp_client_payload,
    sanitize_public_delivery_payload,
    sanitize_stream_event_payload,
    strip_transport_private_fields,
    validate_delivery_controls_arg,
    verify_mcp_schema_clean,
)
from ._genome_delivery_models import (
    AUTHORIZATION_SURFACES,
    CONTROL_ACTIONS,
    DELIVERY_CONTRACT_GENERATION,
    DELIVERY_CONTRACT_NAME,
    DELIVERY_CONTRACT_VERSION,
    FORBIDDEN_MCP_SCHEMA_FIELDS,
    LEGACY_CONTRACT_VERSION,
    SIGN_OFF_PENDING_VALUES,
    TRANSPORT_PRIVATE_FIELDS,
    Actor,
    CandidateEntry,
    ConsumerNegotiation,
    ControlIntent,
    DeliveryView,
    FileEntry,
    GenomeDeliveryContractError,
    GroupProvenance,
    IncompatibleConsumerError,
    NegotiationDecision,
    ReproductionDiff,
    RunView,
    VerdictAxes,
)

__all__ = [
    "AUTHORIZATION_SURFACES",
    "CONTROL_ACTIONS",
    "DELIVERY_CAPS_HEADER",
    "DELIVERY_CONFIRMED_HEADER",
    "DELIVERY_CONTRACT_GENERATION",
    "DELIVERY_CONTRACT_HEADER",
    "DELIVERY_CONTRACT_NAME",
    "DELIVERY_CONTRACT_VERSION",
    "FORBIDDEN_MCP_SCHEMA_FIELDS",
    "LEGACY_CONTRACT_VERSION",
    "SIGN_OFF_PENDING_VALUES",
    "TRANSPORT_PRIVATE_FIELDS",
    "Actor",
    "CandidateEntry",
    "ConsumerNegotiation",
    "ControlIntent",
    "DeliveryView",
    "FileEntry",
    "GenomeDeliveryContractError",
    "GroupProvenance",
    "IncompatibleConsumerError",
    "NegotiationDecision",
    "ReproductionDiff",
    "RunView",
    "VerdictAxes",
    "advertised_delivery_contract",
    "assert_no_consumer_conflation",
    "build_consumer_negotiation",
    "build_control_params_payload",
    "classify_active_delivery_controls",
    "extract_delivery_view_from_payload",
    "find_transport_private_fields",
    "negotiate_consumer",
    "parse_control_request",
    "parse_delivery_contract_headers",
    "project",
    "require_compatible_consumer",
    "sanitize_mcp_client_payload",
    "sanitize_public_delivery_payload",
    "sanitize_stream_event_payload",
    "strip_transport_private_fields",
    "validate_delivery_controls_arg",
    "verify_mcp_schema_clean",
]


_ContractMode = Literal["v2", "legacy_readonly", "rejected"]


def _denied_view(
    view: RunView,
    actor: Actor,
    reason: str,
    *,
    contract_version: str,
    contract_mode: _ContractMode,
) -> DeliveryView:
    """Return a zero-leak denied view for outsider or revoked callers."""
    return DeliveryView(
        contract_version=contract_version,
        contract_mode=contract_mode,
        authorized=False,
        access_scope="denied",
        surface=actor.surface,
        run_id=view.run_id,
        original_run_status="hidden",
        files=(),
        formal_files=(),
        formal_groups=(),
        supplements=(),
        formal_missing=frozenset(),
        optional_missing=frozenset(),
        candidates=(),
        late=False,
        complete=False,
        actual_delivery_times={},
        parent_deadline_utc=None,
        historical_service="unknown",
        current_goal_met=False,
        reusable=False,
        reusable_reason="unauthorized",
        axes=VerdictAxes(
            execution="unknown",
            delivery="none",
            service="unknown",
            goal="unknown",
            reproduction="unverified",
            reuse="ineligible",
        ),
        historical_basis=(),
        reproduction_diff=ReproductionDiff(),
        current_work_report_version=None,
        single_run_report_revision=0,
        pending_late_delivery_stopped=False,
        late_delivery_eligible=False,
        legacy_record=False,
        retracted=False,
        can_control=False,
        can_download=False,
        control_intents=(),
        rejection_reasons=(reason,),
        bot_ready=False,
        web_owner_readable=False,
    )


def _group_is_late(group: GroupProvenance, deadline: int | None) -> bool:
    if group.delivered_late or group.linked_late:
        return True
    return (
        deadline is not None
        and group.effective_at is not None
        and group.effective_at > deadline
    )


def _filter_group_files(
    group: GroupProvenance,
    *,
    allowed_ids: frozenset[str] | None,
    download_only: bool,
    blocked: bool,
) -> GroupProvenance | None:
    if blocked and download_only:
        return None
    kept: list[FileEntry] = []
    for entry in group.files:
        if entry.category != group.category or not entry.visible:
            continue
        if allowed_ids is not None and entry.file_id not in allowed_ids:
            continue
        if download_only and (
            not entry.downloadable or entry.invalidated or blocked
        ):
            continue
        kept.append(entry)
    if not kept and allowed_ids is not None:
        return None
    return GroupProvenance(
        group_id=group.group_id,
        category=group.category,
        source_execution_id=group.source_execution_id,
        source_attempt_seq=group.source_attempt_seq,
        group_revision=group.group_revision,
        target=group.target,
        effective_at=group.effective_at,
        delivered_late=group.delivered_late,
        linked_late=group.linked_late,
        files=tuple(kept),
        compatibility_note=group.compatibility_note,
        scope_note=group.scope_note,
    )


def _resolve_negotiation(
    actor: Actor,
) -> tuple[str, _ContractMode, tuple[str, ...]]:
    decision = negotiate_consumer(actor.consumer)
    version = (
        actor.consumer.contract_version
        if actor.consumer is not None
        else LEGACY_CONTRACT_VERSION
    )
    return version, decision.mode, decision.rejection_reasons


def _collect_delegated_groups(
    view: RunView,
    actor: Actor,
) -> tuple[
    tuple[GroupProvenance, ...],
    tuple[GroupProvenance, ...],
    tuple[FileEntry, ...],
    tuple[FileEntry, ...],
]:
    blocked = view.isolated_hold or view.retracted
    download_only = actor.surface == "download"
    formal_groups: list[GroupProvenance] = []
    supplements: list[GroupProvenance] = []
    for group in view.formal_groups:
        if group.category != "formal":
            continue
        filtered = _filter_group_files(
            group,
            allowed_ids=actor.delegated_file_ids,
            download_only=download_only,
            blocked=blocked,
        )
        if filtered is not None:
            formal_groups.append(filtered)
    for group in view.supplemental_groups:
        if group.category != "supplemental":
            continue
        filtered = _filter_group_files(
            group,
            allowed_ids=actor.delegated_file_ids,
            download_only=download_only,
            blocked=blocked,
        )
        if filtered is not None:
            supplements.append(filtered)
    formal_files = tuple(e for grp in formal_groups for e in grp.files)
    supp_files = tuple(e for grp in supplements for e in grp.files)
    return tuple(formal_groups), tuple(supplements), formal_files, supp_files


def _delegated_result(
    view: RunView,
    actor: Actor,
    groups: tuple[
        tuple[GroupProvenance, ...],
        tuple[GroupProvenance, ...],
        tuple[FileEntry, ...],
        tuple[FileEntry, ...],
    ],
    meta: tuple[str, _ContractMode, tuple[str, ...]],
) -> DeliveryView:
    formal_groups, supplements, formal_files, supp_files = groups
    contract_version, contract_mode, neg_reasons = meta
    all_visible = (*formal_groups, *supplements)
    blocked = view.isolated_hold or view.retracted
    return DeliveryView(
        contract_version=contract_version,
        contract_mode=contract_mode,
        authorized=True,
        access_scope="delegated_file",
        surface=actor.surface,
        run_id=view.run_id,
        original_run_status="hidden",
        files=formal_files,
        formal_files=formal_files,
        formal_groups=formal_groups,
        supplements=supplements,
        formal_missing=frozenset(),
        optional_missing=frozenset(),
        candidates=(),
        late=any(
            _group_is_late(g, view.parent_deadline_utc) for g in all_visible
        ),
        complete=False,
        actual_delivery_times={
            g.group_id: g.effective_at for g in all_visible
        },
        parent_deadline_utc=None,
        historical_service="unknown",
        current_goal_met=False,
        reusable=False,
        reusable_reason="delegated_access_not_reusable",
        axes=VerdictAxes(
            execution="unknown",
            delivery="delegated_partial",
            service="unknown",
            goal="unknown",
            reproduction="unverified",
            reuse="ineligible",
        ),
        historical_basis=(),
        reproduction_diff=ReproductionDiff(),
        current_work_report_version=None,
        single_run_report_revision=0,
        pending_late_delivery_stopped=False,
        late_delivery_eligible=False,
        legacy_record=view.legacy_record,
        retracted=view.retracted,
        can_control=False,
        can_download=not blocked
        and any(
            entry.downloadable and not entry.invalidated
            for entry in (*formal_files, *supp_files)
        ),
        control_intents=(),
        rejection_reasons=neg_reasons,
        bot_ready=False,
        web_owner_readable=False,
        deployment_profile=view.deployment_profile,
        residual_risks=view.residual_risks,
    )


def _project_delegated(
    view: RunView,
    actor: Actor,
    *,
    contract_version: str,
    contract_mode: _ContractMode,
    neg_reasons: tuple[str, ...],
) -> DeliveryView:
    """Expose only explicitly delegated files without run ownership."""
    if actor.delegation_revoked or not actor.delegated_file_ids:
        reason = (
            "delegation_revoked"
            if actor.delegation_revoked
            else "no_delegated_files"
        )
        return _denied_view(
            view,
            actor,
            reason,
            contract_version=contract_version,
            contract_mode=contract_mode,
        )
    if view.isolated_hold or view.retracted:
        reason = "isolated_hold" if view.isolated_hold else "retracted"
        return _denied_view(
            view,
            actor,
            reason,
            contract_version=contract_version,
            contract_mode=contract_mode,
        )
    groups = _collect_delegated_groups(view, actor)
    if not groups[2] and not groups[3]:
        return _denied_view(
            view,
            actor,
            "delegated_file_unavailable",
            contract_version=contract_version,
            contract_mode=contract_mode,
        )
    return _delegated_result(
        view, actor, groups, (contract_version, contract_mode, neg_reasons)
    )


def _derive_reuse_verdict(
    view: RunView, *, complete: bool
) -> tuple[bool, str, str]:
    if view.isolated_hold:
        result = (False, "isolated_hold", "invalidated")
    elif view.retracted:
        result = (False, "retracted", "invalidated")
    elif view.key_evidence_corrected:
        result = (False, "key_evidence_corrected", "invalidated")
    elif view.legacy_record:
        result = (False, "legacy_environment_not_reusable", "historical_only")
    elif not complete:
        result = (
            False,
            view.reusable_reason or "formal_incomplete",
            "ineligible",
        )
    elif view.reusable:
        result = (True, "eligible", "eligible")
    else:
        result = (False, view.reusable_reason or "unverified", "unverified")
    return result


def _derive_delivery_axis(
    *,
    complete: bool,
    formal_files: tuple[FileEntry, ...],
    supplements: tuple[GroupProvenance, ...],
    late: bool,
    view: RunView,
) -> str:
    if view.pending_late_delivery_stopped and not complete:
        return "stopped"
    if complete:
        return "late" if late else "complete"
    if supplements and late:
        return "late_supplemented"
    if formal_files or supplements:
        return "partial"
    if view.execution_status == "running":
        return "pending"
    return "missing"


def _derive_service_verdict(view: RunView) -> str:
    if view.web_owner_readable:
        return view.historical_service
    if view.historical_service == "success":
        # Bot readiness without Web owner readback never maps to Web success.
        return "failed" if view.web_delivery_closed else "unknown"
    return view.historical_service


def _derive_reproduction_axis(diff: ReproductionDiff) -> str:
    if not diff.promised_items:
        return "not_promised"
    if diff.incomplete or diff.missing_items:
        return "incomplete"
    return "complete"


def _filter_owner_groups(
    view: RunView,
    *,
    download_only: bool,
    blocked: bool,
) -> tuple[tuple[GroupProvenance, ...], tuple[GroupProvenance, ...]]:
    formal_out: list[GroupProvenance] = []
    for grp in view.formal_groups:
        if grp.category != "formal":
            continue
        filtered = _filter_group_files(
            grp, allowed_ids=None, download_only=download_only, blocked=blocked
        )
        if filtered is not None:
            formal_out.append(filtered)
    supp_out: list[GroupProvenance] = []
    for grp in view.supplemental_groups:
        if grp.category != "supplemental":
            continue
        filtered = _filter_group_files(
            grp, allowed_ids=None, download_only=download_only, blocked=blocked
        )
        if filtered is not None:
            supp_out.append(filtered)
    return tuple(formal_out), tuple(supp_out)


def _owner_reasons(
    view: RunView, neg_reasons: tuple[str, ...]
) -> tuple[str, ...]:
    reasons = set(neg_reasons)
    if view.isolated_hold:
        reasons.add("isolated_hold")
    if view.retracted:
        reasons.add("retracted")
    if view.key_evidence_corrected:
        reasons.add("key_evidence_corrected")
    return tuple(sorted(reasons))


def _owner_coverage(
    view: RunView,
    formal_groups: tuple[GroupProvenance, ...],
    supplements: tuple[GroupProvenance, ...],
) -> tuple[tuple[FileEntry, ...], frozenset[str], frozenset[str], bool]:
    formal_files = tuple(
        entry
        for grp in formal_groups
        for entry in grp.files
        if entry.category == "formal"
    )
    covered = {
        entry.item
        for grp in view.formal_groups
        if grp.category == "formal"
        for entry in grp.files
        if entry.visible and entry.category == "formal"
    }
    late = any(
        _group_is_late(grp, view.parent_deadline_utc)
        for grp in (*formal_groups, *supplements)
        if any(
            entry.visible
            and entry.owner_readable
            and entry.category == grp.category
            for entry in grp.files
        )
    )
    return (
        formal_files,
        frozenset(view.required_items - covered),
        frozenset(view.optional_items - covered),
        late,
    )


def _owner_verdicts(
    view: RunView,
    coverage: tuple[
        tuple[FileEntry, ...], frozenset[str], frozenset[str], bool
    ],
    supplements: tuple[GroupProvenance, ...],
    blocked: bool,
) -> tuple[bool, str, bool, bool, str, VerdictAxes]:
    formal_files, formal_missing, _opt_missing, late = coverage
    complete = (
        bool(view.required_items)
        and not formal_missing
        and not blocked
        and view.web_owner_readable
    )
    service_verdict = _derive_service_verdict(view)
    current_goal_met = (
        complete
        and view.goal_met
        and not view.key_evidence_corrected
        and not blocked
    )
    reusable, reusable_reason, reuse_axis = _derive_reuse_verdict(
        view, complete=complete
    )
    axes = VerdictAxes(
        execution=view.execution_status,
        delivery=_derive_delivery_axis(
            complete=complete,
            formal_files=formal_files,
            supplements=supplements,
            late=late,
            view=view,
        ),
        service=service_verdict,
        goal="met" if current_goal_met else "unmet",
        reproduction=_derive_reproduction_axis(view.reproduction_diff),
        reuse=reuse_axis,
    )
    return (
        complete,
        service_verdict,
        current_goal_met,
        reusable,
        reusable_reason,
        axes,
    )


def _project_owner(
    view: RunView,
    actor: Actor,
    meta: tuple[str, _ContractMode, tuple[str, ...]],
) -> DeliveryView:
    blocked = view.isolated_hold or view.retracted
    formal_groups, supplements = _filter_owner_groups(
        view, download_only=actor.surface == "download", blocked=blocked
    )
    coverage = _owner_coverage(view, formal_groups, supplements)
    verdicts = _owner_verdicts(view, coverage, supplements, blocked)
    all_groups = (*formal_groups, *supplements)
    allow_control_and_candidates = (
        not blocked and actor.surface != "download" and meta[1] == "v2"
    )
    return DeliveryView(
        contract_version=meta[0],
        contract_mode=meta[1],
        authorized=True,
        access_scope="owner",
        surface=actor.surface,
        run_id=view.run_id,
        original_run_status=view.original_run_status,
        files=coverage[0],
        formal_files=coverage[0],
        formal_groups=formal_groups,
        supplements=supplements,
        formal_missing=coverage[1],
        optional_missing=coverage[2],
        candidates=(view.candidates if allow_control_and_candidates else ()),
        late=coverage[3],
        complete=verdicts[0],
        actual_delivery_times={g.group_id: g.effective_at for g in all_groups},
        parent_deadline_utc=view.parent_deadline_utc,
        historical_service=verdicts[1],
        current_goal_met=verdicts[2],
        reusable=verdicts[3],
        reusable_reason=verdicts[4],
        axes=verdicts[5],
        historical_basis=view.historical_basis,
        reproduction_diff=view.reproduction_diff,
        current_work_report_version=view.current_work_report_version,
        single_run_report_revision=view.single_run_report_revision,
        pending_late_delivery_stopped=view.pending_late_delivery_stopped,
        late_delivery_eligible=view.late_delivery_eligible,
        legacy_record=view.legacy_record,
        retracted=view.retracted,
        can_control=allow_control_and_candidates,
        can_download=not blocked
        and any(
            entry.downloadable and not entry.invalidated
            for grp in all_groups
            for entry in grp.files
        ),
        control_intents=view.control_intents,
        rejection_reasons=_owner_reasons(view, meta[2]),
        bot_ready=view.bot_ready,
        web_owner_readable=view.web_owner_readable,
        deployment_profile=view.deployment_profile,
        residual_risks=view.residual_risks,
    )


def project(view: RunView, actor: Actor) -> DeliveryView:
    """Project authoritative run facts for one actor, surface, and consumer."""
    if actor.surface not in AUTHORIZATION_SURFACES:
        return _denied_view(
            view,
            actor,
            "unsupported_surface",
            contract_version=DELIVERY_CONTRACT_VERSION,
            contract_mode="rejected",
        )
    meta = _resolve_negotiation(actor)
    if not view.target_surface_auth_ok:
        return _denied_view(
            view,
            actor,
            "surface_authorization_failed",
            contract_version=meta[0],
            contract_mode=meta[1],
        )
    if actor.role == "outsider":
        return _denied_view(
            view,
            actor,
            "unauthorized_actor",
            contract_version=meta[0],
            contract_mode=meta[1],
        )
    if actor.role == "delegated":
        return _project_delegated(
            view,
            actor,
            contract_version=meta[0],
            contract_mode=meta[1],
            neg_reasons=meta[2],
        )
    if actor.actor_id != view.owner_id:
        return _denied_view(
            view,
            actor,
            "unauthorized_actor",
            contract_version=meta[0],
            contract_mode=meta[1],
        )
    return _project_owner(view, actor, meta)

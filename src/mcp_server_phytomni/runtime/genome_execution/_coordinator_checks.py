# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal prebind, generation, capability, and Relay checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, NotRequired, TypedDict, Unpack

from ...contracts.genome_execution import Binding
from ...storage.path_policy import StartKey
from ._capacity_sql import fetch_allocation_by_id, fetch_allocation_by_key
from ._coordinator_models import (
    AUTH_GENERATION_HEADER,
    CAPABILITY_SCOPE_HEADER,
    EXPECTED_AUTH_GENERATION_HEADER,
    EXPECTED_MAINTENANCE_GENERATION_HEADER,
    LEGACY_SHARED_METADATA_MARKERS,
    MAINTENANCE_GENERATION_HEADER,
    CapabilityTransferError,
    CoordinatorError,
    CoordinatorProof,
    FinalBindingContext,
    Intent,
    IsolatedModelConfig,
    ModelCapabilitySpec,
    PostReserveCorrectionOutcome,
    RelayBindingCheck,
)
from ._corrections_sql import check_dispatch_upstream_correction
from ._cutover_fence import (
    check_persisted_fence,
    lookup_parent_maintenance_generation,
    read_maintenance_fence,
)
from ._dispatch_sql import fetch_control, fetch_dispatch_row
from ._ledger_sql import read_write_mode
from ._materials_scope import check_secret_value
from .admission import Permit
from .capacity import release_allocation
from .dispatch import settle_dispatch_exit
from .exit_obligations import table_exists
from .incidents import is_dispatch_blocked_by_hold
from .materials import (
    CallerContext,
    CredentialBoundaryError,
    CredentialGrant,
    InvocationRequest,
    IsolatedCredentialHandle,
)
from .platform import (
    RELAY_ISOLATED_HEADER,
    PrebindProof,
    compare_mapping_to_prebind,
    get_default_authority,
    verify_prebind_proof,
)
from .platform import Proof as PlatformProof
from .records import WRITE_MODE_ACTIVE, Tx
from .supervision import start_key_digest
from .workspace import View

__all__ = [
    "CapabilityScopeOptions",
    "PrebindCheckRequest",
    "build_isolated_model_config",
    "build_secret_free_model_parameters",
    "check_auth_generation",
    "check_maintenance_generation",
    "check_overlapping_dispatch",
    "check_relay_headers",
    "lookup_demand_allocation_id",
    "reconcile_post_reserve_correction",
    "validate_coordinator_prebind",
    "validate_isolated_metadata_destination",
    "verify_final_binding",
    "verify_model_capability_scope",
]


class PrebindCheckRequest(NamedTuple):
    """Inputs for pre-side-effect prebind proof verification."""

    view: View | None
    platform_proof: PlatformProof | None
    binding: Binding | None
    proof: CoordinatorProof
    now: int
    required_capabilities: tuple[str, ...] = ()


class CapabilityScopeOptions(TypedDict):
    """Keyword arguments defining the allowed scope for a capability handle."""

    start: StartKey
    permit: Permit
    now: int
    caller_role: NotRequired[str]
    endpoint_id: NotRequired[str]
    is_dynamic_dependency: NotRequired[bool]


def _read_header(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def _parse_strict_header_int(raw: str | None, code: str) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped or not stripped.isdigit():
        raise CoordinatorError(
            code, f"invalid integer header {raw!r}", status_code=400
        )
    return int(stripped)


def validate_isolated_metadata_destination(
    dest: str | None,
) -> tuple[str, ...]:
    """Reject legacy shared paths and traversal in metadata targets."""
    if dest is None:
        return ()
    normalized = dest.replace("\\", "/").strip()
    if not normalized:
        return ("empty_metadata_destination",)
    parts = [part for part in normalized.split("/") if part]
    if ".." in parts:
        return ("metadata_destination_traversal",)
    lowered = f"/{normalized.lstrip('/').lower()}"
    for marker in LEGACY_SHARED_METADATA_MARKERS:
        if marker in lowered:
            return ("legacy_shared_metadata_destination",)
    return ()


def check_auth_generation(
    tx: Tx,
    intent: Intent,
    proof: CoordinatorProof,
) -> tuple[int, tuple[str, ...]]:
    """Verify current authorization generation and correction/hold status."""
    reasons: list[str] = []
    current = (
        proof.resolve_auth_generation()
        if proof.resolve_auth_generation is not None
        else (
            proof.auth_generation if proof.auth_generation is not None else 1
        )
    )
    if table_exists(tx.conn, "ge_dispatch_controls"):
        ctrl = fetch_control(
            tx.conn, intent.owner_id, intent.parent_id, intent.child_id
        )
        if ctrl.cancelled:
            reasons.append("child_cancelled")
        if ctrl.upstream_correction_paused:
            reasons.append("upstream_correction_paused")
        current = max(current, ctrl.active_generation)
    corr_block = check_dispatch_upstream_correction(
        tx.conn, intent.owner_id, intent.parent_id, intent.child_id
    )
    if corr_block is not None and corr_block not in reasons:
        reasons.append(corr_block)
    if proof.cancel_requested and "child_cancelled" not in reasons:
        reasons.append("child_cancelled")
    if (
        proof.upstream_correction_active
        and "upstream_correction_paused" not in reasons
    ):
        reasons.append("upstream_correction_paused")
    if is_dispatch_blocked_by_hold(
        tx,
        owner_id=intent.owner_id,
        parent_id=intent.parent_id,
        child_id=intent.child_id,
    ):
        reasons.append("security_hold_active")
    if (
        intent.expected_auth_generation is not None
        and current != intent.expected_auth_generation
    ):
        reasons.append("auth_generation_drifted")
    return current, tuple(reasons)


def check_maintenance_generation(
    tx: Tx,
    intent: Intent,
    proof: CoordinatorProof,
    fence_check: Callable[[Tx, int], tuple[bool, str]] | None,
) -> tuple[int, tuple[str, ...]]:
    """Verify active write mode and maintenance generation fencing."""
    reasons: list[str] = []
    if (
        table_exists(tx.conn, "ge_ledger_meta")
        and read_write_mode(tx.conn) != WRITE_MODE_ACTIVE
    ):
        reasons.append("maintenance_fenced")
    fence_state = read_maintenance_fence(tx.conn)
    expected_gen = (
        intent.expected_maintenance_generation
        if intent.expected_maintenance_generation is not None
        else (
            intent.parent.maintenance_generation
            if intent.parent is not None
            else (
                lookup_parent_maintenance_generation(
                    tx.conn, intent.parent_id, intent.owner_id
                )
                if intent.parent_id
                else None
            )
        )
    )
    persisted = check_persisted_fence(tx.conn, expected_gen)
    if not persisted.allowed and persisted.code not in reasons:
        reasons.append(persisted.code)
    current = (
        proof.resolve_maintenance_generation()
        if proof.resolve_maintenance_generation is not None
        else (
            proof.maintenance_generation
            if proof.maintenance_generation is not None
            else (
                fence_state.maintenance_generation
                if fence_state is not None
                else (
                    intent.parent.maintenance_generation
                    if intent.parent is not None
                    else 0
                )
            )
        )
    )
    if (
        expected_gen is not None
        and current != expected_gen
        and "maintenance_generation_drifted" not in reasons
    ):
        reasons.append("maintenance_generation_drifted")
    if fence_check is not None:
        expected = (
            intent.expected_maintenance_generation
            if intent.expected_maintenance_generation is not None
            else current
        )
        ok, code = fence_check(tx, expected)
        if not ok:
            err = code or "maintenance_fenced"
            if err not in reasons:
                reasons.append(err)
    return current, tuple(reasons)


def check_overlapping_dispatch(
    tx: Tx,
    intent: Intent,
) -> tuple[bool, tuple[str, ...]]:
    """Detect any unresolved in-flight dispatch for the same child."""
    if not table_exists(tx.conn, "ge_dispatches"):
        return False, ()
    row = tx.conn.execute(
        "SELECT dispatch_key, state FROM ge_dispatches "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND state NOT IN ('exited_clean', 'released_unstarted') LIMIT 1",
        (intent.owner_id, intent.parent_id, intent.child_id),
    ).fetchone()
    if row is None:
        return False, ()
    state = str(row[1])
    if state == "dispatched_unknown":
        return True, ("dispatch_unknown_reconcile_only",)
    return True, ("dispatch_overlap_blocked",)


def validate_coordinator_prebind(
    check: PrebindCheckRequest,
) -> tuple[PrebindProof | None, tuple[str, ...]]:
    """Validate prebind proof before any directory, meta, copy, or send."""
    if check.view is None or check.binding is None:
        return None, ("missing_admission_context",)
    if check.platform_proof is None or not check.platform_proof.ok:
        return None, ("missing_prebind_proof",)
    prebind_proof = check.platform_proof.prebind
    if prebind_proof is None:
        return None, ("missing_prebind_proof",)
    authority = check.proof.authority or get_default_authority()
    reasons = list(
        verify_prebind_proof(
            prebind_proof,
            authority=authority,
            now=check.now,
            expected_owner_scope=check.proof.expected_owner_scope,
        )
    )
    if prebind_proof.binding_digest != check.binding.digest:
        reasons.append("proof_binding_digest_mismatch")
    if prebind_proof.start != check.view.start:
        reasons.append("proof_start_mismatch")
    if check.required_capabilities and check.proof.live_mapping is not None:
        missing = sorted(
            set(check.required_capabilities)
            - set(check.proof.live_mapping.supported_capabilities)
        )
        reasons.extend(f"missing_capability:{cap}" for cap in missing)
    if reasons:
        return None, tuple(dict.fromkeys(reasons))
    return prebind_proof, ()


def verify_model_capability_scope(
    handle: IsolatedCredentialHandle,
    **options: Unpack[CapabilityScopeOptions],
) -> tuple[bool, tuple[str, ...]]:
    """Verify one opaque handle stays inside its original authorized scope."""
    reasons: list[str] = []
    if not isinstance(handle, IsolatedCredentialHandle):
        return False, ("invalid_capability_handle",)
    grant = handle.grant
    start = options["start"]
    permit = options["permit"]
    caller_role = options.get("caller_role", "")
    endpoint_id = options.get("endpoint_id", "")
    now = options["now"]
    if options.get("is_dynamic_dependency", False):
        reasons.append("dependency_reuse_forbidden")
    if grant.start_digest != start_key_digest(start):
        reasons.append("capability_start_mismatch")
    if permit.digest is None or grant.permit_digest != permit.digest:
        reasons.append("capability_permit_mismatch")
    if (
        permit.binding_digest is None
        or grant.binding_digest != permit.binding_digest
    ):
        reasons.append("capability_binding_mismatch")
    if now >= grant.expires_at:
        reasons.append("capability_expired")
    if caller_role and grant.audience != caller_role:
        reasons.append("capability_audience_mismatch")
    if endpoint_id and grant.endpoint_id != endpoint_id:
        reasons.append("capability_endpoint_mismatch")
    return (not reasons), tuple(reasons)


def _check_broker_handles(
    ctx: FinalBindingContext,
    reasons: list[str],
) -> None:
    for handle in ctx.handles:
        ok, errs = verify_model_capability_scope(
            handle,
            start=ctx.start,
            permit=ctx.permit,
            caller_role=ctx.caller_role,
            endpoint_id=ctx.endpoint_id,
            now=ctx.now,
            is_dynamic_dependency=ctx.is_dynamic_dependency,
        )
        if not ok:
            reasons.extend(errs)
            continue
        if ctx.broker is not None:
            caller = CallerContext(
                caller_role=ctx.caller_role or handle.grant.audience,
                start_digest=start_key_digest(ctx.start),
                permit_digest=ctx.permit.digest or "",
                endpoint_id=ctx.endpoint_id or handle.grant.endpoint_id,
                audience=handle.grant.audience,
                is_dynamic_dependency=ctx.is_dynamic_dependency,
            )
            probe = ctx.broker.invoke(
                handle,
                InvocationRequest(
                    operation="scope_check",
                    payload="",
                    endpoint_id=caller.endpoint_id,
                ),
                caller_context=caller,
                transport=lambda _e, _s, _p: (True, ""),
                now=ctx.now,
            )
            if not probe.succeeded and probe.rejection_reason:
                reasons.append(probe.rejection_reason)


def verify_final_binding(
    ctx: FinalBindingContext,
) -> tuple[bool, tuple[str, ...]]:
    """Re-verify permit, prebind, mapping, generation, and handles."""
    reasons: list[str] = []
    if not ctx.permit.allowed or ctx.permit.start != ctx.start:
        reasons.append("permit_start_mismatch")
    if ctx.permit.expires_at is not None and ctx.now >= ctx.permit.expires_at:
        reasons.append("permit_expired")
    if ctx.permit.generation != ctx.start.generation:
        reasons.append("permit_generation_mismatch")
    if (
        ctx.expected_auth_generation is not None
        and ctx.current_auth_generation is not None
        and ctx.current_auth_generation != ctx.expected_auth_generation
    ):
        reasons.append("auth_generation_drifted")
    if (
        ctx.expected_maintenance_generation is not None
        and ctx.current_maintenance_generation is not None
        and ctx.current_maintenance_generation
        != ctx.expected_maintenance_generation
    ):
        reasons.append("maintenance_generation_drifted")
    authority = ctx.authority or get_default_authority()
    reasons.extend(
        verify_prebind_proof(
            ctx.prebind,
            authority=authority,
            now=ctx.now,
            expected_owner_scope=ctx.expected_owner_scope,
        )
    )
    if ctx.prebind.start != ctx.start:
        reasons.append("prebind_start_mismatch")
    if ctx.prebind.binding_digest != ctx.permit.binding_digest:
        reasons.append("prebind_binding_mismatch")
    if ctx.live_mapping is not None:
        reasons.extend(
            compare_mapping_to_prebind(ctx.prebind, ctx.live_mapping)
        )
    if ctx.handles:
        _check_broker_handles(ctx, reasons)
    deduped = tuple(dict.fromkeys(reasons))
    return (not deduped), deduped


def build_secret_free_model_parameters(
    sensitive_config: Any,
    analyst_config: Any,
    *,
    relay_mode: bool = False,
) -> dict[str, Any]:
    """Extract only secret-free model metadata for isolated provisioning."""
    coder_url = str(getattr(sensitive_config, "CODER_URL", ""))
    embed_url = str(getattr(sensitive_config, "EMBED_URL", ""))
    if relay_mode:
        relay_base = str(getattr(analyst_config, "RELAY_BASE_URL", "")).rstrip(
            "/"
        )
        if relay_base:
            coder_url = f"{relay_base}/v1/relay/coder"
            embed_url = f"{relay_base}/v1/relay/embed"
    params: dict[str, Any] = {
        "coder_model": str(getattr(sensitive_config, "CODER_MODEL", "")),
        "coder_url": coder_url,
        "embed_model": str(getattr(sensitive_config, "EMBED_MODEL", "")),
        "embed_url": embed_url,
        "max_output_len": 32768,
        "relay_mode": bool(relay_mode),
    }
    check_secret_value(params, "model_parameters")
    return params


def build_isolated_model_config(
    permit: Permit,
    spec: ModelCapabilitySpec,
    now: int,
) -> IsolatedModelConfig:
    """Issue non-transferable broker handles and strip any secret params."""
    params = dict(spec.parameters or {})
    check_secret_value(params, "isolated_model_parameters")
    handles: list[IsolatedCredentialHandle] = []
    grants: list[CredentialGrant] = []
    refs: list[dict[str, Any]] = []
    endpoints = dict(spec.service_endpoints)
    try:
        for handle_spec in spec.specs:
            grant, handle = spec.broker.issue_handle(
                permit, handle_spec, now=now
            )
            handles.append(handle)
            grants.append(grant)
            ref = grant.to_dict()
            if handle_spec.service_kind in endpoints:
                ref["endpoint_url"] = endpoints[handle_spec.service_kind]
            check_secret_value(ref, "capability_ref")
            refs.append(ref)
    except CredentialBoundaryError as exc:
        raise CapabilityTransferError(exc.code, exc.detail) from exc
    return IsolatedModelConfig(
        parameters=params,
        credential_refs=tuple(refs),
        handles=tuple(handles),
        grants=tuple(grants),
        secret_free=True,
    )


def lookup_demand_allocation_id(
    tx: Tx, owner_id: str, parent_id: str, demand_key: str
) -> str | None:
    """Return the persisted allocation id for a demand key if present."""
    if not table_exists(tx.conn, "ge_capacity_allocations"):
        return None
    row = fetch_allocation_by_key(tx.conn, owner_id, parent_id, demand_key)
    return row.allocation_id if row is not None else None


def _release_reserved_allocs(
    tx: Tx,
    reservation_ids: tuple[str, ...],
    dispatch_scope: tuple[str, str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    released: list[str] = []
    retained: list[str] = []
    reasons: list[str] = []
    for alloc_id in reservation_ids:
        alloc_row = fetch_allocation_by_id(tx.conn, alloc_id)
        if (
            dispatch_scope is not None
            and alloc_row is not None
            and (alloc_row.owner_id, alloc_row.parent_id) != dispatch_scope
        ):
            retained.append(alloc_id)
            reasons.append("allocation_dispatch_mismatch")
            continue
        if alloc_row is not None and alloc_row.status not in (
            "reserved",
            "released",
        ):
            retained.append(alloc_id)
            reasons.append("allocation_state_forbids_release")
            continue
        outcome = release_allocation(tx, alloc_id)
        if not outcome.replayed:
            released.append(alloc_id)
    return tuple(released), tuple(retained), tuple(dict.fromkeys(reasons))


def reconcile_post_reserve_correction(
    tx: Tx,
    *,
    dispatch_key: str,
    reservation_ids: tuple[str, ...],
    resolve_send_state: Callable[[str], bool | None] | None,
    settle_unstarted: bool = False,
) -> PostReserveCorrectionOutcome:
    """Block old-generation send after reservation and settle safely."""
    disp_row = (
        fetch_dispatch_row(tx.conn, dispatch_key)
        if dispatch_key and table_exists(tx.conn, "ge_dispatches")
        else None
    )
    if disp_row is not None and str(disp_row[17]) in (
        "accepted",
        "dispatched_unknown",
        "cancelling",
        "exited_clean",
    ):
        state = str(disp_row[17])
        return PostReserveCorrectionOutcome(
            old_generation_blocked=True,
            sent=(state == "accepted"),
            reconciliation_required=True,
            released_ids=(),
            retained_ids=reservation_ids,
            reasons=("dispatch_state_forbids_release",),
        )
    send_state = (
        resolve_send_state(dispatch_key)
        if resolve_send_state is not None
        else None
    )
    if send_state is False:
        scope = (
            (str(disp_row[1]), str(disp_row[2]))
            if disp_row is not None
            else None
        )
        released, retained, rel_reasons = _release_reserved_allocs(
            tx, reservation_ids, scope
        )
        if (
            settle_unstarted
            and disp_row is not None
            and str(disp_row[17]) == "pre_send"
            and not retained
        ):
            settle_dispatch_exit(
                tx,
                dispatch_key,
                proven_unstarted=True,
                reason="upstream_correction_post_reserve_released",
            )
        return PostReserveCorrectionOutcome(
            old_generation_blocked=True,
            sent=False,
            reconciliation_required=bool(retained),
            released_ids=released,
            retained_ids=retained,
            reasons=(
                rel_reasons
                if rel_reasons
                else ("upstream_correction_post_reserve_released",)
            ),
        )
    reason = (
        "upstream_correction_already_accepted_reconcile"
        if send_state is True
        else "upstream_correction_send_unknown_reconcile"
    )
    return PostReserveCorrectionOutcome(
        old_generation_blocked=True,
        sent=bool(send_state is True),
        reconciliation_required=True,
        released_ids=(),
        retained_ids=reservation_ids,
        reasons=(reason,),
    )


def _check_generation_pair(
    expected: int | None,
    claimed_current: int | None,
    server_current: int | None,
    *,
    isolated: bool,
    kind: str,
) -> RelayBindingCheck | None:
    missing_code = f"missing_{kind}_generation_header"
    unpaired_code = f"unpaired_{kind}_generation_header"
    drift_code = f"{kind}_generation_drifted"
    if isolated:
        if expected is None or (
            claimed_current is None and server_current is None
        ):
            return RelayBindingCheck(False, 400, missing_code)
    elif (expected is None) != (
        claimed_current is None and server_current is None
    ) and (expected is not None or claimed_current is not None):
        return RelayBindingCheck(False, 400, unpaired_code)
    if (
        expected is not None
        and server_current is not None
        and expected != server_current
    ):
        return RelayBindingCheck(False, 409, drift_code)
    if (
        claimed_current is not None
        and server_current is not None
        and claimed_current != server_current
    ):
        return RelayBindingCheck(False, 409, drift_code)
    if (
        expected is not None
        and claimed_current is not None
        and expected != claimed_current
    ):
        return RelayBindingCheck(False, 409, drift_code)
    return None


def _check_capability_scope_header(
    headers: Mapping[str, str] | None,
    owner_scope: str | None,
    isolated: bool,
) -> RelayBindingCheck:
    claimed_scope = _read_header(headers, CAPABILITY_SCOPE_HEADER)
    clean_scope = claimed_scope.strip() if claimed_scope is not None else ""
    if isolated and not clean_scope:
        return RelayBindingCheck(False, 403, "missing_capability_scope_header")
    if isolated and (owner_scope is None or clean_scope != owner_scope):
        return RelayBindingCheck(False, 403, "capability_scope_mismatch")
    if clean_scope and owner_scope is not None and clean_scope != owner_scope:
        return RelayBindingCheck(False, 403, "capability_scope_mismatch")
    return RelayBindingCheck(True, 200, "ok")


def check_relay_headers(
    headers: Mapping[str, str] | None,
    *,
    owner_scope: str | None = None,
    isolated: bool = False,
    server_auth_generation: int | None = None,
    server_maintenance_generation: int | None = None,
) -> RelayBindingCheck:
    """Validate isolated auth/maintenance/scope headers vs server state."""
    eff_isolated = isolated or (
        (_read_header(headers, RELAY_ISOLATED_HEADER) or "").strip() == "1"
    )
    try:
        exp_auth = _parse_strict_header_int(
            _read_header(headers, EXPECTED_AUTH_GENERATION_HEADER),
            "invalid_auth_generation_header",
        )
        cur_auth = _parse_strict_header_int(
            _read_header(headers, AUTH_GENERATION_HEADER),
            "invalid_auth_generation_header",
        )
        exp_maint = _parse_strict_header_int(
            _read_header(headers, EXPECTED_MAINTENANCE_GENERATION_HEADER),
            "invalid_maintenance_generation_header",
        )
        cur_maint = _parse_strict_header_int(
            _read_header(headers, MAINTENANCE_GENERATION_HEADER),
            "invalid_maintenance_generation_header",
        )
    except CoordinatorError as exc:
        return RelayBindingCheck(False, exc.status_code, exc.code)
    gen_err = _check_generation_pair(
        exp_auth,
        cur_auth,
        server_auth_generation,
        isolated=eff_isolated,
        kind="auth",
    ) or _check_generation_pair(
        exp_maint,
        cur_maint,
        server_maintenance_generation,
        isolated=eff_isolated,
        kind="maintenance",
    )
    if gen_err is not None:
        return gen_err
    return _check_capability_scope_header(headers, owner_scope, eff_isolated)

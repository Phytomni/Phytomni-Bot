# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unified pre-dispatch coordinator for GenomeAgent execution isolation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict, Unpack
from urllib.parse import urlsplit

from ...contracts.canonical_json import (
    CanonicalJsonError,
    load_strict_json_bytes,
)
from ._coordinator_checks import (
    PrebindCheckRequest,
    build_isolated_model_config,
    build_secret_free_model_parameters,
    check_auth_generation,
    check_maintenance_generation,
    check_overlapping_dispatch,
    check_relay_headers,
    lookup_demand_allocation_id,
    reconcile_post_reserve_correction,
    validate_coordinator_prebind,
    validate_isolated_metadata_destination,
    verify_final_binding,
    verify_model_capability_scope,
)
from ._coordinator_effects import EffectCallbacks, run_side_effects
from ._coordinator_models import (
    AUTH_GENERATION_HEADER,
    CAPABILITY_SCOPE_HEADER,
    COORDINATOR_SCHEMA_VERSION,
    EXPECTED_AUTH_GENERATION_HEADER,
    EXPECTED_MAINTENANCE_GENERATION_HEADER,
    MAINTENANCE_GENERATION_HEADER,
    CapabilityTransferError,
    CoordinatorError,
    CoordinatorOptions,
    CoordinatorOutcome,
    CoordinatorProof,
    CoordinatorSideEffects,
    CopyPlan,
    FinalBindingContext,
    Intent,
    IsolatedModelConfig,
    ModelCapabilitySpec,
    PostReserveCorrectionOutcome,
    PrebindRequiredError,
    RelayBindingCheck,
    empty_rejected_dispatch,
)
from ._cutover_fence import check_persisted_fence
from ._reuse_models import Match
from .admission import (
    AdmissionOptions,
    Permit,
    admit,
)
from .admission_record import (
    Parent,
    accept,
    ensure_admission_schema,
    get_parent,
    lock_manifest,
    require_manifest_locked,
)
from .dispatch import (
    Dispatch,
    DispatchClaimOptions,
    claim,
)
from .exit_obligations import table_exists
from .materials import (
    ApproveOptions,
    InputScope,
    MaterialPolicyError,
    approve_inputs,
)
from .platform import (
    RELAY_ISOLATED_HEADER,
    RELAY_PREBIND_HEADER,
    PlatformPrebindError,
    PrebindProof,
)
from .records import LedgerError, LedgerWriteBlockedError, Tx
from .references import (
    Pins,
    bind,
    ensure_references_schema,
    reserve_copy_need,
    settle_copy_need,
)
from .resources import (
    Child,
    ReserveOptions,
    Ticket,
    ensure_resources_schema,
    reserve,
)
from .reuse import reuse
from .time_budget import TimeBudgetError, validate_projection_integrity

Proof = CoordinatorProof

__all__ = [
    "Proof",
    "authorize",
    "authorize_execution",
    "build_isolated_model_config",
    "build_secret_free_model_parameters",
    "check_maintenance_fence",
    "reconcile_post_reserve_correction",
    "run_coordinator_context",
    "verify_final_binding",
    "verify_model_capability_scope",
    "verify_relay_client_final_binding",
    "verify_relay_final_binding",
    "Intent",
    "AUTH_GENERATION_HEADER",
    "CoordinatorOptions",
    "EXPECTED_AUTH_GENERATION_HEADER",
    "CoordinatorProof",
    "MAINTENANCE_GENERATION_HEADER",
    "CoordinatorSideEffects",
    "EXPECTED_MAINTENANCE_GENERATION_HEADER",
    "CoordinatorOutcome",
    "CAPABILITY_SCOPE_HEADER",
    "CopyPlan",
    "COORDINATOR_SCHEMA_VERSION",
    "ModelCapabilitySpec",
    "CapabilityTransferError",
    "IsolatedModelConfig",
    "CoordinatorError",
    "FinalBindingContext",
    "PrebindRequiredError",
    "PostReserveCorrectionOutcome",
    "RelayBindingCheck",
]


@dataclass(slots=True)
class _IoFlags:
    """Side-effect execution flags for one coordinator call."""

    meta_written: bool = False
    output_dir_created: bool = False
    copy_written: bool = False
    sent: bool = False
    new_permit: bool = False


@dataclass(slots=True)
class _StageFlags:
    """Staging, drift, and reconciliation flags for one coordinator call."""

    staged: bool = False
    forwarded: bool = False
    quarantined: bool = False
    reconciliation_required: bool = False


@dataclass(slots=True)
class _AdmissionArt:
    """Dedup, pinning, reuse, and admission outputs for one call."""

    parent: Parent | None = None
    pins: Pins | None = None
    reuse_match: Match | None = None
    permit: Permit | None = None
    prebind: PrebindProof | None = None


@dataclass(slots=True)
class _DispatchArt:
    """Resource, capability, and dispatch outputs for one call."""

    ticket: Ticket | None = None
    input_scope: InputScope | None = None
    model_config: IsolatedModelConfig | None = None
    dispatch: Dispatch | None = None
    remote_result: dict[str, Any] | None = None


@dataclass(slots=True)
class _ExecutionAccounting:
    """Generations and capacity reservation tracking for one call."""

    reservation_ids: list[str] = field(default_factory=list)
    released_ids: list[str] = field(default_factory=list)
    auth_gen: int | None = None
    maint_gen: int | None = None


class _RunState:
    """Mutable coordinator trace scoped to a single ``authorize`` call."""

    def __init__(self, intent: Intent) -> None:
        self.intent = intent
        self.trace: list[str] = []
        self.io = _IoFlags()
        self.stage = _StageFlags()
        self.adm = _AdmissionArt(parent=intent.parent)
        self.art = _DispatchArt()
        self.acct = _ExecutionAccounting()

    def deny(
        self, reasons: tuple[str, ...], *, replayed: bool = False
    ) -> CoordinatorOutcome:
        """Build a rejected ``CoordinatorOutcome`` preserving trace state."""
        disp = self.art.dispatch or empty_rejected_dispatch(
            self.intent, reasons, replayed=replayed
        )
        return self.build(disp, reasons)

    def build(
        self, disp: Dispatch, reasons: tuple[str, ...]
    ) -> CoordinatorOutcome:
        """Assemble the immutable ``CoordinatorOutcome`` snapshot."""
        return CoordinatorOutcome(
            dispatch=disp,
            permit=self.adm.permit,
            parent=self.adm.parent,
            pins=self.adm.pins,
            reuse_match=self.adm.reuse_match,
            ticket=self.art.ticket,
            input_scope=self.art.input_scope,
            model_config=self.art.model_config,
            meta_written=self.io.meta_written,
            output_dir_created=self.io.output_dir_created,
            copy_written=self.io.copy_written,
            sent=self.io.sent,
            staged=self.stage.staged,
            forwarded=self.stage.forwarded,
            quarantined=self.stage.quarantined,
            reconciliation_required=self.stage.reconciliation_required,
            new_permit=self.io.new_permit,
            reservations=len(self.acct.reservation_ids),
            reservation_ids=tuple(self.acct.reservation_ids),
            released_reservation_ids=tuple(self.acct.released_ids),
            remote_result=self.art.remote_result,
            auth_generation=self.acct.auth_gen,
            maintenance_generation=self.acct.maint_gen,
            order_trace=tuple(self.trace),
            rejection_reasons=reasons,
        )


def check_maintenance_fence(
    tx: Tx,
    expected: int,
    *,
    hook: Any = None,
) -> tuple[bool, str]:
    """Check maintenance generation against persisted fence or hook."""
    if hook is not None:
        return hook(tx, expected)
    if tx is None:
        return False, "maintenance_fenced"
    result = check_persisted_fence(tx.conn, expected)
    return result.allowed, result.code


def _step_dedup(tx: Tx, state: _RunState) -> tuple[str, ...]:
    state.trace.append("dedup")
    intent = state.intent
    if intent.request is not None and intent.policy is not None:
        ensure_admission_schema(tx.conn)
        try:
            parent = accept(
                tx,
                intent.request,
                intent.policy,
                expected_maintenance_generation=(
                    intent.expected_maintenance_generation
                ),
            )
        except LedgerWriteBlockedError as exc:
            return (exc.code,)
        state.adm.parent = parent
        if parent.conflict or not parent.accepted:
            return parent.rejection_reasons or ("admission_rejected",)
        return ()
    if intent.parent is not None:
        stored = (
            get_parent(tx, intent.parent.id, intent.owner_id)
            if table_exists(tx.conn, "ge_parents")
            else None
        )
        state.adm.parent = stored or intent.parent
    return ()


def _step_pin_inputs(tx: Tx, state: _RunState) -> tuple[str, ...]:
    state.trace.append("pin_inputs")
    intent = state.intent
    parent = state.adm.parent
    if parent is None:
        return ()
    if intent.manifest is not None and not parent.manifest_locked:
        try:
            parent = lock_manifest(
                tx, parent.id, parent.owner_id, parent.version, intent.manifest
            )
        except LedgerWriteBlockedError as exc:
            return (exc.code,)
        state.adm.parent = parent
    try:
        require_manifest_locked(parent)
    except LedgerError as exc:
        return (exc.code,)
    if intent.refs:
        ensure_references_schema(tx.conn)
        pins = bind(tx, parent, intent.refs)
        state.adm.pins = pins
        if not pins.allowed or not pins.can_finish:
            return pins.rejection_reasons or ("input_pin_rejected",)
    return ()


def _step_reuse_check(
    tx: Tx, state: _RunState, opts: CoordinatorOptions
) -> tuple[bool, tuple[str, ...]]:
    state.trace.append("reuse_check")
    intent = state.intent
    parent = state.adm.parent
    if not opts.allow_reuse or parent is None:
        return False, ()
    if intent.reuse_spec is None and not intent.reuse_versions:
        return False, ()
    pins = state.adm.pins or Pins(
        allowed=True,
        pin_group_id=f"pin-{parent.id}",
        owner_id=parent.owner_id,
        parent_id=parent.id,
        pinned=(),
        copy_requests=(),
        can_finish=True,
        rejection_reasons=(),
    )
    match = reuse(
        parent,
        pins,
        intent.reuse_versions,
        tx=tx,
        spec=intent.reuse_spec,
        provenance=intent.reuse_provenance,
        is_replayed_request=intent.is_replayed_request,
        intent_text=intent.intent_summary,
        explicit_force_recompute=intent.force_recompute,
    )
    state.adm.reuse_match = match
    if match.hit or match.replayed:
        return True, match.reasons
    if match.needs_choice:
        return True, ("reuse_choice_required",)
    return False, ()


def _recheck_guards(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
) -> tuple[str, ...]:
    auth_gen, auth_errs = check_auth_generation(tx, state.intent, proof)
    state.acct.auth_gen = auth_gen
    bound_intent = (
        state.intent._replace(parent=state.adm.parent)
        if state.adm.parent is not None
        else state.intent
    )
    maint_gen, maint_errs = check_maintenance_generation(
        tx, bound_intent, proof, opts.maintenance_fence_check
    )
    state.acct.maint_gen = maint_gen
    return (*auth_errs, *maint_errs)


def _admit_and_approve_inputs(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
) -> tuple[str, ...]:
    intent = state.intent
    assert proof.view is not None and proof.platform_proof is not None
    assert proof.binding is not None
    state.trace.append("permit")
    live_map = (
        None if proof.resolve_live_mapping is not None else proof.live_mapping
    )
    permit = admit(
        proof.view,
        proof.platform_proof,
        proof.binding,
        options=AdmissionOptions(
            now=tx.now,
            authority=proof.authority,
            expected_owner_scope=proof.expected_owner_scope,
            live_mapping=live_map,
            requirement=proof.requirement,
            supervision_required=proof.supervision_required,
            supervision_status=proof.supervision_status,
            supervision_config=proof.supervision_config,
        ),
    )
    if not permit.allowed:
        return permit.rejection_reasons
    state.adm.permit = permit
    if proof.environment_profile is not None:
        scope = approve_inputs(
            permit,
            proof.input_materials,
            proof.data_destinations,
            proof.environment_profile,
            options=ApproveOptions(
                scope_id=f"scope-{intent.child_id}",
                now=tx.now,
            ),
        )
        state.art.input_scope = scope
        if not scope.allowed:
            return scope.rejection_reasons
    if intent.model_capability is not None:
        try:
            state.art.model_config = build_isolated_model_config(
                permit, intent.model_capability, tx.now
            )
        except (CapabilityTransferError, MaterialPolicyError) as exc:
            return (
                (
                    exc.code
                    if isinstance(exc, CapabilityTransferError)
                    else "secret_in_model_parameters"
                ),
            )
    return ()


def _step_permit_and_claim(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
) -> tuple[str, ...]:
    intent = state.intent
    state.trace.append("prebind_check")
    prebind_proof, pb_errs = validate_coordinator_prebind(
        PrebindCheckRequest(
            proof.view,
            proof.platform_proof,
            proof.binding,
            proof,
            tx.now,
            intent.required_capabilities,
        )
    )
    if prebind_proof is None or pb_errs:
        return pb_errs
    state.adm.prebind = prebind_proof
    if intent.timeout_projection is not None:
        try:
            validate_projection_integrity(intent.timeout_projection)
        except TimeBudgetError as exc:
            return (exc.code,)
    admit_errs = _admit_and_approve_inputs(tx, state, proof)
    if admit_errs:
        return admit_errs
    errs = _reserve_and_claim(tx, state, proof, opts)
    if not errs:
        state.io.new_permit = True
    return errs


def _reserve_and_claim(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
) -> tuple[str, ...]:
    intent = state.intent
    assert state.adm.permit is not None and proof.platform_proof is not None
    if intent.cause is None:
        return ("missing_resource_cause",)
    ensure_resources_schema(tx.conn)
    parent = state.adm.parent
    parent_id = parent.id if parent is not None else intent.parent_id
    child = Child(
        owner_id=intent.owner_id,
        parent_id=parent_id,
        child_id=intent.child_id,
        task_type=intent.task_type,
        environment_version=intent.environment_version,
        current_tier=intent.compute_resource,
        generation=state.adm.permit.generation or 1,
    )
    ticket = reserve(
        tx,
        child,
        intent.cause,
        proof.platform_proof,
        options=ReserveOptions(
            catalog=intent.tier_catalog,
            features=intent.input_features,
            authority=proof.authority,
            expected_owner_scope=proof.expected_owner_scope,
            platform_config=opts.platform_config,
        ),
    )
    state.art.ticket = ticket
    if not ticket.allowed:
        return ticket.rejection_reasons
    state.trace.append("reserve_capacity")
    claimed = claim(
        tx,
        ticket,
        state.adm.permit,
        options=DispatchClaimOptions(
            start_key=intent.start_key or state.adm.permit.start,
            controller_mode=proof.controller_mode,
            native_proof=proof.native_controller,
            bot_proof=proof.bot_controller,
            dual_controller_requested=proof.dual_controller_requested,
            cancel_requested=proof.cancel_requested,
            upstream_correction_active=proof.upstream_correction_active,
            expected_generation=(
                state.adm.permit.generation
                if state.adm.permit.generation is not None
                else 1
            ),
            workspace_root=intent.workspace_root,
            capacity_demand=intent.dispatch_demand,
            capacity_proof=proof.capacity_proof,
        ),
    )
    state.art.dispatch = claimed
    if not claimed.allowed:
        return claimed.rejection_reasons
    if intent.dispatch_demand is not None:
        alloc_id = lookup_demand_allocation_id(
            tx,
            intent.owner_id,
            parent_id,
            intent.dispatch_demand.demand_key,
        )
        if alloc_id is not None:
            state.acct.reservation_ids.append(alloc_id)
    return ()


def _abort_post_reserve(
    tx: Tx,
    state: _RunState,
    opts: CoordinatorOptions,
    errs: tuple[str, ...],
) -> tuple[str, ...]:
    disp_key = (
        state.art.dispatch.dispatch_key or ""
        if state.art.dispatch is not None
        else ""
    )
    resolver = (
        opts.side_effects.resolve_send_state
        if opts.side_effects is not None
        else None
    )
    if (
        resolver is None
        and not state.io.sent
        and not state.stage.reconciliation_required
    ):

        def _proven_unsent(_key: str) -> bool:
            return False

        resolver = _proven_unsent
    outcome = reconcile_post_reserve_correction(
        tx,
        dispatch_key=disp_key,
        reservation_ids=tuple(state.acct.reservation_ids),
        resolve_send_state=resolver,
        settle_unstarted=(
            not state.io.sent and not state.stage.reconciliation_required
        ),
    )
    if outcome.released_ids:
        released_set = set(outcome.released_ids)
        state.acct.reservation_ids = [
            rid
            for rid in state.acct.reservation_ids
            if rid not in released_set
        ]
    state.acct.released_ids.extend(outcome.released_ids)
    state.stage.reconciliation_required = (
        state.stage.reconciliation_required or outcome.reconciliation_required
    )
    return (*errs, *outcome.reasons)


def _execute_one_copy(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
    plan: CopyPlan,
) -> tuple[str, ...]:
    assert state.adm.parent is not None
    reserve_out = reserve_copy_need(
        tx,
        state.adm.parent,
        plan.copy_need,
        copy_bytes=plan.copy_bytes,
        copy_slot_key=plan.copy_slot_key,
        demand_key=plan.demand_key,
        proof=proof.capacity_proof,
    )
    if not reserve_out.allowed or reserve_out.allocation_id is None:
        return reserve_out.rejection_reasons or ("copy_capacity_denied",)
    state.acct.reservation_ids.append(reserve_out.allocation_id)
    errs = _recheck_guards(tx, state, proof, opts)
    if errs:
        return errs
    state.trace.append("copy_write")
    try:
        written = int(plan.write_fn())
    except OSError:
        settle_copy_need(
            tx,
            reserve_out.allocation_id,
            actual_written=None,
            succeeded=False,
            reason="copy_write_failed",
        )
        state.acct.reservation_ids.remove(reserve_out.allocation_id)
        return ("copy_write_failed",)
    settle_copy_need(
        tx, reserve_out.allocation_id, actual_written=written, succeeded=True
    )
    state.acct.reservation_ids.remove(reserve_out.allocation_id)
    state.io.copy_written = True
    return ()


def _run_copy_plans(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
) -> tuple[str, ...]:
    intent = state.intent
    if not intent.copy_plans:
        return ()
    if not intent.copy_writes_allowed or state.adm.parent is None:
        return _abort_post_reserve(
            tx, state, opts, ("copy_write_not_permitted",)
        )
    for plan in intent.copy_plans:
        errs = _recheck_guards(tx, state, proof, opts)
        if errs:
            return _abort_post_reserve(tx, state, opts, errs)
        copy_errs = _execute_one_copy(tx, state, proof, opts, plan)
        if copy_errs:
            return _abort_post_reserve(tx, state, opts, copy_errs)
    return ()


_EFFECT_CALLBACKS = EffectCallbacks(
    recheck_guards=_recheck_guards,
    abort_post_reserve=_abort_post_reserve,
    run_copy_plans=_run_copy_plans,
)


def _check_preconditions(
    tx: Tx, state: _RunState, opts: CoordinatorOptions
) -> tuple[bool, tuple[str, ...]]:
    intent = state.intent
    if opts.recovery_check is not None:
        ok, code = opts.recovery_check(tx, intent)
        if not ok:
            return False, (code or "recovery_check_blocked",)
    if opts.require_isolated_metadata:
        dest_errs = validate_isolated_metadata_destination(
            intent.metadata_destination
        )
        if dest_errs:
            return False, dest_errs
    overlapping, ov_errs = check_overlapping_dispatch(tx, intent)
    return (not overlapping), ov_errs


def _run_preflight_and_reuse(
    tx: Tx,
    state: _RunState,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
) -> CoordinatorOutcome | None:
    ok_pre, pre_errs = _check_preconditions(tx, state, opts)
    if not ok_pre:
        joined = "".join(pre_errs)
        return state.deny(
            pre_errs, replayed="overlap" in joined or "unknown" in joined
        )
    errs = _step_dedup(tx, state)
    if not errs and (
        state.adm.parent is not None
        and state.adm.parent.id != state.intent.parent_id
    ):
        p_ov, p_errs = check_overlapping_dispatch(
            tx, state.intent._replace(parent_id=state.adm.parent.id)
        )
        if p_ov:
            return state.deny(p_errs, replayed=True)
    if not errs:
        errs = _step_pin_inputs(tx, state)
    if not errs:
        bound_intent = (
            state.intent._replace(parent=state.adm.parent)
            if state.adm.parent is not None
            else state.intent
        )
        maint_gen, errs = check_maintenance_generation(
            tx, bound_intent, proof, opts.maintenance_fence_check
        )
        state.acct.maint_gen = maint_gen
    if errs:
        return state.deny(errs)
    reused, reuse_errs = _step_reuse_check(tx, state, opts)
    return state.deny(reuse_errs, replayed=True) if reused else None


def authorize_execution(
    tx: Tx,
    intent: Intent,
    proof: Proof,
    *,
    options: CoordinatorOptions | None = None,
) -> CoordinatorOutcome:
    """Run dedup, input pinning, reuse, admission, and guarded dispatch."""
    opts = options or CoordinatorOptions()
    state = _RunState(intent)
    early = _run_preflight_and_reuse(tx, state, proof, opts)
    if early is not None:
        return early
    guard_errs = _recheck_guards(tx, state, proof, opts)
    if guard_errs:
        return state.deny(guard_errs)
    claim_errs = _step_permit_and_claim(tx, state, proof, opts)
    if claim_errs:
        return state.deny(claim_errs)
    fx_errs = run_side_effects(tx, state, proof, opts, _EFFECT_CALLBACKS)
    disp = state.art.dispatch or empty_rejected_dispatch(intent, fx_errs)
    if fx_errs and state.art.dispatch is not None and not state.io.sent:
        disp = state.art.dispatch._replace(
            allowed=False, rejection_reasons=fx_errs
        )
    return state.build(disp, fx_errs)


def authorize(
    tx: Tx,
    intent: Intent,
    proof: Proof,
    *,
    options: CoordinatorOptions | None = None,
) -> Dispatch:
    """Authorize one GenomeAgent execution and return its ``Dispatch``."""
    return authorize_execution(tx, intent, proof, options=options).dispatch


def extract_coordinator_task_id(outcome: CoordinatorOutcome) -> str:
    """Return remote or reused logical task ID from a coordinator outcome."""
    remote = outcome.remote_result or {}
    return str(
        remote.get("id")
        or remote.get("task_id")
        or (
            outcome.reuse_match.new_logical_id
            if outcome.reuse_match is not None
            else ""
        )
        or ""
    )


def run_coordinator_context(
    geo_ctx: Mapping[str, Any],
    *,
    error_message: str = "coordinated submit rejected",
) -> tuple[CoordinatorOutcome, bool]:
    """Execute one entrypoint context through ``authorize_execution``."""
    with geo_ctx["tx_factory"]() as tx:
        outcome = authorize_execution(
            tx,
            geo_ctx["intent"],
            geo_ctx["proof"],
            options=geo_ctx.get("options"),
        )
    reused_hit = bool(outcome.reuse_match and outcome.reuse_match.hit)
    if not outcome.dispatch.allowed and not reused_hit:
        code = (
            outcome.rejection_reasons[0]
            if outcome.rejection_reasons
            else "dispatch_rejected"
        )
        raise CoordinatorError(code, error_message)
    return outcome, reused_hit


def verify_relay_final_binding(
    headers: Mapping[str, str] | None,
    *,
    owner_scope: str | None = None,
    isolated: bool = False,
    server_auth_generation: int | None = None,
    server_maintenance_generation: int | None = None,
) -> RelayBindingCheck:
    """Re-verify Relay final binding headers before upstream forward."""
    return check_relay_headers(
        headers,
        owner_scope=owner_scope,
        isolated=isolated,
        server_auth_generation=server_auth_generation,
        server_maintenance_generation=server_maintenance_generation,
    )


def _header_flag_isolated(headers: Mapping[str, str] | None) -> bool:
    if not headers:
        return False
    target = RELAY_ISOLATED_HEADER.lower()
    return any(
        k.lower() == target and v.strip() == "1" for k, v in headers.items()
    )


class _RelayClientBindingOptions(TypedDict, total=False):
    isolated: bool
    owner_scope: str | None
    server_auth_generation: int | None
    server_maintenance_generation: int | None


def _header_prebind_scope(headers: Mapping[str, str] | None) -> str | None:
    """Extract signed owner_scope from ``X-Phytomni-Prebind-Proof`` header."""
    if not headers:
        return None
    target = RELAY_PREBIND_HEADER.lower()
    raw = next(
        (val for key, val in headers.items() if key.lower() == target),
        None,
    )
    if raw is None:
        return None
    try:
        parsed = load_strict_json_bytes(raw.encode("utf-8"))
        return PrebindProof.from_dict(parsed).owner_scope
    except (UnicodeDecodeError, CanonicalJsonError, PlatformPrebindError):
        raise CoordinatorError(
            "invalid_prebind_proof",
            "malformed X-Phytomni-Prebind-Proof header",
            status_code=400,
        ) from None


def verify_relay_client_final_binding(
    relay_path: str,
    json_body: Any,
    extra_headers: Mapping[str, str] | None,
    **options: Unpack[_RelayClientBindingOptions],
) -> None:
    """Enforce final-binding checks on Relay ``analysis/tasks`` POSTs."""
    route_parts = [
        part for part in urlsplit(relay_path).path.split("/") if part
    ]
    if route_parts != ["analysis", "tasks"]:
        return
    body_map = json_body if isinstance(json_body, Mapping) else {}
    eff_isolated = (
        options.get("isolated", False)
        or _header_flag_isolated(extra_headers)
        or bool(body_map.get("isolated_execution"))
        or body_map.get("prebind_proof") is not None
    )
    eff_scope = options.get("owner_scope")
    if eff_scope is None and isinstance(body_map.get("owner_scope"), str):
        eff_scope = str(body_map["owner_scope"])
    if eff_scope is None and eff_isolated:
        eff_scope = _header_prebind_scope(extra_headers)
    check = check_relay_headers(
        extra_headers,
        owner_scope=eff_scope,
        isolated=eff_isolated,
        server_auth_generation=options.get("server_auth_generation"),
        server_maintenance_generation=options.get(
            "server_maintenance_generation"
        ),
    )
    if not check.allowed:
        raise CoordinatorError(
            check.code,
            "relay final binding rejected",
            status_code=check.status_code,
        )

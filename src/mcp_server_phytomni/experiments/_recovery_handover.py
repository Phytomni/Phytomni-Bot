# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Dual-host mutual exclusion, handover protocol, and split-brain guard."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row

from ._recovery_backup import (
    is_c5_exchange_pack,
    scan_backup_directory_safety,
)
from ._recovery_types import (
    RecoveryRow,
    RecoveryRows,
    add_costs,
    parse_cost_row,
    reject_blind_keys,
    reject_secret_keys,
    zero_cost,
)
from ._recovery_units import resume_units, validate_recovery_snapshot
from .budget import revoke_generation_permits
from .materials import validate_local_root
from .recording import (
    ExperimentError,
    fail,
    is_sequence,
    require_bool,
    require_int,
    require_str,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = ["handover"]

_HANDOVER_MODES: Final[frozenset[str]] = word_set(
    "normal emergency return_to_source"
)
_FORBIDDEN_APPROVAL_FLAGS: Final[frozenset[str]] = word_set(
    "allow_cross_host_test_flag approve_by_test bypass_approval "
    "cli_approve_cross_host force_handover skip_approval test_approved"
)
_APPROVED_HUMAN_CHANNELS: Final[frozenset[str]] = word_set(
    "human_operator ops_change_ticket"
)
_HUMAN_APPROVAL_KEYS: Final[frozenset[str]] = word_set(
    "approval_id approver_id approved_ts scope_digest experiment_id "
    "target_holder_ref approval_channel"
)
_ISOLATION_PROOF_KEYS: Final[frozenset[str]] = word_set(
    "proof_id source_holder_ref source_host_stopped network_isolated "
    "permits_revoked_verified verified_by verified_ts evidence_digest"
)
_POST_RECON_KEYS: Final[frozenset[str]] = word_set(
    "reconciliation_id snapshot_digest reconciled_after_ts witness_ref "
    "witness_manifest_sha256 post_snapshot_calls pending_in_flight_count "
    "reconciled_cost_delta"
)
_PROOF_REQ_HANDOVER: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo registry source_holder_ref "
    "source_process_identity source_generation target_holder_ref "
    "target_process_identity restore_root now_ts observed_versions"
)
_PROOF_ALL_HANDOVER: Final[frozenset[str]] = _PROOF_REQ_HANDOVER | word_set(
    "witness_records pause_order expected_input_digest expected_plan_digest "
    "expected_projection_digest mount_checker mode source_grant "
    "pending_in_flight_after_isolation human_approval isolation_proof "
    "post_snapshot_reconciliation source_workspace scope_verified "
    "current_pause_order_version"
)


@dataclass(frozen=True, slots=True)
class _TransferDetails:
    """Optional authority transfer details populated on completed handover."""

    source_cost: Mapping[str, Any] | None = None
    restored_cost: Mapping[str, Any] | None = None
    generation: int | None = None
    holder_ref: str | None = None
    grant: Row | None = None
    restore_root: str | None = None


@dataclass(frozen=True, slots=True)
class _HandoverOutcome:
    """Structured handover result payload converted to ``RecoveryRow``."""

    status: str
    may_send: bool
    may_resume: bool
    active_holders: int
    blocking_reasons: tuple[str, ...]
    unit_plan: RecoveryRows | None = None
    transfer: _TransferDetails | None = None


@dataclass(frozen=True, slots=True)
class _SourceClaim:
    """Source holder identity and optional grant claimed in handover proof."""

    source_holder: str
    source_proc: str
    source_generation: int
    source_grant: Row | None


@dataclass(frozen=True, slots=True)
class _HandoverEndpoint:
    """Validated partition and holder identities for one handover attempt."""

    exp_id: str
    exec_repo: str
    source: _SourceClaim
    target_holder: str
    target_proc: str
    safe_restore: Path


@dataclass(frozen=True, slots=True)
class _ParsedHandoverCtx:
    """Validated handover execution context extracted from snapshot/proof."""

    mode: str
    registry: Any
    snap: dict[str, Any]
    endpoint: _HandoverEndpoint
    now_ts: str
    pending_after_iso: int
    source_ws: Any


def _scan_forbidden_approval_flags(node: Any) -> None:
    """Reject any CLI or test flag trying to approve cross-host takeover."""
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Mapping):
            for key, val in cur.items():
                if str(key).lower() in _FORBIDDEN_APPROVAL_FLAGS:
                    fail(
                        "test_flag_approval_forbidden", "proof.human_approval"
                    )
                if key not in (
                    "registry",
                    "source_workspace",
                    "mount_checker",
                ):
                    stack.append(val)
        elif is_sequence(cur):
            stack.extend(cur)


def _outcome_to_row(out: _HandoverOutcome) -> RecoveryRow:
    """Convert ``_HandoverOutcome`` into a frozen ``RecoveryRow``."""
    plan = out.unit_plan
    tr = out.transfer or _TransferDetails()
    src_c = (
        dict(tr.source_cost)
        if tr.source_cost is not None
        else (dict(plan.source_cost) if plan is not None else zero_cost())
    )
    rst_c = (
        dict(tr.restored_cost) if tr.restored_cost is not None else dict(src_c)
    )
    return RecoveryRow(
        {
            "handover_status": out.status,
            "may_send": out.may_send,
            "may_resume": out.may_resume,
            "active_holders": out.active_holders,
            "blocking_reasons": out.blocking_reasons,
            "send_again": plan.send_again if plan is not None else (),
            "pending": plan.pending if plan is not None else (),
            "reconciled": plan.reconciled if plan is not None else (),
            "retrieved": plan.retrieved if plan is not None else (),
            "retry_eligible": plan.retry_eligible if plan is not None else (),
            "terminal": plan.terminal if plan is not None else (),
            "source_cost": src_c,
            "restored_cost": rst_c,
            "generation": tr.generation,
            "holder_ref": tr.holder_ref,
            "grant": dict(tr.grant) if tr.grant is not None else None,
            "restore_root": tr.restore_root,
            "units": tuple(plan) if plan is not None else (),
        }
    )


def _validate_human_approval(
    raw: Any, snap: Mapping[str, Any], target_holder: str
) -> list[str]:
    """Validate explicit human approval artifact; reject test/CLI flags."""
    if raw is None:
        return ["human_approval_required"]
    if not isinstance(raw, Mapping):
        fail("invalid_type", "proof.human_approval")
    plain = thaw_strict_json(raw, "proof.human_approval")
    validate_option_keys(
        plain,
        required=_HUMAN_APPROVAL_KEYS,
        allowed=_HUMAN_APPROVAL_KEYS,
        prefix="proof.human_approval",
    )
    channel = require_str(
        plain["approval_channel"], "proof.human_approval.approval_channel"
    )
    if channel not in _APPROVED_HUMAN_CHANNELS:
        fail("test_flag_approval_forbidden", "proof.human_approval")
    require_token(
        plain["approval_id"], "id", "proof.human_approval.approval_id"
    )
    require_token(
        plain["approver_id"], "id", "proof.human_approval.approver_id"
    )
    require_token(
        plain["approved_ts"], "ts", "proof.human_approval.approved_ts"
    )
    scope_dig = require_token(
        plain["scope_digest"], "sha256", "proof.human_approval.scope_digest"
    )
    reasons: list[str] = []
    if plain["experiment_id"] != snap["experiment_id"]:
        reasons.append("approval_experiment_mismatch")
    if plain["target_holder_ref"] != target_holder:
        reasons.append("approval_target_mismatch")
    if scope_dig != snap["snapshot_digest"]:
        reasons.append("approval_scope_mismatch")
    return reasons


def _validate_isolation_proof(
    raw: Any, source_holder: str, target_holder: str
) -> list[str]:
    """Validate independent source-host isolation proof."""
    if raw is None:
        return ["isolation_proof_required"]
    if not isinstance(raw, Mapping):
        fail("invalid_type", "proof.isolation_proof")
    plain = thaw_strict_json(raw, "proof.isolation_proof")
    validate_option_keys(
        plain,
        required=_ISOLATION_PROOF_KEYS,
        allowed=_ISOLATION_PROOF_KEYS,
        prefix="proof.isolation_proof",
    )
    require_token(plain["proof_id"], "id", "proof.isolation_proof.proof_id")
    src = require_token(
        plain["source_holder_ref"],
        "id",
        "proof.isolation_proof.source_holder_ref",
    )
    verifier = require_token(
        plain["verified_by"], "id", "proof.isolation_proof.verified_by"
    )
    require_token(
        plain["verified_ts"], "ts", "proof.isolation_proof.verified_ts"
    )
    require_token(
        plain["evidence_digest"],
        "sha256",
        "proof.isolation_proof.evidence_digest",
    )
    stopped = require_bool(
        plain["source_host_stopped"],
        "proof.isolation_proof.source_host_stopped",
    )
    net_iso = require_bool(
        plain["network_isolated"], "proof.isolation_proof.network_isolated"
    )
    rev_ok = require_bool(
        plain["permits_revoked_verified"],
        "proof.isolation_proof.permits_revoked_verified",
    )
    reasons: list[str] = []
    if src != source_holder:
        reasons.append("isolation_source_mismatch")
    if verifier in (source_holder, target_holder):
        reasons.append("isolation_verifier_not_independent")
    if not (stopped or net_iso):
        reasons.append("source_not_isolated")
    if not rev_ok:
        reasons.append("permits_revocation_unverified")
    return reasons


def _validate_post_snapshot_recon(
    raw: Any, snap: Mapping[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """Validate post-snapshot call reconciliation and cost delta."""
    if raw is None:
        return ["post_snapshot_reconciliation_required"], zero_cost()
    if not isinstance(raw, Mapping):
        fail("invalid_type", "proof.post_snapshot_reconciliation")
    plain = thaw_strict_json(raw, "proof.post_snapshot_reconciliation")
    validate_option_keys(
        plain,
        required=_POST_RECON_KEYS,
        allowed=_POST_RECON_KEYS,
        prefix="proof.post_snapshot_reconciliation",
    )
    require_token(
        plain["reconciliation_id"],
        "id",
        "proof.post_snapshot_reconciliation.reconciliation_id",
    )
    dig = require_token(
        plain["snapshot_digest"],
        "sha256",
        "proof.post_snapshot_reconciliation.snapshot_digest",
    )
    rec_ts = require_token(
        plain["reconciled_after_ts"],
        "ts",
        "proof.post_snapshot_reconciliation.reconciled_after_ts",
    )
    require_token(
        plain["witness_ref"],
        "id",
        "proof.post_snapshot_reconciliation.witness_ref",
    )
    require_token(
        plain["witness_manifest_sha256"],
        "sha256",
        "proof.post_snapshot_reconciliation.witness_manifest_sha256",
    )
    if not is_sequence(plain["post_snapshot_calls"]):
        fail(
            "invalid_type",
            "proof.post_snapshot_reconciliation.post_snapshot_calls",
        )
    pending_cnt = require_int(
        plain["pending_in_flight_count"],
        "proof.post_snapshot_reconciliation.pending_in_flight_count",
        minimum=0,
    )
    delta = parse_cost_row(
        plain["reconciled_cost_delta"],
        "proof.post_snapshot_reconciliation.reconciled_cost_delta",
    )
    reasons: list[str] = []
    if dig != snap["snapshot_digest"]:
        reasons.append("reconciliation_snapshot_mismatch")
    if rec_ts < str(snap["created_ts"]):
        reasons.append("reconciliation_predates_snapshot")
    if pending_cnt > 0:
        reasons.append("in_flight_unreconciled")
    return reasons, delta


def _require_registry_methods(registry: Any) -> None:
    """Ensure independent authority registry provides handover primitives."""
    if registry is None:
        fail("authority_provider_required", "proof.registry")
    for name in (
        "lookup_partition",
        "halt_dispatch",
        "revoke_permits",
        "confirm_in_flight_cleared",
        "transfer_holder",
        "issue_grant",
        "active_holder_count",
        "claim_backup_activation",
    ):
        if not callable(getattr(registry, name, None)):
            fail("invalid_type", "proof.registry")


def _validate_restore_root(
    proof: Mapping[str, Any],
    snap: Mapping[str, Any],
    source_ws: Any,
    mount_checker: Any,
) -> Path:
    """Validate restore root is local, safe, and distinct without mkdir."""
    restore_path = Path(
        require_str(proof["restore_root"], "proof.restore_root")
    )
    safe_restore = validate_local_root(
        restore_path,
        err_path="proof.restore_root",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    restore_real = os.path.realpath(str(safe_restore))
    raw_broot = snap.get("backup_root")
    if isinstance(raw_broot, str) and (
        os.path.realpath(raw_broot) == restore_real
    ):
        fail("restore_root_not_distinct", "proof.restore_root")
    ws_root = getattr(source_ws, "root", None)
    if isinstance(ws_root, (str, Path)) and (
        os.path.realpath(str(ws_root)) == restore_real
    ):
        fail("restore_root_not_distinct", "proof.restore_root")
    if safe_restore.exists():
        scan_backup_directory_safety(safe_restore, mount_checker=mount_checker)
    return safe_restore


def _parse_handover_ctx(snapshot: Row, proof: Any) -> _ParsedHandoverCtx:
    """Validate closed handover proof, registry, snapshot, and restore root."""
    if not isinstance(proof, Mapping):
        fail("invalid_type", "proof")
    _scan_forbidden_approval_flags(proof)
    skip = frozenset({"registry", "source_workspace", "mount_checker"})
    reject_secret_keys(proof, "proof", skip_keys=skip)
    reject_blind_keys(proof, "proof", skip_keys=skip)
    validate_option_keys(
        proof,
        required=_PROOF_REQ_HANDOVER,
        allowed=_PROOF_ALL_HANDOVER,
        prefix="proof",
    )
    raw_mode = proof.get("mode", "normal")
    if not isinstance(raw_mode, str) or raw_mode not in _HANDOVER_MODES:
        fail("invalid_value", "proof.mode")
    registry = proof["registry"]
    _require_registry_methods(registry)
    mount_checker = proof.get("mount_checker")
    snap = validate_recovery_snapshot(snapshot, mount_checker=mount_checker)
    raw_grant = proof.get("source_grant")
    if raw_grant is not None and not isinstance(raw_grant, Mapping):
        fail("invalid_type", "proof.source_grant")
    source_ws = proof.get("source_workspace")
    safe_restore = _validate_restore_root(
        proof, snap, source_ws, mount_checker
    )
    source_claim = _SourceClaim(
        source_holder=require_token(
            proof["source_holder_ref"], "id", "proof.source_holder_ref"
        ),
        source_proc=require_token(
            proof["source_process_identity"],
            "id",
            "proof.source_process_identity",
        ),
        source_generation=require_int(
            proof["source_generation"], "proof.source_generation", minimum=1
        ),
        source_grant=raw_grant,
    )
    endpoint = _HandoverEndpoint(
        exp_id=str(snap["experiment_id"]),
        exec_repo=str(snap["executor_repo"]),
        source=source_claim,
        target_holder=require_token(
            proof["target_holder_ref"], "id", "proof.target_holder_ref"
        ),
        target_proc=require_token(
            proof["target_process_identity"],
            "id",
            "proof.target_process_identity",
        ),
        safe_restore=safe_restore,
    )
    return _ParsedHandoverCtx(
        mode=raw_mode,
        registry=registry,
        snap=snap,
        endpoint=endpoint,
        now_ts=require_token(proof["now_ts"], "ts", "proof.now_ts"),
        pending_after_iso=require_int(
            proof.get("pending_in_flight_after_isolation", 0),
            "proof.pending_in_flight_after_isolation",
            minimum=0,
        ),
        source_ws=source_ws,
    )


def _verify_source_matches_live(
    ctx: _ParsedHandoverCtx, live_rec: Mapping[str, Any]
) -> None:
    """Enforce exact snapshot, proof, source_grant, and live holder binding."""
    ep = ctx.endpoint
    src = ep.source
    live_gen = int(live_rec["generation"])
    if int(ctx.snap["generation"]) != src.source_generation or (
        src.source_generation != live_gen
    ):
        fail("stale_generation", "proof.source_generation")
    live_holder = str(live_rec["holder_ref"])
    if (
        str(ctx.snap["holder_ref"]) != src.source_holder
        or src.source_holder != live_holder
    ):
        fail("holder_mismatch", "proof.source_holder_ref")
    live_proc = str(live_rec["process_identity"])
    if src.source_proc != live_proc:
        fail("process_identity_mismatch", "proof.source_process_identity")
    if src.source_grant is not None:
        g = src.source_grant
        g_gen = g.get("generation")
        gen_ok = (
            not isinstance(g_gen, bool)
            and isinstance(g_gen, int)
            and g_gen == src.source_generation
        )
        grant_ok = (
            g.get("experiment_id") == ep.exp_id
            and g.get("executor_repo") == ep.exec_repo
            and gen_ok
            and g.get("holder_ref") == src.source_holder
            and g.get("process_identity") == src.source_proc
        )
        if not grant_ok:
            fail("source_grant_mismatch", "proof.source_grant")
    if ep.target_proc == live_proc:
        fail(
            "process_identity_reuse_forbidden", "proof.target_process_identity"
        )


def _freeze_and_revoke_old(
    ctx: _ParsedHandoverCtx,
    live_rec: Mapping[str, Any],
    reason: str,
) -> int:
    """Halt old generation and revoke its permits in registry and workspace."""
    ep = ctx.endpoint
    gen = int(live_rec["generation"])
    if str(live_rec["state"]) == "active":
        ctx.registry.halt_dispatch(
            ep.exp_id, ep.exec_repo, generation=gen, reason=reason
        )
    if ctx.source_ws is not None:
        with contextlib.suppress(ExperimentError):
            revoke_generation_permits(
                ctx.source_ws, generation=gen, reason=reason
            )
        with contextlib.suppress(ExperimentError):
            ctx.source_ws.halt_intake(reason)
    if not bool(live_rec.get("permits_revoked", False)):
        ctx.registry.revoke_permits(ep.exp_id, ep.exec_repo, generation=gen)
    return gen


def _check_emergency_gate(
    ctx: _ParsedHandoverCtx, proof: Mapping[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """Verify all three independent emergency takeover requirements."""
    if ctx.mode != "emergency":
        return [], zero_cost()
    ep = ctx.endpoint
    reasons = _validate_human_approval(
        proof.get("human_approval"), ctx.snap, ep.target_holder
    )
    reasons.extend(
        _validate_isolation_proof(
            proof.get("isolation_proof"),
            ep.source.source_holder,
            ep.target_holder,
        )
    )
    recon_reasons, delta = _validate_post_snapshot_recon(
        proof.get("post_snapshot_reconciliation"), ctx.snap
    )
    reasons.extend(recon_reasons)
    return sorted(set(reasons)), delta


def _transfer_authority(
    ctx: _ParsedHandoverCtx,
    live_rec: Mapping[str, Any],
    unit_plan: RecoveryRows,
    cost_delta: Mapping[str, Any],
) -> RecoveryRow:
    """Execute claim -> mkdir -> freeze -> revoke -> clear -> transfer."""
    ep = ctx.endpoint
    claimed = ctx.registry.claim_backup_activation(
        ep.exp_id,
        ep.exec_repo,
        backup_key=str(ctx.snap["backup_id"]),
        holder_ref=ep.target_holder,
    )
    if not claimed:
        return _outcome_to_row(
            _HandoverOutcome(
                status="quarantined",
                may_send=False,
                may_resume=False,
                active_holders=ctx.registry.active_holder_count(
                    ep.exp_id, ep.exec_repo
                ),
                blocking_reasons=("duplicate_backup_activation",),
                unit_plan=unit_plan,
            )
        )
    ep.safe_restore.mkdir(parents=True, exist_ok=True, mode=0o700)
    reason_map = {
        "emergency": "emergency_handover",
        "return_to_source": "return_to_source_handover",
        "normal": "normal_handover",
    }
    live_gen = _freeze_and_revoke_old(ctx, live_rec, reason_map[ctx.mode])
    ctx.registry.confirm_in_flight_cleared(
        ep.exp_id,
        ep.exec_repo,
        generation=live_gen,
        reconciled_count=len(unit_plan),
    )
    new_rec = ctx.registry.transfer_holder(
        ep.exp_id,
        ep.exec_repo,
        ep.target_holder,
        ep.target_proc,
        expected_generation=live_gen,
        valid_from_ts=live_rec.get("valid_from_ts"),
        valid_until_ts=live_rec.get("valid_until_ts"),
        updated_ts=ctx.now_ts,
    )
    new_grant = ctx.registry.issue_grant(ep.exp_id, ep.exec_repo)
    return _outcome_to_row(
        _HandoverOutcome(
            status="completed",
            may_send=True,
            may_resume=True,
            active_holders=ctx.registry.active_holder_count(
                ep.exp_id, ep.exec_repo
            ),
            blocking_reasons=(),
            unit_plan=unit_plan,
            transfer=_TransferDetails(
                source_cost=unit_plan.source_cost,
                restored_cost=add_costs(unit_plan.source_cost, cost_delta),
                generation=int(new_rec["generation"]),
                holder_ref=ep.target_holder,
                grant=new_grant,
                restore_root=str(ep.safe_restore),
            ),
        )
    )


def _quarantine_if_replayed(
    ctx: _ParsedHandoverCtx, unit_plan: RecoveryRows
) -> RecoveryRow | None:
    """Quarantine both sides immediately when a claimed backup replays."""
    ep = ctx.endpoint
    is_act = getattr(ctx.registry, "is_backup_activated", None)
    bkey = str(ctx.snap["backup_id"])
    if callable(is_act) and is_act(ep.exp_id, ep.exec_repo, backup_key=bkey):
        ctx.registry.claim_backup_activation(
            ep.exp_id,
            ep.exec_repo,
            backup_key=bkey,
            holder_ref=ep.target_holder,
        )
        return _outcome_to_row(
            _HandoverOutcome(
                status="quarantined",
                may_send=False,
                may_resume=False,
                active_holders=ctx.registry.active_holder_count(
                    ep.exp_id, ep.exec_repo
                ),
                blocking_reasons=("duplicate_backup_activation",),
                unit_plan=unit_plan,
            )
        )
    return None


def _execute_handover_gates(
    ctx: _ParsedHandoverCtx,
    proof: Mapping[str, Any],
    live_rec: Mapping[str, Any],
    unit_plan: RecoveryRows,
) -> RecoveryRow:
    """Enforce replay, source binding, emergency, and pending gates."""
    ep = ctx.endpoint
    replayed = _quarantine_if_replayed(ctx, unit_plan)
    if replayed is not None:
        return replayed
    _verify_source_matches_live(ctx, live_rec)
    emerg_reasons, cost_delta = _check_emergency_gate(ctx, proof)
    if emerg_reasons:
        return _outcome_to_row(
            _HandoverOutcome(
                status="blocked",
                may_send=False,
                may_resume=False,
                active_holders=ctx.registry.active_holder_count(
                    ep.exp_id, ep.exec_repo
                ),
                blocking_reasons=tuple(emerg_reasons),
                unit_plan=unit_plan,
            )
        )
    if ctx.pending_after_iso > 0:
        _freeze_and_revoke_old(ctx, live_rec, "pending_in_flight_blocked")
        return _outcome_to_row(
            _HandoverOutcome(
                status="blocked",
                may_send=False,
                may_resume=False,
                active_holders=ctx.registry.active_holder_count(
                    ep.exp_id, ep.exec_repo
                ),
                blocking_reasons=("in_flight_unreconciled",),
                unit_plan=unit_plan,
            )
        )
    return _transfer_authority(ctx, live_rec, unit_plan, cost_delta)


def handover(snapshot: Row, proof: Row) -> RecoveryRow:
    """Execute fail-closed single-holder handover with split-brain mutex."""
    if is_c5_exchange_pack(snapshot):
        return _outcome_to_row(
            _HandoverOutcome(
                status="rejected",
                may_send=False,
                may_resume=False,
                active_holders=0,
                blocking_reasons=("c5_pack_not_resumable",),
            )
        )
    ctx = _parse_handover_ctx(snapshot, proof)
    ep = ctx.endpoint
    unit_plan = resume_units(snapshot, proof)
    if not unit_plan.may_resume:
        return _outcome_to_row(
            _HandoverOutcome(
                status="rejected",
                may_send=False,
                may_resume=False,
                active_holders=ctx.registry.active_holder_count(
                    ep.exp_id, ep.exec_repo
                ),
                blocking_reasons=tuple(unit_plan.blocking_reasons),
                unit_plan=unit_plan,
            )
        )
    live_rec = ctx.registry.lookup_partition(ep.exp_id, ep.exec_repo)
    if live_rec is None:
        fail("authority_not_registered", "authority.partition")
    if str(live_rec["state"]) == "quarantined":
        return _outcome_to_row(
            _HandoverOutcome(
                status="quarantined",
                may_send=False,
                may_resume=False,
                active_holders=0,
                blocking_reasons=("authority_quarantined",),
                unit_plan=unit_plan,
            )
        )
    return _execute_handover_gates(ctx, proof, live_rec, unit_plan)

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pre-recovery verification and deterministic unit resume classification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import SCHEMA_VERSION, Row

from ._recovery_backup import (
    is_c5_exchange_pack,
    verify_backup_db_entry,
    verify_material_manifest_on_disk,
    verify_recovery_seal,
)
from ._recovery_guard import check_holder_boundary
from ._recovery_types import (
    RECOVERY_PROTOCOL_VERSION,
    RECOVERY_SNAPSHOT_KIND,
    RecoveryRow,
    RecoveryRows,
    parse_cost_row,
    parse_version_lock,
    reject_blind_keys,
    reject_secret_keys,
    zero_cost,
)
from .recording import (
    fail,
    is_sequence,
    opt_token,
    require_bool,
    require_int,
    require_str,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = ["resume_units", "validate_recovery_snapshot"]

_SNAP_REQ: Final[frozenset[str]] = word_set(
    "schema_version protocol_version snapshot_kind experiment_id "
    "executor_repo batch_id plan_digest projection_digest generation "
    "holder_ref created_ts backup_method raw_live_copy contains_credentials "
    "version_lock budget_state source_cost material_manifest units backup_id "
    "snapshot_digest recovery_seal_sha256"
)
_SNAP_ALL: Final[frozenset[str]] = _SNAP_REQ | word_set(
    "backup_root workspace_db input_digest original_deadline_ts "
    "graph_checkpoint graph_db"
)
_PROOF_REQ: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo now_ts observed_versions"
)
_PROOF_ALL: Final[frozenset[str]] = _PROOF_REQ | word_set(
    "witness_records pause_order expected_input_digest expected_plan_digest "
    "expected_projection_digest mount_checker mode registry source_grant "
    "source_holder_ref source_process_identity source_generation "
    "target_holder_ref target_process_identity restore_root "
    "pending_in_flight_after_isolation human_approval isolation_proof "
    "post_snapshot_reconciliation source_workspace scope_verified "
    "current_pause_order_version"
)
_BUDGET_KEYS: Final[frozenset[str]] = word_set(
    "turn_tool_cap scenario_tool_cap used_tool_calls pending_tool_calls "
    "used_turns max_turns"
)
_UNIT_REQ: Final[frozenset[str]] = word_set(
    "experiment_id cell_id turn_id run_id stage_id work_unit_id unit_label "
    "state dispatch_id input_digest attempt_count max_business_attempts "
    "counts_against_tool_budget saved_result_digest committed allow_retry "
    "cost"
)
_WITNESS_REQ: Final[frozenset[str]] = word_set(
    "dispatch_id send_count dispatch_confirmation"
)
_WITNESS_ALL: Final[frozenset[str]] = _WITNESS_REQ | word_set(
    "committed receipt_digest"
)
_UNIT_STATES: Final[frozenset[str]] = word_set(
    "interrupted_reserved reserved interrupted_sent_no_receipt "
    "sent_without_receipt pending_unknown unknown "
    "interrupted_committed_unacked committed_unacknowledged succeeded failed"
)
_PROVED_UNSENT_CONFS: Final[frozenset[str]] = word_set(
    "proved_unsent confirmed_not_sent"
)
_PENDING_STATES: Final[frozenset[str]] = word_set(
    "interrupted_sent_no_receipt sent_without_receipt pending_unknown unknown"
)
_COMMITTED_UNACKED_STATES: Final[frozenset[str]] = word_set(
    "interrupted_committed_unacked committed_unacknowledged"
)
_EXECUTORS: Final[frozenset[str]] = word_set("bot manuscript")


@dataclass(frozen=True, slots=True)
class _EvalLimits:
    """Original budget, turn, and deadline rules preserved on recovery."""

    deadline_expired: bool
    remaining_tool_budget: int
    turns_remaining: bool


def _rejected_rows(
    reason: str,
    *,
    source_cost: Mapping[str, Any] | None = None,
    version_check: RecoveryRow | None = None,
) -> RecoveryRows:
    """Return an empty non-resumable ``RecoveryRows`` result."""
    cost = dict(source_cost) if source_cost is not None else zero_cost()
    return RecoveryRows(
        (),
        meta={
            "may_resume": False,
            "may_send": False,
            "send_again": (),
            "pending": (),
            "reconciled": (),
            "retrieved": (),
            "retry_eligible": (),
            "terminal": (),
            "source_cost": cost,
            "restored_cost": cost,
            "blocking_reasons": (reason,),
            "version_check": version_check,
        },
    )


def _parse_budget_state(raw: Any) -> dict[str, int]:
    """Validate frozen original budget state without resetting caps."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "snapshot.budget_state")
    plain = thaw_strict_json(raw, "snapshot.budget_state")
    validate_option_keys(
        plain,
        required=_BUDGET_KEYS,
        allowed=_BUDGET_KEYS,
        prefix="snapshot.budget_state",
    )
    out = {
        k: require_int(plain[k], f"snapshot.budget_state.{k}", minimum=0)
        for k in _BUDGET_KEYS
        if k != "max_turns"
    }
    out["max_turns"] = require_int(
        plain["max_turns"], "snapshot.budget_state.max_turns", minimum=1
    )
    return out


def _parse_witness_map(raw: Any) -> dict[str, dict[str, Any]]:
    """Index independent witness records by ``dispatch_id``."""
    if raw is None:
        return {}
    if not is_sequence(raw):
        fail("invalid_type", "proof.witness_records")
    by_disp: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw):
        ep = f"proof.witness_records[{idx}]"
        if not isinstance(entry, Mapping):
            fail("invalid_type", ep)
        plain = thaw_strict_json(entry, ep)
        validate_option_keys(
            plain, required=_WITNESS_REQ, allowed=_WITNESS_ALL, prefix=ep
        )
        did = require_token(plain["dispatch_id"], "id", f"{ep}.dispatch_id")
        if did in by_disp:
            fail("duplicate_key", f"{ep}.dispatch_id")
        by_disp[did] = {
            "dispatch_id": did,
            "send_count": require_int(
                plain["send_count"], f"{ep}.send_count", minimum=0
            ),
            "dispatch_confirmation": require_token(
                plain["dispatch_confirmation"],
                "reason",
                f"{ep}.dispatch_confirmation",
            ),
            "committed": require_bool(
                plain.get("committed", False), f"{ep}.committed"
            ),
            "receipt_digest": opt_token(
                plain.get("receipt_digest"), "sha256", f"{ep}.receipt_digest"
            ),
        }
    return by_disp


@dataclass(slots=True)
class _ParentRegistry:
    """Hierarchical parent-chain consistency maps across snapshot units."""

    turns: dict[str, str]
    runs: dict[str, tuple[str, str]]
    stages: dict[str, tuple[str, str, str]]


def _check_parent_chain(
    plain: Mapping[str, Any], ep: str, parents: _ParentRegistry
) -> None:
    """Verify strict cell -> turn -> run -> stage parent-chain integrity."""
    cid = str(plain["cell_id"])
    tid = str(plain["turn_id"])
    rid = str(plain["run_id"])
    sid = str(plain["stage_id"])
    prev_t = parents.turns.setdefault(tid, cid)
    if prev_t != cid:
        fail("parent_mismatch", f"{ep}.turn_id")
    prev_r = parents.runs.setdefault(rid, (cid, tid))
    if prev_r != (cid, tid):
        fail("parent_mismatch", f"{ep}.run_id")
    prev_s = parents.stages.setdefault(sid, (cid, tid, rid))
    if prev_s != (cid, tid, rid):
        fail("parent_mismatch", f"{ep}.stage_id")


def _parse_single_unit(
    item: Any,
    ep: str,
    expected_exp_id: str,
    seen: tuple[set[str], set[str]],
    parents: _ParentRegistry,
) -> dict[str, Any]:
    """Validate one closed unit record, parent chain, and state flags."""
    if not isinstance(item, Mapping):
        fail("invalid_type", ep)
    plain = thaw_strict_json(item, ep)
    validate_option_keys(
        plain, required=_UNIT_REQ, allowed=_UNIT_REQ, prefix=ep
    )
    if (
        require_token(plain["experiment_id"], "id", f"{ep}.experiment_id")
        != expected_exp_id
    ):
        fail("parent_mismatch", f"{ep}.experiment_id")
    for id_key in (
        "cell_id",
        "turn_id",
        "run_id",
        "stage_id",
        "work_unit_id",
        "unit_label",
        "dispatch_id",
    ):
        require_token(plain[id_key], "id", f"{ep}.{id_key}")
    _check_parent_chain(plain, ep, parents)
    uid, did = str(plain["work_unit_id"]), str(plain["dispatch_id"])
    seen_units, seen_dispatches = seen
    if uid in seen_units:
        fail("duplicate_key", f"{ep}.work_unit_id")
    if did in seen_dispatches:
        fail("duplicate_key", f"{ep}.dispatch_id")
    seen_units.add(uid)
    seen_dispatches.add(did)
    st = plain["state"]
    if not isinstance(st, str) or st not in _UNIT_STATES:
        fail("invalid_value", f"{ep}.state")
    require_token(plain["input_digest"], "sha256", f"{ep}.input_digest")
    plain["attempt_count"] = require_int(
        plain["attempt_count"], f"{ep}.attempt_count", minimum=0
    )
    plain["max_business_attempts"] = require_int(
        plain["max_business_attempts"],
        f"{ep}.max_business_attempts",
        minimum=1,
    )
    plain["counts_against_tool_budget"] = require_bool(
        plain["counts_against_tool_budget"],
        f"{ep}.counts_against_tool_budget",
    )
    plain["saved_result_digest"] = opt_token(
        plain["saved_result_digest"], "sha256", f"{ep}.saved_result_digest"
    )
    plain["committed"] = require_bool(plain["committed"], f"{ep}.committed")
    if st in ("interrupted_reserved", "reserved") and plain["committed"]:
        fail("inconsistent_unit_state", f"{ep}.committed")
    plain["allow_retry"] = require_bool(
        plain["allow_retry"], f"{ep}.allow_retry"
    )
    plain["cost"] = parse_cost_row(plain["cost"], f"{ep}.cost")
    return plain


def _parse_units(
    raw_units: Any, expected_exp_id: str
) -> tuple[dict[str, Any], ...]:
    """Validate closed unit records and parent-chain identity integrity."""
    if not is_sequence(raw_units):
        fail("invalid_type", "snapshot.units")
    seen: tuple[set[str], set[str]] = (set(), set())
    parents = _ParentRegistry(turns={}, runs={}, stages={})
    return tuple(
        _parse_single_unit(
            item, f"snapshot.units[{idx}]", expected_exp_id, seen, parents
        )
        for idx, item in enumerate(raw_units)
    )


def _verify_snapshot_backup_files(
    plain: Mapping[str, Any], mount_checker: Any
) -> None:
    """Verify materials and backed-up SQLite workspace & graph DBs."""
    manifest = plain["material_manifest"]
    if not is_sequence(manifest):
        fail("invalid_type", "snapshot.material_manifest")
    raw_broot = plain.get("backup_root")
    ws_db = plain.get("workspace_db")
    graph_db = plain.get("graph_db")
    if raw_broot is None:
        if manifest or ws_db is not None or graph_db is not None:
            fail("backup_dir_missing", "snapshot.backup_root")
        return
    broot = Path(require_str(raw_broot, "snapshot.backup_root"))
    verify_material_manifest_on_disk(
        broot, manifest, mount_checker=mount_checker
    )
    if ws_db is None:
        fail("missing_field", "snapshot.workspace_db")
    verify_backup_db_entry(
        broot,
        ws_db,
        err_path="snapshot.workspace_db",
        required_tables=("workspace_meta", "budget_permits", "usage_ledger"),
        mount_checker=mount_checker,
    )
    if graph_db is not None:
        verify_backup_db_entry(
            broot,
            graph_db,
            err_path="snapshot.graph_db",
            required_tables=("checkpoints",),
            mount_checker=mount_checker,
        )


def validate_recovery_snapshot(
    snapshot: Any, *, mount_checker: Any = None
) -> dict[str, Any]:
    """Validate closed recovery snapshot, seal, backup method, and files."""
    if not isinstance(snapshot, Mapping):
        fail("invalid_type", "snapshot")
    reject_secret_keys(snapshot, "snapshot")
    reject_blind_keys(snapshot, "snapshot")
    plain = thaw_strict_json(snapshot, "snapshot")
    validate_option_keys(
        plain, required=_SNAP_REQ, allowed=_SNAP_ALL, prefix="snapshot"
    )
    sv = plain["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", "snapshot.schema_version")
    if plain["protocol_version"] != RECOVERY_PROTOCOL_VERSION:
        fail("invalid_protocol_version", "snapshot.protocol_version")
    if plain["snapshot_kind"] != RECOVERY_SNAPSHOT_KIND:
        fail("c5_pack_not_resumable", "snapshot.snapshot_kind")
    if require_bool(
        plain["contains_credentials"], "snapshot.contains_credentials"
    ):
        fail("credentials_forbidden", "snapshot.contains_credentials")
    if (
        require_bool(plain["raw_live_copy"], "snapshot.raw_live_copy")
        or plain["backup_method"] != "sqlite_backup_api"
    ):
        fail("raw_live_copy_forbidden", "snapshot.backup_method")
    exec_repo = plain["executor_repo"]
    if not isinstance(exec_repo, str) or exec_repo not in _EXECUTORS:
        fail("invalid_executor", "snapshot.executor_repo")
    exp_id = require_token(
        plain["experiment_id"], "id", "snapshot.experiment_id"
    )
    require_token(plain["batch_id"], "id", "snapshot.batch_id")
    require_token(plain["plan_digest"], "sha256", "snapshot.plan_digest")
    require_token(
        plain["projection_digest"], "sha256", "snapshot.projection_digest"
    )
    require_int(plain["generation"], "snapshot.generation", minimum=1)
    require_token(plain["holder_ref"], "id", "snapshot.holder_ref")
    require_token(plain["created_ts"], "ts", "snapshot.created_ts")
    opt_token(plain.get("input_digest"), "sha256", "snapshot.input_digest")
    opt_token(
        plain.get("original_deadline_ts"),
        "ts",
        "snapshot.original_deadline_ts",
    )
    plain["version_lock"] = parse_version_lock(
        plain["version_lock"], "snapshot.version_lock"
    )
    plain["budget_state"] = _parse_budget_state(plain["budget_state"])
    plain["source_cost"] = parse_cost_row(
        plain["source_cost"], "snapshot.source_cost"
    )
    plain["units"] = _parse_units(plain["units"], exp_id)
    verify_recovery_seal(snapshot)
    _verify_snapshot_backup_files(plain, mount_checker)
    return plain


def _decide_reserved_action(
    unit: Mapping[str, Any],
    wit: Mapping[str, Any] | None,
    can_attempt: bool,
) -> tuple[str, bool, int, int | None, str]:
    """Classify reserved/interrupted-reserved units using witness proof."""
    proved_zero = (
        wit is not None
        and int(wit["send_count"]) == 0
        and str(wit["dispatch_confirmation"]) in _PROVED_UNSENT_CONFS
    )
    if not proved_zero:
        return "pending", False, 0, None, "unsent_not_independently_proved"
    if can_attempt and int(unit["attempt_count"]) <= int(
        unit["max_business_attempts"]
    ):
        nxt = max(1, int(unit["attempt_count"]))
        return "send_again", True, 1, nxt, "witness_proved_unsent"
    return "terminal_exhausted", False, 0, None, "original_limits_exhausted"


def _decide_committed_action(
    unit: Mapping[str, Any], wit: Mapping[str, Any] | None
) -> tuple[str, bool, int, int | None, str]:
    """Reconcile committed-unacked unit only with non-contradicting proof."""
    if wit is not None and (
        not bool(wit["committed"]) or int(wit["send_count"]) == 0
    ):
        return "pending", False, 0, None, "commit_contradicted_by_witness"
    is_comm = bool(unit["committed"]) or (
        wit is not None and bool(wit["committed"])
    )
    has_artifact = unit["saved_result_digest"] is not None or (
        wit is not None and wit["receipt_digest"] is not None
    )
    if is_comm and has_artifact:
        return (
            "reconciled",
            False,
            0,
            None,
            "reconciled_from_ledger_and_witness",
        )
    return "pending", False, 0, None, "commit_not_verified"


def _decide_failed_action(
    unit: Mapping[str, Any],
    wit: Mapping[str, Any] | None,
    can_attempt: bool,
) -> tuple[str, bool, int, int | None, str]:
    """Hold failed unit as pending if witness contradicts, else retry check."""
    if wit is not None and (
        str(wit["dispatch_confirmation"]) == "send_unknown"
        or bool(wit["committed"])
    ):
        return "pending", False, 0, None, "failed_contradicted_by_witness"
    att_ok = int(unit["attempt_count"]) < int(unit["max_business_attempts"])
    if bool(unit["allow_retry"]) and att_ok and can_attempt:
        return (
            "retry_new_attempt",
            True,
            1,
            int(unit["attempt_count"]) + 1,
            "failed_retry_under_original_rules",
        )
    return "terminal_exhausted", False, 0, None, "retry_or_limits_exhausted"


def _decide_unit_action(
    unit: Mapping[str, Any],
    wit: Mapping[str, Any] | None,
    can_attempt: bool,
) -> tuple[str, bool, int, int | None, str]:
    """Return ``(action, may_send, new_dispatches, next_attempt, reason)``."""
    state = str(unit["state"])
    if state in ("interrupted_reserved", "reserved"):
        return _decide_reserved_action(unit, wit, can_attempt)
    if state in _PENDING_STATES:
        return "pending", False, 0, None, "sent_without_receipt_no_redispatch"
    if state in _COMMITTED_UNACKED_STATES:
        return _decide_committed_action(unit, wit)
    if state == "succeeded":
        if unit["saved_result_digest"] is None:
            fail("saved_result_missing", "unit.saved_result_digest")
        return (
            "retrieve_saved",
            False,
            0,
            None,
            "known_succeeded_retrieve_only",
        )
    return _decide_failed_action(unit, wit, can_attempt)


def _classify_single_unit(
    unit: Mapping[str, Any],
    witness_by_disp: Mapping[str, Mapping[str, Any]],
    limits: _EvalLimits,
    remaining_tools: int,
) -> tuple[RecoveryRow, int]:
    """Classify one validated unit and decrement remaining tool budget."""
    did = str(unit["dispatch_id"])
    counts_tool = bool(unit["counts_against_tool_budget"])
    tool_ok = not counts_tool or remaining_tools > 0
    can_attempt = (
        not limits.deadline_expired and limits.turns_remaining and tool_ok
    )
    action, may_send, new_disp, nxt_att, reason = _decide_unit_action(
        unit, witness_by_disp.get(did), can_attempt
    )
    next_rem = (
        max(0, remaining_tools - 1)
        if counts_tool and action in ("send_again", "retry_new_attempt")
        else remaining_tools
    )
    return (
        RecoveryRow(
            {
                "work_unit_id": unit["work_unit_id"],
                "unit_label": unit["unit_label"],
                "cell_id": unit["cell_id"],
                "stage_id": unit["stage_id"],
                "dispatch_id": did,
                "action": action,
                "may_send": may_send,
                "new_dispatches": new_disp,
                "next_attempt_no": nxt_att,
                "saved_result_digest": unit["saved_result_digest"],
                "reason": reason,
                "cost": dict(unit["cost"]),
            }
        ),
        next_rem,
    )


def _classify_all_units(
    units: tuple[Mapping[str, Any], ...],
    witness_by_disp: Mapping[str, Mapping[str, Any]],
    limits: _EvalLimits,
) -> tuple[RecoveryRow, ...]:
    """Classify units sequentially while decrementing shared tool budget."""
    remaining = limits.remaining_tool_budget
    rows: list[RecoveryRow] = []
    for unit in units:
        row, remaining = _classify_single_unit(
            unit, witness_by_disp, limits, remaining
        )
        rows.append(row)
    return tuple(rows)


def _verify_proof_bindings(
    proof: Mapping[str, Any], snap: Mapping[str, Any]
) -> str:
    """Verify experiment, executor, plan/projection/input digests, and ts."""
    if (
        require_token(proof["experiment_id"], "id", "proof.experiment_id")
        != snap["experiment_id"]
    ):
        fail("experiment_mismatch", "proof.experiment_id")
    if proof["executor_repo"] != snap["executor_repo"]:
        fail("executor_mismatch", "proof.executor_repo")
    for pkey, skey, code in (
        ("expected_plan_digest", "plan_digest", "plan_digest_mismatch"),
        (
            "expected_projection_digest",
            "projection_digest",
            "projection_digest_mismatch",
        ),
        ("expected_input_digest", "input_digest", "input_digest_mismatch"),
    ):
        val = opt_token(proof.get(pkey), "sha256", f"proof.{pkey}")
        if val is not None and val != snap.get(skey):
            fail(code, f"proof.{pkey}")
    now_ts = require_token(proof["now_ts"], "ts", "proof.now_ts")
    if now_ts < str(snap["created_ts"]):
        fail("clock_regression", "proof.now_ts")
    return now_ts


def _build_eval_limits(snap: Mapping[str, Any], now_ts: str) -> _EvalLimits:
    """Compute immutable deadline, budget, and turn caps from snapshot."""
    bstate = snap["budget_state"]
    deadline_ts = snap.get("original_deadline_ts")
    return _EvalLimits(
        deadline_expired=(deadline_ts is not None and now_ts > deadline_ts),
        remaining_tool_budget=max(
            0,
            min(bstate["turn_tool_cap"], bstate["scenario_tool_cap"])
            - bstate["used_tool_calls"]
            - bstate["pending_tool_calls"],
        ),
        turns_remaining=bstate["used_turns"] <= bstate["max_turns"],
    )


def resume_units(snapshot: Row, proof: Row) -> RecoveryRows:
    """Verify inputs/versions/materials/limits and classify recovery units."""
    if is_c5_exchange_pack(snapshot):
        return _rejected_rows("c5_pack_not_resumable")
    if not isinstance(proof, Mapping):
        fail("invalid_type", "proof")
    skip_proof = frozenset({"registry", "source_workspace", "mount_checker"})
    reject_secret_keys(proof, "proof", skip_keys=skip_proof)
    reject_blind_keys(proof, "proof", skip_keys=skip_proof)
    validate_option_keys(
        proof, required=_PROOF_REQ, allowed=_PROOF_ALL, prefix="proof"
    )
    snap = validate_recovery_snapshot(
        snapshot, mount_checker=proof.get("mount_checker")
    )
    now_ts = _verify_proof_bindings(proof, snap)
    vcheck = check_holder_boundary(
        "recovery",
        {
            "experiment_id": snap["experiment_id"],
            "executor_repo": snap["executor_repo"],
            "plan_digest": snap["plan_digest"],
            "batch_id": snap["batch_id"],
            "registry": proof.get("registry"),
            "current_pause_order_version": proof.get(
                "current_pause_order_version", 0
            ),
        },
        expected_versions=snap["version_lock"],
        observed_versions=proof["observed_versions"],
        pause_order=proof.get("pause_order"),
        scope_verified=require_bool(
            proof.get("scope_verified", True), "proof.scope_verified"
        ),
        now_ts=now_ts,
    )
    if not vcheck.may_send:
        reason = (
            str(vcheck.blocking_reasons[0])
            if vcheck.blocking_reasons
            else "recovery_boundary_blocked"
        )
        return _rejected_rows(
            reason, source_cost=snap["source_cost"], version_check=vcheck
        )

    witness_by_disp = _parse_witness_map(proof.get("witness_records"))
    limits = _build_eval_limits(snap, now_ts)
    rows = _classify_all_units(snap["units"], witness_by_disp, limits)
    buckets: dict[str, list[str]] = {
        k: []
        for k in (
            "send_again",
            "pending",
            "reconciled",
            "retrieve_saved",
            "retry_new_attempt",
            "terminal_exhausted",
        )
    }
    for row in rows:
        buckets[str(row["action"])].append(str(row["unit_label"]))

    return RecoveryRows(
        rows,
        meta={
            "may_resume": True,
            "may_send": any(bool(row["may_send"]) for row in rows),
            "send_again": tuple(buckets["send_again"]),
            "pending": tuple(buckets["pending"]),
            "reconciled": tuple(buckets["reconciled"]),
            "retrieved": tuple(buckets["retrieve_saved"]),
            "retry_eligible": tuple(buckets["retry_new_attempt"]),
            "terminal": tuple(buckets["terminal_exhausted"]),
            "source_cost": dict(snap["source_cost"]),
            "restored_cost": dict(snap["source_cost"]),
            "blocking_reasons": (),
            "version_check": vcheck,
        },
    )

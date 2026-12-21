# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic fixtures for C5 recovery, drift, handover, and graph restart."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_json_bytes
from mcp_server_phytomni.experiments import (
    TestAuthorityRegistry,
    mint_process_identity,
)
from tests.support.c5_cases import SYNTH_PLAN_DIGEST
from tests.support.c5_workspace import (
    EXP_ID,
    NOW_TS,
    VALID_FROM,
    VALID_UNTIL,
)

__all__ = [
    "AFTER_SNAP_TS",
    "DEADLINE_TS",
    "EXPIRED_NOW_TS",
    "MAT_DIGEST_A",
    "PLAN_DIGEST",
    "PROJ_DIGEST",
    "SAVED_RESULT_DIGEST",
    "TPL_DIGEST_A",
    "TPL_DIGEST_B",
    "build_emergency_artifacts",
    "build_recovery_units_fixture",
    "build_sealed_recovery_snapshot",
    "build_version_lock",
    "make_backup_metadata",
    "make_base_proof",
    "make_c5_exchange_pack_mapping",
    "make_cost_row",
    "make_emergency_proof",
    "make_handover_proof",
    "make_holder_context",
    "make_scope_row",
    "make_unit_entry",
    "make_witness_record",
    "seal_recovery_body",
    "zero_cost_row",
]

PLAN_DIGEST = SYNTH_PLAN_DIGEST
PROJ_DIGEST = "b" * 64
TPL_DIGEST_A = "1" * 64
TPL_DIGEST_B = "2" * 64
MAT_DIGEST_A = "3" * 64
INPUT_DIGEST_A = "4" * 64
SAVED_RESULT_DIGEST = "5" * 64
DEADLINE_TS = "2026-12-19T18:00:00.000Z"
EXPIRED_NOW_TS = "2026-12-19T19:00:00.000Z"
AFTER_SNAP_TS = "2026-12-19T12:15:00.000Z"

_COST_INT_KEYS: tuple[str, ...] = (
    "completion_tokens",
    "elapsed_ms",
    "model_calls",
    "prompt_tokens",
    "tool_attempts_charged",
    "tool_attempts_pending",
)


def _zero_cost_dict() -> dict[str, Any]:
    """Build a mutable zero-valued cost mapping."""
    base: dict[str, Any] = dict.fromkeys(_COST_INT_KEYS, 0)
    base["cost_usd"] = 0.0
    return base


def zero_cost_row() -> Row:
    """Return a frozen zero-valued cost mapping for recovery tests."""
    return freeze_row(_zero_cost_dict())


def build_version_lock(**overrides: Any) -> Row:
    """Build a valid closed 6-field holder version lock."""
    data: dict[str, Any] = {
        "model_version": "phyto-model-a-v1",
        "deployment_version": "dep-prod-20261220",
        "workflow_version": "wf-review-v1",
        "template_digest": TPL_DIGEST_A,
        "material_digest": MAT_DIGEST_A,
        "contract_version": 1,
    }
    data.update(overrides)
    return freeze_row(data)


def make_cost_row(**overrides: Any) -> Row:
    """Build a canonical cost summary row with non-zero defaults."""
    data: dict[str, Any] = {
        "model_calls": 2,
        "tool_attempts_charged": 2,
        "tool_attempts_pending": 1,
        "prompt_tokens": 240,
        "completion_tokens": 90,
        "elapsed_ms": 510,
        "cost_usd": 0.0125,
    }
    data.update(overrides)
    return freeze_row(data)


def make_scope_row(
    registry: Any,
    process_identity: str,
    **overrides: Any,
) -> Row:
    """Build an authority verification scope row."""
    data: dict[str, Any] = {
        "experiment_id": EXP_ID,
        "executor_repo": "bot",
        "process_identity": process_identity,
        "registry": registry,
        "now_ts": NOW_TS,
        "dispatch_mode": "synthetic",
    }
    data.update(overrides)
    return freeze_row(data)


def make_holder_context(
    *,
    experiment_id: str = EXP_ID,
    executor_repo: str = "bot",
    holder_ref: str = "holder-host-a",
    generation: int = 1,
) -> tuple[TestAuthorityRegistry, Row, Row, str]:
    """Register one active holder and return (registry, grant, scope, proc)."""
    reg = TestAuthorityRegistry()
    proc = mint_process_identity(holder_ref)
    reg.register_holder(
        experiment_id=experiment_id,
        executor_repo=executor_repo,
        holder_ref=holder_ref,
        process_identity=proc,
        generation=generation,
        valid_from_ts=VALID_FROM,
        valid_until_ts=VALID_UNTIL,
        updated_ts=NOW_TS,
    )
    grant = reg.issue_grant(experiment_id, executor_repo)
    scope = make_scope_row(
        reg, proc, experiment_id=experiment_id, executor_repo=executor_repo
    )
    return reg, grant, scope, proc


def make_unit_entry(
    unit_label: str,
    state: str,
    **overrides: Any,
) -> Row:
    """Build one closed unit state entry inside a recovery snapshot."""
    cost_override = overrides.pop("cost", None)
    cost_map = (
        dict(cost_override) if cost_override is not None else _zero_cost_dict()
    )
    data: dict[str, Any] = {
        "experiment_id": EXP_ID,
        "cell_id": "cell-1",
        "turn_id": "turn-1",
        "run_id": "run-1",
        "stage_id": "stage-1",
        "work_unit_id": f"wu-{unit_label}",
        "unit_label": unit_label,
        "state": state,
        "dispatch_id": f"disp-{unit_label}",
        "input_digest": INPUT_DIGEST_A,
        "attempt_count": 1,
        "max_business_attempts": 2,
        "counts_against_tool_budget": True,
        "saved_result_digest": None,
        "committed": False,
        "allow_retry": True,
        "cost": cost_map,
    }
    data.update(overrides)
    return freeze_row(data)


def make_witness_record(
    dispatch_id: str,
    *,
    send_count: int,
    dispatch_confirmation: str,
    committed: bool = False,
    receipt_digest: str | None = None,
) -> Row:
    """Build one independent witness record for recovery proof."""
    return freeze_row(
        {
            "dispatch_id": dispatch_id,
            "send_count": send_count,
            "dispatch_confirmation": dispatch_confirmation,
            "committed": committed,
            "receipt_digest": receipt_digest,
        }
    )


def build_recovery_units_fixture() -> tuple[tuple[Row, ...], tuple[Row, ...]]:
    """Build interrupted/completed unit states and matching witness rows."""
    units = (
        make_unit_entry(
            "proved_unsent",
            "interrupted_reserved",
            dispatch_id="disp-proved-unsent",
            cost=zero_cost_row(),
        ),
        make_unit_entry(
            "unknown",
            "interrupted_sent_no_receipt",
            dispatch_id="disp-unknown",
            cost=make_cost_row(
                **{**_zero_cost_dict(), "tool_attempts_pending": 1}
            ),
        ),
        make_unit_entry(
            "committed_unacked",
            "interrupted_committed_unacked",
            dispatch_id="disp-committed",
            committed=True,
            saved_result_digest="6" * 64,
            cost=make_cost_row(
                model_calls=1,
                tool_attempts_charged=1,
                tool_attempts_pending=0,
                prompt_tokens=100,
                completion_tokens=40,
                elapsed_ms=210,
                cost_usd=0.005,
            ),
        ),
        make_unit_entry(
            "known_succeeded",
            "succeeded",
            dispatch_id="disp-succeeded",
            committed=True,
            saved_result_digest=SAVED_RESULT_DIGEST,
            cost=make_cost_row(
                model_calls=1,
                tool_attempts_charged=1,
                tool_attempts_pending=0,
                prompt_tokens=140,
                completion_tokens=50,
                elapsed_ms=300,
                cost_usd=0.0075,
            ),
        ),
    )
    witness = (
        make_witness_record(
            "disp-proved-unsent",
            send_count=0,
            dispatch_confirmation="proved_unsent",
        ),
        make_witness_record(
            "disp-unknown",
            send_count=1,
            dispatch_confirmation="send_unknown",
        ),
        make_witness_record(
            "disp-committed",
            send_count=1,
            dispatch_confirmation="confirmed_sent",
            committed=True,
            receipt_digest="7" * 64,
        ),
        make_witness_record(
            "disp-succeeded",
            send_count=1,
            dispatch_confirmation="confirmed_sent",
            committed=True,
            receipt_digest=SAVED_RESULT_DIGEST,
        ),
    )
    return units, witness


def seal_recovery_body(body: Mapping[str, Any]) -> Row:
    """Seal a recovery snapshot dict with canonical SHA-256."""
    plain = thaw_row(
        {
            k: v
            for k, v in dict(body).items()
            if k
            not in ("recovery_seal_sha256", "snapshot_digest", "backup_id")
        }
    )
    digest = hashlib.sha256(canonical_json_bytes(plain)).hexdigest()
    return freeze_row(
        {
            **plain,
            "backup_id": f"bkp-{digest[:24]}",
            "snapshot_digest": digest,
            "recovery_seal_sha256": digest,
        }
    )


def build_sealed_recovery_snapshot(**overrides: Any) -> Row:
    """Build a cryptographically sealed internal recovery snapshot."""
    unit_rows = overrides.pop("units", None)
    if unit_rows is None:
        unit_rows = build_recovery_units_fixture()[0]
    cost = overrides.pop("source_cost", None) or make_cost_row()
    vlock = overrides.pop("version_lock", None) or build_version_lock()
    broot = overrides.pop("backup_root", None)
    ws_db = overrides.pop("workspace_db", None)
    mat_manifest = overrides.pop("material_manifest", ())
    budget_state = {
        "turn_tool_cap": overrides.pop("turn_tool_cap", 5),
        "scenario_tool_cap": overrides.pop("scenario_tool_cap", 6),
        "used_tool_calls": overrides.pop("used_tool_calls", 2),
        "pending_tool_calls": overrides.pop("pending_tool_calls", 1),
        "used_turns": overrides.pop("used_turns", 1),
        "max_turns": overrides.pop("max_turns", 3),
    }
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": "c5-recovery-v1",
        "snapshot_kind": "c5_recovery_snapshot",
        "experiment_id": EXP_ID,
        "executor_repo": "bot",
        "batch_id": "batch-1",
        "plan_digest": PLAN_DIGEST,
        "projection_digest": PROJ_DIGEST,
        "generation": 1,
        "holder_ref": "holder-host-a",
        "created_ts": NOW_TS,
        "backup_method": "sqlite_backup_api",
        "raw_live_copy": False,
        "contains_credentials": False,
        "backup_root": str(broot) if broot is not None else None,
        "workspace_db": dict(ws_db) if ws_db is not None else None,
        "version_lock": dict(vlock),
        "input_digest": INPUT_DIGEST_A,
        "original_deadline_ts": DEADLINE_TS,
        "budget_state": budget_state,
        "source_cost": dict(cost),
        "material_manifest": [dict(m) for m in mat_manifest],
        "units": [dict(u) for u in unit_rows],
    }
    body.update(overrides)
    return seal_recovery_body(body)


def make_backup_metadata(holder_ref: str, **overrides: Any) -> Row:
    """Build closed metadata for ``create_consistent_recovery_snapshot``."""
    data: dict[str, Any] = {
        "experiment_id": EXP_ID,
        "executor_repo": "bot",
        "batch_id": "batch-1",
        "plan_digest": PLAN_DIGEST,
        "projection_digest": PROJ_DIGEST,
        "generation": 1,
        "holder_ref": holder_ref,
        "created_ts": NOW_TS,
        "version_lock": dict(build_version_lock()),
    }
    data.update(overrides)
    return freeze_row(data)


def make_base_proof(
    witness: Sequence[Row], **overrides: Any
) -> dict[str, Any]:
    """Build a mutable base proof dict for ``resume_units``."""
    data: dict[str, Any] = {
        "experiment_id": EXP_ID,
        "executor_repo": "bot",
        "now_ts": AFTER_SNAP_TS,
        "observed_versions": dict(build_version_lock()),
        "witness_records": [dict(w) for w in witness],
    }
    data.update(overrides)
    return data


def make_handover_proof(
    registry: Any,
    source_grant: Row,
    restore_root: Path,
    witness: Sequence[Row],
    **overrides: Any,
) -> Row:
    """Build a closed proof mapping for ``handover``."""
    extra = overrides.pop("extra", None)
    payload: dict[str, Any] = {
        "mode": overrides.pop("mode", "normal"),
        "registry": registry,
        "experiment_id": EXP_ID,
        "executor_repo": "bot",
        "source_grant": dict(source_grant),
        "source_holder_ref": str(source_grant["holder_ref"]),
        "source_process_identity": overrides.pop(
            "source_proc", str(source_grant["process_identity"])
        ),
        "source_generation": int(source_grant["generation"]),
        "target_holder_ref": overrides.pop("target_holder_ref"),
        "target_process_identity": overrides.pop("target_proc"),
        "restore_root": str(restore_root),
        "now_ts": AFTER_SNAP_TS,
        "observed_versions": dict(build_version_lock()),
        "witness_records": [dict(w) for w in witness],
        "pending_in_flight_after_isolation": overrides.pop(
            "pending_in_flight_after_isolation", 0
        ),
    }
    payload.update(overrides)
    if extra:
        payload.update(extra)
    return freeze_row(payload)


def make_c5_exchange_pack_mapping() -> Row:
    """Build a C5 exchange pack payload that MUST NOT be resumable."""
    return freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "pack_type": "c5_exchange_pack",
            "contract_name": "bot-run-config",
            "experiment_id": EXP_ID,
            "batch_id": "batch-1",
            "files": [
                {"path": "scenarios.jsonl", "row_count": 1},
                {"path": "events.jsonl", "row_count": 1},
            ],
        }
    )


def build_emergency_artifacts(
    snapshot: Row, **overrides: Any
) -> dict[str, Row]:
    """Build the three required emergency handover verification artifacts."""
    snap_dig = str(snapshot["snapshot_digest"])
    target_holder = overrides.get("target_holder_ref", "holder-host-b")
    source_holder = overrides.get("source_holder_ref", "holder-host-a")
    return {
        "human_approval": freeze_row(
            {
                "approval_id": "apr-20261220-01",
                "approver_id": "op-lead-01",
                "approved_ts": AFTER_SNAP_TS,
                "scope_digest": snap_dig,
                "experiment_id": str(snapshot["experiment_id"]),
                "target_holder_ref": target_holder,
                "approval_channel": overrides.get(
                    "approval_channel", "human_operator"
                ),
            }
        ),
        "isolation_proof": freeze_row(
            {
                "proof_id": "iso-20261220-01",
                "source_holder_ref": source_holder,
                "source_host_stopped": overrides.get(
                    "source_host_stopped", True
                ),
                "network_isolated": overrides.get("network_isolated", True),
                "permits_revoked_verified": overrides.get(
                    "permits_revoked_verified", True
                ),
                "verified_by": overrides.get(
                    "verified_by", "ops-independent-auditor"
                ),
                "verified_ts": AFTER_SNAP_TS,
                "evidence_digest": "8" * 64,
            }
        ),
        "post_snapshot_reconciliation": freeze_row(
            {
                "reconciliation_id": "rec-20261220-01",
                "snapshot_digest": snap_dig,
                "reconciled_after_ts": AFTER_SNAP_TS,
                "witness_ref": "wit-custodian-1",
                "witness_manifest_sha256": "9" * 64,
                "post_snapshot_calls": (),
                "pending_in_flight_count": overrides.get(
                    "pending_in_flight_count", 0
                ),
                "reconciled_cost_delta": _zero_cost_dict(),
            }
        ),
    }


def make_emergency_proof(
    registry: Any,
    source_grant: Row,
    restore_root: Path,
    witness_records: Sequence[Mapping[str, Any]],
    **overrides: Any,
) -> Row:
    """Build an emergency-mode handover proof with arbitrary overrides."""
    return make_handover_proof(
        registry,
        source_grant,
        restore_root,
        witness_records,
        mode="emergency",
        **overrides,
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Consistent SQLite backups, workspace quiesce, and snapshot sealing."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

from ._recovery_fs import (
    IntegrityOptions,
    is_c5_exchange_pack,
    prepare_backup_root,
    reject_symlink_chain,
    resolve_safe_backup_child,
    scan_backup_directory_safety,
    verify_backup_db_entry,
    verify_material_manifest_on_disk,
    verify_sqlite_integrity,
)
from ._recovery_types import (
    RECOVERY_PROTOCOL_VERSION,
    RECOVERY_SNAPSHOT_KIND,
    RecoveryRow,
    parse_cost_row,
    parse_version_lock,
    reject_blind_keys,
    reject_secret_keys,
    to_plain_json,
    zero_cost,
)
from .materials import (
    PRODUCTION_DB_FILENAMES,
    MountChecker,
    utc_now_ms,
    validate_local_root,
)
from .recording import (
    encode_canonical_json,
    fail,
    hash_canonical_json,
    is_sequence,
    opt_token,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "IntegrityOptions",
    "SnapshotBackupOptions",
    "WorkspaceBackupHooks",
    "backup_open_connection",
    "backup_sqlite_consistent",
    "backup_workspace_consistent",
    "create_consistent_recovery_snapshot",
    "is_c5_exchange_pack",
    "prepare_backup_root",
    "quiesce_workspace_and_reconcile",
    "reconcile_workspace_tx",
    "register_workspace_backup_hooks",
    "resolve_safe_backup_child",
    "scan_backup_directory_safety",
    "seal_recovery_snapshot_dict",
    "verify_backup_db_entry",
    "verify_material_manifest_on_disk",
    "verify_recovery_seal",
    "verify_sqlite_integrity",
]

_CREATE_META_REQ: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo batch_id plan_digest projection_digest "
    "generation holder_ref version_lock"
)
_CREATE_META_ALL: Final[frozenset[str]] = _CREATE_META_REQ | word_set(
    "original_deadline_ts budget_state source_cost material_refs units "
    "input_digest created_ts"
)
_SNAP_BKP_OPT_KEYS: Final[frozenset[str]] = word_set(
    "graph_checkpoint graph_db_path mount_checker"
)
_EXECUTORS: Final[frozenset[str]] = word_set("bot manuscript")


class SnapshotBackupOptions(TypedDict, total=False):
    """Optional arguments for ``create_consistent_recovery_snapshot``."""

    graph_checkpoint: Row | None
    graph_db_path: Path | None
    mount_checker: MountChecker | None


@dataclass(frozen=True, slots=True)
class WorkspaceBackupHooks:
    """Narrow hook bridge registering workspace quiesce & backup ops."""

    partition: tuple[str, str]
    materials_root: Path
    mount_checker: MountChecker | None
    is_halted: Callable[[], bool]
    halt_intake: Callable[[str], None]
    require_open_conn: Callable[[], sqlite3.Connection]
    run_read_tx: Callable[..., Any]


_BACKUP_LOCK = threading.RLock()
_WORKSPACE_BACKUP_HOOKS: weakref.WeakKeyDictionary[
    Any, WorkspaceBackupHooks
] = weakref.WeakKeyDictionary()


def register_workspace_backup_hooks(
    workspace: Any, hooks: WorkspaceBackupHooks
) -> None:
    """Register backup hooks for one ``Workspace`` via weak reference."""
    with _BACKUP_LOCK:
        _WORKSPACE_BACKUP_HOOKS[workspace] = hooks


def _resolve_backup_hooks(workspace: Any) -> WorkspaceBackupHooks:
    """Look up registered ``WorkspaceBackupHooks`` or fail closed."""
    with _BACKUP_LOCK:
        try:
            hooks = _WORKSPACE_BACKUP_HOOKS.get(workspace)
        except TypeError:
            fail("workspace_required", "backup.workspace")
    if hooks is None:
        fail("workspace_required", "backup.workspace")
    return hooks


def _query_real_budget_state(
    tx: sqlite3.Connection,
    experiment_id: str,
    charged_tools: int,
    pending_tools: int,
) -> tuple[dict[str, int] | None, str | None]:
    """Read frozen ``budget_policies`` and observed ``turn_seq`` from DB."""
    pol_rows = tx.execute(
        "SELECT turn_tool_cap, scenario_tool_cap, max_turns, deadline_ts "
        "FROM budget_policies WHERE experiment_id=?",
        (experiment_id,),
    ).fetchall()
    if not pol_rows:
        return None, None
    turn_row = tx.execute(
        "SELECT COALESCE(MAX(turn_seq), 0) AS max_turn_seq FROM ("
        "SELECT turn_seq FROM turns WHERE experiment_id=? "
        "UNION ALL "
        "SELECT turn_seq FROM budget_permits WHERE experiment_id=?)",
        (experiment_id, experiment_id),
    ).fetchone()
    used_turns = int(turn_row["max_turn_seq"]) if turn_row is not None else 0
    deadlines = [
        str(r["deadline_ts"]) for r in pol_rows if r["deadline_ts"] is not None
    ]
    return (
        {
            "turn_tool_cap": min(int(r["turn_tool_cap"]) for r in pol_rows),
            "scenario_tool_cap": min(
                int(r["scenario_tool_cap"]) for r in pol_rows
            ),
            "used_tool_calls": charged_tools,
            "pending_tool_calls": pending_tools,
            "used_turns": used_turns,
            "max_turns": min(int(r["max_turns"]) for r in pol_rows),
        },
        min(deadlines) if deadlines else None,
    )


def reconcile_workspace_tx(
    tx: sqlite3.Connection, experiment_id: str, reason: str
) -> Row:
    """Read permits, usage totals, and real frozen budget policies in 1 tx."""
    p_rows = tx.execute(
        "SELECT state, counts_against_tool_budget "
        "FROM budget_permits WHERE experiment_id=?",
        (experiment_id,),
    ).fetchall()
    counts = dict.fromkeys(
        (
            "reserved",
            "consumed",
            "settled_consumed",
            "settled_released",
            "pending_unknown",
            "revoked",
            "expired",
        ),
        0,
    )
    charged_tools = pending_tools = 0
    for pr in p_rows:
        st = str(pr["state"])
        if st in counts:
            counts[st] += 1
        if bool(pr["counts_against_tool_budget"]):
            if st == "settled_consumed":
                charged_tools += 1
            elif st in ("reserved", "consumed", "pending_unknown"):
                pending_tools += 1
    u_rows = tx.execute(
        "SELECT call_category, prompt_tokens, completion_tokens, "
        "elapsed_ms, cost_usd FROM usage_ledger WHERE experiment_id=?",
        (experiment_id,),
    ).fetchall()
    sums = {
        col: sum(int(r[col]) for r in u_rows if r[col] is not None)
        for col in ("prompt_tokens", "completion_tokens", "elapsed_ms")
    }
    cost_usd = round(
        sum(float(r["cost_usd"]) for r in u_rows if r["cost_usd"] is not None),
        10,
    )
    budget_state, deadline_ts = _query_real_budget_state(
        tx, experiment_id, charged_tools, pending_tools
    )
    return freeze_row(
        {
            "experiment_id": experiment_id,
            "intake_halted": True,
            "halt_reason": reason,
            "permits": counts,
            "pending_in_flight": (
                counts["consumed"] + counts["pending_unknown"]
            ),
            "budget_state": budget_state,
            "deadline_ts": deadline_ts,
            "source_cost": {
                "model_calls": sum(
                    1 for r in u_rows if str(r["call_category"]) == "model"
                ),
                "tool_attempts_charged": charged_tools,
                "tool_attempts_pending": pending_tools,
                **sums,
                "cost_usd": cost_usd,
            },
        }
    )


def _validate_dest_path_prefix(dest_db: Path, err_path: str) -> None:
    """Validate destination path syntax, symlink chain, and prod-DB ban."""
    if not isinstance(dest_db, Path) or not dest_db.is_absolute():
        fail("invalid_path", err_path)
    reject_symlink_chain(dest_db, err_path)
    if dest_db.name in PRODUCTION_DB_FILENAMES:
        fail("production_path_forbidden", err_path)


def _prepare_backup_dest(
    dest_db: Path,
    *,
    err_path: str,
    mount_checker: MountChecker | None,
) -> Path:
    """Validate destination path for a fresh SQLite backup file."""
    _validate_dest_path_prefix(dest_db, err_path)
    safe_parent = validate_local_root(
        dest_db.parent,
        err_path=err_path,
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    safe_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    final_dest = safe_parent / dest_db.name
    if final_dest.exists() or final_dest.is_symlink():
        fail("destination_exists", err_path)
    return final_dest


def _finalize_backup_file(final_dest: Path) -> Row:
    """Set mode 0600, hash backup file, and return frozen backup metadata."""
    os.chmod(final_dest, 0o600)
    raw = final_dest.read_bytes()
    return freeze_row(
        {
            "path": str(final_dest),
            "relative_path": final_dest.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
            "backup_method": "sqlite_backup_api",
            "integrity_ok": True,
        }
    )


def backup_open_connection(
    conn: sqlite3.Connection,
    dest_db_path: Path,
    *,
    mount_checker: MountChecker | None = None,
) -> Row:
    """Back up an open quiesced SQLite connection via the backup API."""
    final_dest = _prepare_backup_dest(
        dest_db_path,
        err_path="backup.dest_db_path",
        mount_checker=mount_checker,
    )
    try:
        with sqlite_transaction(final_dest) as dst_conn:
            conn.backup(dst_conn)
            chk = dst_conn.execute("PRAGMA integrity_check").fetchone()
            if chk is None or str(chk[0]) != "ok":
                fail("backup_integrity_failed", "backup.dest_db_path")
        return _finalize_backup_file(final_dest)
    except (sqlite3.Error, OSError):
        fail("backup_failed", "backup.dest_db_path")


def quiesce_workspace_and_reconcile(
    workspace: Any, *, reason: str = "handover_quiesce"
) -> Row:
    """Stop writes on ``workspace`` and reconcile permits & usage ledgers."""
    hooks = _resolve_backup_hooks(workspace)
    hooks.halt_intake(reason)
    return hooks.run_read_tx(
        lambda tx: reconcile_workspace_tx(tx, hooks.partition[0], reason),
        err_path="workspace.reconcile",
    )


def backup_workspace_consistent(
    workspace: Any,
    dest_db_path: Path,
    *,
    mount_checker: MountChecker | None = None,
) -> Row:
    """Export a quiesced consistent SQLite backup for ``workspace``."""
    hooks = _resolve_backup_hooks(workspace)
    conn = hooks.require_open_conn()
    if not hooks.is_halted():
        fail("workspace_not_quiesced", "workspace.backup")
    checker = (
        mount_checker if mount_checker is not None else hooks.mount_checker
    )
    return backup_open_connection(conn, dest_db_path, mount_checker=checker)


def backup_sqlite_consistent(
    source_db: Path,
    dest_db: Path,
    *,
    mount_checker: MountChecker | None = None,
) -> Row:
    """Copy a SQLite DB strictly via ``sqlite3.Connection.backup``."""
    if not isinstance(source_db, Path) or not source_db.is_absolute():
        fail("invalid_path", "backup.source_db")
    reject_symlink_chain(source_db, "backup.source_db")
    _validate_dest_path_prefix(dest_db, "backup.dest_db")
    try:
        st = os.lstat(source_db)
    except OSError:
        fail("backup_source_missing", "backup.source_db")
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        fail("backup_source_invalid", "backup.source_db")
    final_dest = _prepare_backup_dest(
        dest_db, err_path="backup.dest_db", mount_checker=mount_checker
    )
    try:
        with (
            sqlite_transaction(source_db) as src_conn,
            sqlite_transaction(final_dest) as dst_conn,
        ):
            src_conn.backup(dst_conn)
            chk = dst_conn.execute("PRAGMA integrity_check").fetchone()
            if chk is None or str(chk[0]) != "ok":
                fail("backup_integrity_failed", "backup.dest_db")
        return _finalize_backup_file(final_dest)
    except (sqlite3.Error, OSError):
        fail("backup_failed", "backup.dest_db")


def seal_recovery_snapshot_dict(body: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical ``backup_id``, ``snapshot_digest``, and seal SHA."""
    plain = to_plain_json(
        {
            k: v
            for k, v in body.items()
            if k
            not in ("backup_id", "snapshot_digest", "recovery_seal_sha256")
        }
    )
    seal = hash_canonical_json(plain, "snapshot.seal")
    return {
        **plain,
        "backup_id": f"bkp-{seal[:24]}",
        "snapshot_digest": seal,
        "recovery_seal_sha256": seal,
    }


def verify_recovery_seal(snapshot: Mapping[str, Any]) -> str:
    """Verify internal recovery snapshot seal and return its digest."""
    supplied = require_token(
        snapshot.get("recovery_seal_sha256"),
        "sha256",
        "snapshot.recovery_seal_sha256",
    )
    snap_dig = require_token(
        snapshot.get("snapshot_digest"), "sha256", "snapshot.snapshot_digest"
    )
    backup_id = require_token(
        snapshot.get("backup_id"), "id", "snapshot.backup_id"
    )
    plain = to_plain_json(
        {
            k: v
            for k, v in snapshot.items()
            if k
            not in ("backup_id", "snapshot_digest", "recovery_seal_sha256")
        }
    )
    expected = hash_canonical_json(plain, "snapshot.seal")
    if (
        supplied != expected
        or snap_dig != expected
        or backup_id != f"bkp-{expected[:24]}"
    ):
        fail("snapshot_seal_mismatch", "snapshot.recovery_seal_sha256")
    return expected


def _copy_materials_for_backup(
    src_materials_root: Path,
    dest_backup_root: Path,
    material_refs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Copy verified material blobs into backup_root and build manifest."""
    if not material_refs:
        return []
    dest_blobs = dest_backup_root / "materials" / "blobs"
    dest_blobs.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest: list[dict[str, Any]] = []
    seen_refs: set[str] = set()
    for idx, ref in enumerate(material_refs):
        ep = f"metadata.material_refs[{idx}]"
        if not isinstance(ref, Mapping):
            fail("invalid_type", ep)
        mat_id = require_token(
            ref.get("material_ref"), "id", f"{ep}.material_ref"
        )
        if mat_id in seen_refs:
            fail("duplicate_key", f"{ep}.material_ref")
        seen_refs.add(mat_id)
        expected_sha = require_token(
            ref.get("sha256"), "sha256", f"{ep}.sha256"
        )
        src_blob = src_materials_root / "blobs" / f"{mat_id}.blob"
        reject_symlink_chain(src_blob, ep)
        if not src_blob.is_file():
            fail("material_missing", ep)
        data = src_blob.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha:
            fail("material_digest_mismatch", ep)
        rel = Path("materials") / "blobs" / f"{mat_id}.blob"
        dst_blob = dest_backup_root / rel
        dst_blob.write_bytes(data)
        os.chmod(dst_blob, 0o600)
        manifest.append(
            {
                "material_ref": mat_id,
                "relative_path": rel.as_posix(),
                "sha256": expected_sha,
                "size_bytes": len(data),
            }
        )
    return manifest


def _resolve_snapshot_budget(
    metadata: Mapping[str, Any], recon: Row
) -> tuple[dict[str, Any], str | None]:
    """Resolve frozen budget state from metadata or DB; never fabricate."""
    raw_budget = metadata.get("budget_state")
    if raw_budget is not None:
        budget_state = thaw_strict_json(raw_budget, "metadata.budget_state")
    elif recon.get("budget_state") is not None:
        budget_state = thaw_strict_json(
            recon["budget_state"], "workspace.budget_state"
        )
    else:
        fail("budget_state_required", "metadata.budget_state")
    deadline = opt_token(
        metadata.get("original_deadline_ts"),
        "ts",
        "metadata.original_deadline_ts",
    )
    if deadline is None and recon.get("deadline_ts") is not None:
        deadline = opt_token(
            recon.get("deadline_ts"), "ts", "workspace.deadline_ts"
        )
    return budget_state, deadline


def _build_snapshot_body(
    metadata: Mapping[str, Any],
    safe_root: Path,
    ws_backup: Row,
    recon: Row,
    manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build canonical recovery snapshot body prior to sealing."""
    raw_cost = metadata.get("source_cost")
    source_cost = (
        parse_cost_row(raw_cost, "metadata.source_cost")
        if raw_cost is not None
        else parse_cost_row(
            recon.get("source_cost", zero_cost()), "workspace.source_cost"
        )
    )
    budget_state, deadline_ts = _resolve_snapshot_budget(metadata, recon)
    raw_units = metadata.get("units", ())
    if not is_sequence(raw_units):
        fail("invalid_type", "metadata.units")
    created_ts = (
        require_token(metadata["created_ts"], "ts", "metadata.created_ts")
        if metadata.get("created_ts") is not None
        else utc_now_ms()
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": RECOVERY_PROTOCOL_VERSION,
        "snapshot_kind": RECOVERY_SNAPSHOT_KIND,
        "experiment_id": require_token(
            metadata["experiment_id"], "id", "metadata.experiment_id"
        ),
        "executor_repo": str(metadata["executor_repo"]),
        "batch_id": require_token(
            metadata["batch_id"], "id", "metadata.batch_id"
        ),
        "plan_digest": require_token(
            metadata["plan_digest"], "sha256", "metadata.plan_digest"
        ),
        "projection_digest": require_token(
            metadata["projection_digest"],
            "sha256",
            "metadata.projection_digest",
        ),
        "generation": require_int(
            metadata["generation"], "metadata.generation", minimum=1
        ),
        "holder_ref": require_token(
            metadata["holder_ref"], "id", "metadata.holder_ref"
        ),
        "created_ts": created_ts,
        "backup_method": "sqlite_backup_api",
        "raw_live_copy": False,
        "contains_credentials": False,
        "backup_root": str(safe_root),
        "workspace_db": {
            "relative_path": str(ws_backup["relative_path"]),
            "sha256": str(ws_backup["sha256"]),
            "size_bytes": int(ws_backup["size_bytes"]),
        },
        "version_lock": parse_version_lock(
            metadata["version_lock"], "metadata.version_lock"
        ),
        "input_digest": opt_token(
            metadata.get("input_digest"), "sha256", "metadata.input_digest"
        ),
        "original_deadline_ts": deadline_ts,
        "budget_state": budget_state,
        "source_cost": source_cost,
        "material_manifest": manifest,
        "units": [thaw_strict_json(u, "metadata.units") for u in raw_units],
    }


def _attach_optional_graph_backup(
    body: dict[str, Any],
    safe_root: Path,
    options: SnapshotBackupOptions,
) -> None:
    """Attach optional graph checkpoint metadata and SQLite backup entry."""
    graph_ckpt = options.get("graph_checkpoint")
    if graph_ckpt is not None:
        body["graph_checkpoint"] = thaw_strict_json(
            graph_ckpt, "graph_checkpoint"
        )
    graph_db_path = options.get("graph_db_path")
    if graph_db_path is not None:
        g_bkp = backup_sqlite_consistent(
            graph_db_path,
            safe_root / "graph_checkpoints.sqlite",
            mount_checker=options.get("mount_checker"),
        )
        body["graph_db"] = {
            "relative_path": str(g_bkp["relative_path"]),
            "sha256": str(g_bkp["sha256"]),
            "size_bytes": int(g_bkp["size_bytes"]),
        }


def _validate_snapshot_metadata(
    metadata: Any, hooks: WorkspaceBackupHooks
) -> None:
    """Validate closed metadata keys and exact workspace partition binding."""
    if not isinstance(metadata, Mapping):
        fail("invalid_type", "metadata")
    reject_secret_keys(metadata, "metadata")
    reject_blind_keys(metadata, "metadata")
    validate_option_keys(
        metadata,
        required=_CREATE_META_REQ,
        allowed=_CREATE_META_ALL,
        prefix="metadata",
    )
    exp_id = require_token(
        metadata["experiment_id"], "id", "metadata.experiment_id"
    )
    if exp_id != hooks.partition[0]:
        fail("experiment_mismatch", "metadata.experiment_id")
    exec_repo = metadata["executor_repo"]
    if not isinstance(exec_repo, str) or exec_repo not in _EXECUTORS:
        fail("invalid_executor", "metadata.executor_repo")
    if exec_repo != hooks.partition[1]:
        fail("executor_mismatch", "metadata.executor_repo")


def create_consistent_recovery_snapshot(
    workspace: Any,
    backup_root: Path,
    metadata: Row,
    **options: Unpack[SnapshotBackupOptions],
) -> RecoveryRow:
    """Quiesce workspace, run SQLite backup API, and seal recovery snapshot."""
    validate_option_keys(
        options,
        required=frozenset(),
        allowed=_SNAP_BKP_OPT_KEYS,
        prefix="backup",
    )
    hooks = _resolve_backup_hooks(workspace)
    _validate_snapshot_metadata(metadata, hooks)
    mount_checker = options.get("mount_checker")
    safe_root = prepare_backup_root(backup_root, mount_checker=mount_checker)

    recon = quiesce_workspace_and_reconcile(
        workspace, reason="recovery_snapshot_quiesce"
    )
    ws_backup = backup_workspace_consistent(
        workspace, safe_root / "workspace.sqlite", mount_checker=mount_checker
    )
    raw_refs = metadata.get("material_refs", ())
    if not is_sequence(raw_refs):
        fail("invalid_type", "metadata.material_refs")
    manifest = _copy_materials_for_backup(
        hooks.materials_root, safe_root, raw_refs
    )
    body = _build_snapshot_body(
        metadata, safe_root, ws_backup, recon, manifest
    )
    _attach_optional_graph_backup(body, safe_root, options)
    sealed = seal_recovery_snapshot_dict(body)
    snap_file = safe_root / "recovery_snapshot.json"
    snap_file.write_bytes(encode_canonical_json(sealed, "snapshot") + b"\n")
    os.chmod(snap_file, 0o600)
    scan_backup_directory_safety(safe_root, mount_checker=mount_checker)
    return RecoveryRow(sealed)

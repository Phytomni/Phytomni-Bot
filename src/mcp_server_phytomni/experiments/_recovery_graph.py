# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Isolated graph checkpoint freeze, consistent backup, and single resume."""

from __future__ import annotations

import hashlib
import importlib
import os
import sqlite3
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NotRequired, Required, TypedDict, Unpack, cast

from mcp_server_phytomni.contracts.bot_run_config import Row
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

from ._recovery_backup import (
    backup_sqlite_consistent,
    create_consistent_recovery_snapshot,
    prepare_backup_root,
    scan_backup_directory_safety,
    verify_sqlite_integrity,
)
from ._recovery_types import RecoveryRow, reject_secret_keys
from .materials import (
    PRODUCTION_DB_FILENAMES,
    MountChecker,
    validate_local_root,
)
from .recording import (
    fail,
    hash_canonical_json,
    is_sequence,
    opt_token,
    require_str,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "FreezeGraphOptions",
    "VerifyGraphOptions",
    "compute_graph_digest",
    "freeze_graph_checkpoint",
    "resume_graph_once",
    "verify_graph_checkpoint_for_resume",
]

_FROZEN_CKPT_REQ: Final[frozenset[str]] = word_set(
    "thread_id checkpoint_ref next_nodes pending_interrupt_digest "
    "graph_version graph_digest"
)
_FROZEN_CKPT_ALL: Final[frozenset[str]] = _FROZEN_CKPT_REQ | word_set(
    "checkpoint_row_digest backup_method raw_live_copy contains_credentials "
    "backup_root restored_graph_db_path graph_db_sha256 material_manifest "
    "workspace_snapshot"
)
_FREEZE_REQ: Final[frozenset[str]] = word_set(
    "thread_id graph_version graph_db_path backup_root"
)
_FREEZE_ALL: Final[frozenset[str]] = _FREEZE_REQ | word_set(
    "workspace metadata mount_checker"
)
_VERIFY_REQ: Final[frozenset[str]] = word_set(
    "restored_graph_db_path observed_graph_version"
)
_VERIFY_ALL: Final[frozenset[str]] = _VERIFY_REQ | word_set(
    "allowed_root mount_checker"
)
_RESUME_LOCK = threading.Lock()
_RESUMED_CHECKPOINTS: set[tuple[str, str, str]] = set()


class FreezeGraphOptions(TypedDict):
    """Keyword arguments for ``freeze_graph_checkpoint``."""

    thread_id: Required[str]
    graph_version: Required[str]
    graph_db_path: Required[Path]
    backup_root: Required[Path]
    workspace: NotRequired[Any | None]
    metadata: NotRequired[Row | None]
    mount_checker: NotRequired[MountChecker | None]


class VerifyGraphOptions(TypedDict):
    """Keyword arguments for ``verify_graph_checkpoint_for_resume``."""

    restored_graph_db_path: Required[Path]
    observed_graph_version: Required[str]
    allowed_root: NotRequired[Path | None]
    mount_checker: NotRequired[MountChecker | None]


@dataclass(frozen=True, slots=True)
class _ParsedFrozenCkpt:
    """Validated frozen pause-point reference fields."""

    thread_id: str
    checkpoint_ref: str
    graph_version: str
    graph_digest: str
    pending_interrupt_digest: str
    next_nodes: tuple[str, ...]
    checkpoint_row_digest: str | None


def _realpath_str(path: Path) -> str:
    """Synchronously resolve real filesystem path for identity comparison."""
    return os.path.realpath(str(path))


def _check_under_allowed_root(
    target_db: Path,
    allowed_root: Path | None,
    mount_checker: MountChecker | None,
) -> None:
    """Validate local parent root and verify confinement under allowed_root."""
    validate_local_root(
        target_db.parent,
        err_path="graph.restored_graph_db_path",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    if allowed_root is None:
        return
    safe_allowed = validate_local_root(
        allowed_root,
        err_path="graph.allowed_root",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    if not target_db.resolve().is_relative_to(safe_allowed.resolve()):
        fail("checkpointer_outside_root", "graph.restored_graph_db_path")


def compute_graph_digest(app: Any) -> str:
    """Compute a deterministic canonical SHA-256 digest of graph topology."""
    get_graph = getattr(app, "get_graph", None)
    if not callable(get_graph):
        fail("invalid_type", "graph.app")
    graph_obj = get_graph()
    nodes = sorted(str(k) for k in getattr(graph_obj, "nodes", ()))
    raw_edges = getattr(graph_obj, "edges", ())
    edges = sorted(
        [
            str(getattr(edge, "source", "")),
            str(getattr(edge, "target", "")),
            bool(getattr(edge, "conditional", False)),
        ]
        for edge in raw_edges
    )
    return hash_canonical_json(
        {"nodes": nodes, "edges": edges}, "graph.topology"
    )


def _extract_checkpointer_db_path(app: Any) -> Path:
    """Verify ``app`` uses a persistent local SQLite checkpointer."""
    saver = getattr(app, "checkpointer", None)
    if saver is None:
        fail("missing_checkpointer", "graph.checkpointer")
    conn_holder = getattr(saver, "conn", None)
    raw_conn = getattr(conn_holder, "_connection", conn_holder)
    if not isinstance(raw_conn, sqlite3.Connection):
        fail("non_persistent_checkpointer", "graph.checkpointer")
    main_file = next(
        (
            str(row[2] or "")
            for row in raw_conn.execute("PRAGMA database_list").fetchall()
            if len(row) >= 3 and row[1] == "main"
        ),
        "",
    )
    if not main_file or main_file == ":memory:":
        fail("non_persistent_checkpointer", "graph.checkpointer")
    db_path = Path(main_file)
    if db_path.name in PRODUCTION_DB_FILENAMES:
        fail("production_path_forbidden", "graph.checkpointer")
    return db_path


def _resolve_aget_state(
    app: Any,
) -> Callable[[Mapping[str, Any]], Awaitable[Any]]:
    """Return typed ``app.aget_state`` coroutine callable or fail closed."""
    aget_state = getattr(app, "aget_state", None)
    if not callable(aget_state):
        fail("invalid_type", "graph.app")
    return cast(Callable[[Mapping[str, Any]], Awaitable[Any]], aget_state)


def _extract_live_pause_state(
    state: Any,
) -> tuple[str, tuple[str, ...], list[Any]]:
    """Extract ``(checkpoint_ref, next_nodes, interrupt_values)``."""
    cfg = getattr(state, "config", None)
    configurable = (
        cfg.get("configurable") if isinstance(cfg, Mapping) else None
    )
    ckpt_ref = (
        configurable.get("checkpoint_id")
        if isinstance(configurable, Mapping)
        else None
    )
    if not isinstance(ckpt_ref, str) or not ckpt_ref:
        fail("checkpoint_missing", "graph.checkpoint_ref")
    next_nodes = tuple(str(n) for n in (getattr(state, "next", ()) or ()))
    interrupts: list[Any] = []
    for task in getattr(state, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            val = getattr(intr, "value", intr)
            interrupts.append(thaw_strict_json(val, "graph.interrupt"))
    return ckpt_ref, next_nodes, interrupts


def _backup_graph_and_workspace(
    frozen_meta: Mapping[str, Any],
    graph_db_path: Path,
    safe_root: Path,
    options: Mapping[str, Any],
) -> tuple[Path, str, Any, dict[str, Any] | None]:
    """Run consistent SQLite backups for graph DB and optional workspace."""
    workspace = options.get("workspace")
    metadata = options.get("metadata")
    if (workspace is None) != (metadata is None):
        fail("workspace_metadata_pair_required", "graph.workspace")
    mount_checker = options.get("mount_checker")
    if workspace is not None and metadata is not None:
        ws_snap = create_consistent_recovery_snapshot(
            workspace,
            safe_root,
            metadata,
            graph_checkpoint=frozen_meta,
            graph_db_path=graph_db_path,
            mount_checker=mount_checker,
        )
        return (
            safe_root / "graph_checkpoints.sqlite",
            str(ws_snap["graph_db"]["sha256"]),
            ws_snap["material_manifest"],
            ws_snap.to_dict(),
        )
    g_bkp = backup_sqlite_consistent(
        graph_db_path,
        safe_root / "graph_checkpoints.sqlite",
        mount_checker=mount_checker,
    )
    return Path(str(g_bkp["path"])), str(g_bkp["sha256"]), (), None


def _compute_checkpoint_row_digest(
    db_path: Path, thread_id: str, checkpoint_ref: str
) -> str:
    """Compute a WAL-stable SHA-256 over checkpoint row bytes for ref."""
    try:
        with sqlite_transaction(db_path) as conn:
            rows = conn.execute(
                "SELECT checkpoint_ns, parent_checkpoint_id, type, "
                "checkpoint, metadata FROM checkpoints "
                "WHERE thread_id=? AND checkpoint_id=? "
                "ORDER BY checkpoint_ns",
                (thread_id, checkpoint_ref),
            ).fetchall()
    except sqlite3.Error:
        fail("checkpoint_db_corrupted", "graph.restored_graph_db_path")
    if not rows:
        fail("checkpoint_missing", "graph.checkpoint_ref")
    hasher = hashlib.sha256()
    for row in rows:
        for col in row:
            if col is None:
                hasher.update(b"N:")
            elif isinstance(col, bytes):
                hasher.update(f"B:{len(col)}:".encode("ascii") + col)
            else:
                encoded = str(col).encode("utf-8")
                hasher.update(f"S:{len(encoded)}:".encode("ascii") + encoded)
    return hasher.hexdigest()


async def _capture_live_pause_meta(
    app: Any, tid: str, gver: str, graph_db_path: Path
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Validate checkpointer DB path and capture frozen live pause metadata."""
    aget_state = _resolve_aget_state(app)
    live_db = _extract_checkpointer_db_path(app)
    if _realpath_str(live_db) != _realpath_str(graph_db_path):
        fail("checkpoint_db_mismatch", "graph.graph_db_path")
    state = await aget_state({"configurable": {"thread_id": tid}})
    ckpt_ref, next_nodes, interrupts = _extract_live_pause_state(state)
    if not interrupts:
        fail("no_pending_interrupt", "graph.interrupt")
    return (
        {
            "thread_id": tid,
            "checkpoint_ref": ckpt_ref,
            "next_nodes": list(next_nodes),
            "pending_interrupt_digest": hash_canonical_json(
                interrupts, "graph.interrupt"
            ),
            "graph_version": gver,
            "graph_digest": compute_graph_digest(app),
        },
        next_nodes,
    )


async def freeze_graph_checkpoint(
    app: Any,
    **options: Unpack[FreezeGraphOptions],
) -> RecoveryRow:
    """Freeze paused graph state and back up isolated graph & workspace DBs."""
    validate_option_keys(
        options, required=_FREEZE_REQ, allowed=_FREEZE_ALL, prefix="graph"
    )
    tid = require_token(options["thread_id"], "id", "graph.thread_id")
    gver = require_token(options["graph_version"], "id", "graph.graph_version")
    graph_db_path = options["graph_db_path"]
    if not isinstance(graph_db_path, Path) or not graph_db_path.is_absolute():
        fail("invalid_path", "graph.graph_db_path")
    frozen_meta, next_nodes = await _capture_live_pause_meta(
        app, tid, gver, graph_db_path
    )
    safe_root = prepare_backup_root(
        options["backup_root"], mount_checker=options.get("mount_checker")
    )
    row_digest = _compute_checkpoint_row_digest(
        graph_db_path, tid, str(frozen_meta["checkpoint_ref"])
    )
    frozen_meta["checkpoint_row_digest"] = row_digest
    restored_db, graph_sha, mat_manifest, ws_dict = (
        _backup_graph_and_workspace(
            frozen_meta, graph_db_path, safe_root, options
        )
    )
    scan_backup_directory_safety(
        safe_root, mount_checker=options.get("mount_checker")
    )
    return RecoveryRow(
        {
            **frozen_meta,
            "next_nodes": next_nodes,
            "backup_method": "sqlite_backup_api",
            "raw_live_copy": False,
            "contains_credentials": False,
            "backup_root": str(safe_root),
            "restored_graph_db_path": str(restored_db),
            "graph_db_sha256": graph_sha,
            "material_manifest": mat_manifest,
            "workspace_snapshot": ws_dict,
        }
    )


def _parse_frozen_checkpoint(frozen_checkpoint: Any) -> _ParsedFrozenCkpt:
    """Validate closed frozen checkpoint metadata prior to verification."""
    if not isinstance(frozen_checkpoint, Mapping):
        fail("invalid_type", "frozen_checkpoint")
    reject_secret_keys(frozen_checkpoint, "frozen_checkpoint")
    validate_option_keys(
        frozen_checkpoint,
        required=_FROZEN_CKPT_REQ,
        allowed=_FROZEN_CKPT_ALL,
        prefix="frozen_checkpoint",
    )
    raw_next = frozen_checkpoint["next_nodes"]
    if not is_sequence(raw_next):
        fail("invalid_type", "frozen_checkpoint.next_nodes")
    next_nodes = tuple(
        require_str(n, "frozen_checkpoint.next_nodes") for n in raw_next
    )
    return _ParsedFrozenCkpt(
        thread_id=require_token(
            frozen_checkpoint["thread_id"],
            "id",
            "frozen_checkpoint.thread_id",
        ),
        checkpoint_ref=require_str(
            frozen_checkpoint["checkpoint_ref"],
            "frozen_checkpoint.checkpoint_ref",
        ),
        graph_version=require_token(
            frozen_checkpoint["graph_version"],
            "id",
            "frozen_checkpoint.graph_version",
        ),
        graph_digest=require_token(
            frozen_checkpoint["graph_digest"],
            "sha256",
            "frozen_checkpoint.graph_digest",
        ),
        pending_interrupt_digest=require_token(
            frozen_checkpoint["pending_interrupt_digest"],
            "sha256",
            "frozen_checkpoint.pending_interrupt_digest",
        ),
        next_nodes=next_nodes,
        checkpoint_row_digest=opt_token(
            frozen_checkpoint.get("checkpoint_row_digest"),
            "sha256",
            "frozen_checkpoint.checkpoint_row_digest",
        ),
    )


def _verify_persisted_checkpoint_row(
    db_path: Path, parsed: _ParsedFrozenCkpt
) -> str:
    """Verify persisted SQLite row integrity BEFORE LangGraph deserializes."""
    try:
        with sqlite_transaction(db_path) as conn:
            any_row = conn.execute(
                "SELECT 1 FROM checkpoints WHERE thread_id=? LIMIT 1",
                (parsed.thread_id,),
            ).fetchone()
            if any_row is None:
                fail("checkpoint_missing", "graph.thread_id")
            ref_row = conn.execute(
                "SELECT 1 FROM checkpoints "
                "WHERE thread_id=? AND checkpoint_id=? LIMIT 1",
                (parsed.thread_id, parsed.checkpoint_ref),
            ).fetchone()
            if ref_row is None:
                fail("checkpoint_ref_mismatch", "graph.checkpoint_ref")
    except sqlite3.Error:
        fail("checkpoint_db_corrupted", "graph.restored_graph_db_path")
    live_row_dig = _compute_checkpoint_row_digest(
        db_path, parsed.thread_id, parsed.checkpoint_ref
    )
    if (
        parsed.checkpoint_row_digest is not None
        and live_row_dig != parsed.checkpoint_row_digest
    ):
        fail("checkpoint_row_digest_mismatch", "graph.checkpoint_row_digest")
    return live_row_dig


async def verify_graph_checkpoint_for_resume(
    app: Any,
    frozen_checkpoint: Row,
    **options: Unpack[VerifyGraphOptions],
) -> RecoveryRow:
    """Verify restored checkpoint DB, graph version/digest, and pause point."""
    validate_option_keys(
        options, required=_VERIFY_REQ, allowed=_VERIFY_ALL, prefix="graph"
    )
    parsed = _parse_frozen_checkpoint(frozen_checkpoint)
    obs_ver = require_token(
        options["observed_graph_version"],
        "id",
        "graph.observed_graph_version",
    )
    restored_db = options["restored_graph_db_path"]
    if not isinstance(restored_db, Path) or not restored_db.is_absolute():
        fail("invalid_path", "graph.restored_graph_db_path")
    _check_under_allowed_root(
        restored_db, options.get("allowed_root"), options.get("mount_checker")
    )
    verify_sqlite_integrity(
        restored_db,
        required_tables=("checkpoints",),
        missing_code="checkpoint_db_missing",
        corrupt_code="checkpoint_db_corrupted",
        empty_code="checkpoint_missing",
    )
    live_row_dig = _verify_persisted_checkpoint_row(restored_db, parsed)
    if _realpath_str(_extract_checkpointer_db_path(app)) != _realpath_str(
        restored_db
    ):
        fail("checkpoint_db_mismatch", "graph.checkpointer")
    if obs_ver != parsed.graph_version:
        fail("graph_version_mismatch", "graph.graph_version")
    live_gdig = compute_graph_digest(app)
    if live_gdig != parsed.graph_digest:
        fail("graph_digest_mismatch", "graph.graph_digest")

    state = await _resolve_aget_state(app)(
        {"configurable": {"thread_id": parsed.thread_id}}
    )
    live_ref, live_next, live_interrupts = _extract_live_pause_state(state)
    if live_ref != parsed.checkpoint_ref:
        fail("checkpoint_ref_mismatch", "graph.checkpoint_ref")
    if live_next != parsed.next_nodes:
        fail("pause_point_mismatch", "graph.next_nodes")
    if not live_interrupts:
        fail("no_pending_interrupt", "graph.interrupt")
    live_idig = hash_canonical_json(live_interrupts, "graph.interrupt")
    if live_idig != parsed.pending_interrupt_digest:
        fail("interrupt_digest_mismatch", "graph.pending_interrupt_digest")
    return RecoveryRow(
        {
            "verified": True,
            "thread_id": parsed.thread_id,
            "checkpoint_ref": live_ref,
            "checkpoint_row_digest": live_row_dig,
            "next_nodes": live_next,
            "graph_version": obs_ver,
            "graph_digest": live_gdig,
            "pending_interrupt_digest": live_idig,
        }
    )


async def resume_graph_once(
    app: Any,
    frozen_checkpoint: Row,
    resume_payload: Mapping[str, Any],
    **options: Unpack[VerifyGraphOptions],
) -> RecoveryRow:
    """Verify exact pause point and resume a paused graph strictly ONCE."""
    validate_option_keys(
        options, required=_VERIFY_REQ, allowed=_VERIFY_ALL, prefix="graph"
    )
    if not isinstance(resume_payload, Mapping):
        fail("invalid_type", "resume_payload")
    reject_secret_keys(resume_payload, "resume_payload")
    clean_payload = thaw_strict_json(resume_payload, "resume_payload")

    verified = await verify_graph_checkpoint_for_resume(
        app, frozen_checkpoint, **options
    )
    tid = str(verified.thread_id)
    prior_ref = str(verified.checkpoint_ref)
    claim_key = (
        _realpath_str(options["restored_graph_db_path"]),
        tid,
        prior_ref,
    )
    with _RESUME_LOCK:
        if claim_key in _RESUMED_CHECKPOINTS:
            fail("checkpoint_already_resumed", "graph.checkpoint_ref")
        _RESUMED_CHECKPOINTS.add(claim_key)

    resume_mod = importlib.import_module("mcp_server_phytomni.runtime.resume")
    final_state = await resume_mod.aresume_graph(app, tid, clean_payload)

    post_state = await _resolve_aget_state(app)(
        {"configurable": {"thread_id": tid}}
    )
    cfg = getattr(post_state, "config", None)
    configurable = (
        cfg.get("configurable") if isinstance(cfg, Mapping) else None
    )
    new_ref = (
        str(configurable["checkpoint_id"])
        if isinstance(configurable, Mapping)
        and configurable.get("checkpoint_id")
        else None
    )
    return RecoveryRow(
        {
            "resumed_once": True,
            "thread_id": tid,
            "prior_checkpoint_ref": prior_ref,
            "new_checkpoint_ref": new_ref,
            "next_interrupt": resume_mod.detect_interrupt(final_state, tid),
            "final_state": final_state,
        }
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite plan, conflict, stream, and material ops for workspaces."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NamedTuple
from urllib.parse import quote

from mcp_server_phytomni.contracts.bot_run_config import SCHEMA_VERSION, Row

from ._workspace_schema import (
    FIELD_EXTRACTORS,
    SCHEMA_DDL,
    TABLE_SPECS,
    KeyConflictError,
    RowWriteCtx,
)
from .materials import (
    DEFAULT_MAX_MATERIAL_BYTES,
    DEFAULT_MAX_WORKSPACE_BYTES,
    SCOPE_MODES,
    MountChecker,
    utc_now_ms,
    validate_local_root,
    verify_material,
    workspace_material_bytes,
)
from .recording import (
    FORBIDDEN_PROJECTION_KEYS,
    encode_canonical_json,
    fail,
    hash_canonical_json,
    is_collection,
    is_sequence,
    opt_token,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "CommitMaterialCfg",
    "META_KEY",
    "WORKSPACE_FORMAT_VERSION",
    "WorkspacePlan",
    "atomic_exec",
    "atomic_read",
    "canonical_text_and_sha",
    "insert_event_row",
    "is_busy_error",
    "open_and_init_db",
    "parse_plan",
    "req_id",
    "upsert_spec_row",
    "upsert_stream_watermark",
    "verify_commit_material",
    "verify_existing_db_readonly",
]

WORKSPACE_FORMAT_VERSION: Final[str] = "c5-workspace-v1"
META_KEY: Final[str] = "c5_workspace"
_PLAN_REQUIRED: Final[frozenset[str]] = word_set("experiment_id plan_digest")
_PLAN_ALLOWED: Final[frozenset[str]] = _PLAN_REQUIRED | word_set(
    "schema_version projection_digest batch_id executor_repo scope_mode "
    "allowed_stages assigned_cells"
)
_CELL_REQUIRED: Final[frozenset[str]] = word_set(
    "cell_id scenario_id replicate_id arm_id"
)
_CELL_ALLOWED: Final[frozenset[str]] = _CELL_REQUIRED | word_set(
    "cohort_tier sampling_rule_id seed_requested"
)


class WorkspacePlan(NamedTuple):
    """Validated frozen workspace plan metadata."""

    experiment_id: str
    plan_digest: str
    projection_digest: str | None
    batch_id: str
    executor_repo: str
    scope_mode: str
    allowed_stages: frozenset[str]
    assigned_cells: tuple[dict[str, Any], ...]
    plan_json: str
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class CommitMaterialCfg:
    """Workspace material boundary parameters checked before commit."""

    materials_root: Path
    experiment_id: str
    scope_mode: str
    stage_key: str
    max_material_bytes: int
    max_workspace_bytes: int
    mount_checker: MountChecker | None


def req_id(rec: Mapping[str, Any], key: str, prefix: str) -> str:
    """Extract a required contract ID from ``rec[key]``."""
    return require_token(rec.get(key), "id", f"{prefix}.{key}")


def canonical_text_and_sha(
    payload: Mapping[str, Any], path: str
) -> tuple[str, str]:
    """Serialize ``payload`` to canonical JSON text and its SHA-256 digest."""
    raw = encode_canonical_json(thaw_strict_json(payload, path), path)
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def is_busy_error(exc: sqlite3.Error) -> bool:
    """Return True when ``exc`` signals SQLite lock contention."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    base_code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
    if base_code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return True
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _run_sqlite_tx[T](
    conn: sqlite3.Connection,
    begin_sql: str,
    body: Callable[[sqlite3.Connection], T],
) -> T:
    """Execute ``body`` inside ``begin_sql`` with deterministic rollback."""
    conn.execute(begin_sql)
    try:
        result = body(conn)
        conn.execute("COMMIT")
        return result
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def atomic_exec[T](
    conn: sqlite3.Connection, body: Callable[[sqlite3.Connection], T]
) -> T:
    """Run ``body`` inside one ``BEGIN IMMEDIATE`` SQLite transaction."""
    return _run_sqlite_tx(conn, "BEGIN IMMEDIATE", body)


def atomic_read[T](
    conn: sqlite3.Connection, body: Callable[[sqlite3.Connection], T]
) -> T:
    """Run ``body`` inside one ``BEGIN DEFERRED`` consistent read snapshot."""
    return _run_sqlite_tx(conn, "BEGIN DEFERRED", body)


def _scan_forbidden_plan_keys(node: Any) -> None:
    """Recursively reject case-insensitive ``FORBIDDEN_PROJECTION_KEYS``."""
    if isinstance(node, Mapping):
        for raw_key, value in node.items():
            if str(raw_key).lower() in FORBIDDEN_PROJECTION_KEYS:
                fail("forbidden_projection_field", "plan.<key>")
            _scan_forbidden_plan_keys(value)
    elif is_sequence(node):
        for item in node:
            _scan_forbidden_plan_keys(item)


def _parse_assigned_cells(raw_cells: Any) -> tuple[dict[str, Any], ...]:
    """Validate closed ``assigned_cells`` sequence and required cell IDs."""
    if not is_sequence(raw_cells):
        fail("invalid_type", "plan.assigned_cells")
    cells: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_cells):
        path = f"plan.assigned_cells[{idx}]"
        if not isinstance(entry, Mapping):
            fail("invalid_type", path)
        validate_option_keys(
            entry, required=_CELL_REQUIRED, allowed=_CELL_ALLOWED, prefix=path
        )
        thawed = thaw_strict_json(entry, path)
        for key in _CELL_REQUIRED:
            req_id(thawed, key, path)
        cells.append(thawed)
    return tuple(cells)


def parse_plan(raw_plan: Any) -> WorkspacePlan:
    """Strictly validate the closed, frozen workspace plan input."""
    if not isinstance(raw_plan, Mapping):
        fail("invalid_type", "plan")
    _scan_forbidden_plan_keys(raw_plan)
    validate_option_keys(
        raw_plan, required=_PLAN_REQUIRED, allowed=_PLAN_ALLOWED, prefix="plan"
    )
    if "schema_version" in raw_plan:
        sv = raw_plan["schema_version"]
        if (
            isinstance(sv, bool)
            or not isinstance(sv, int)
            or (sv != SCHEMA_VERSION)
        ):
            fail("invalid_schema_version", "plan.schema_version")
    scope_mode = raw_plan.get("scope_mode", "formal")
    if not isinstance(scope_mode, str) or scope_mode not in SCOPE_MODES:
        fail("invalid_scope_mode", "plan.scope_mode")
    if scope_mode == "business":
        fail("business_write_forbidden", "plan.scope_mode")
    executor_repo = raw_plan.get("executor_repo", "bot")
    if executor_repo not in ("bot", "manuscript"):
        fail("invalid_executor", "plan.executor_repo")
    raw_stages = raw_plan.get("allowed_stages")
    allowed: frozenset[str] = frozenset()
    if raw_stages is not None:
        if not is_collection(raw_stages):
            fail("invalid_type", "plan.allowed_stages")
        allowed = frozenset(
            require_token(v, "id", f"plan.allowed_stages[{i}]")
            for i, v in enumerate(raw_stages)
        )
    if scope_mode == "exploratory" and not allowed:
        fail("missing_field", "plan.allowed_stages")
    cells = _parse_assigned_cells(raw_plan.get("assigned_cells", ()))
    p_json, p_sha = canonical_text_and_sha(raw_plan, "plan")
    return WorkspacePlan(
        req_id(raw_plan, "experiment_id", "plan"),
        require_token(raw_plan["plan_digest"], "sha256", "plan.plan_digest"),
        opt_token(
            raw_plan.get("projection_digest"),
            "sha256",
            "plan.projection_digest",
        ),
        require_token(
            raw_plan.get("batch_id", "batch-default"), "id", "plan.batch_id"
        ),
        executor_repo,
        scope_mode,
        allowed,
        cells,
        p_json,
        p_sha,
    )


def verify_existing_db_readonly(db_path: Path, plan: WorkspacePlan) -> bool:
    """Inspect an existing DB read-only; reject symlinks, FIFOs, and drift."""
    try:
        st = os.lstat(db_path)
    except FileNotFoundError:
        return False
    except OSError:
        fail("legacy_db_forbidden", "workspace.db")
    if stat.S_ISLNK(st.st_mode):
        fail("symlink_forbidden", "workspace.db")
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        fail("legacy_db_forbidden", "workspace.db")
    try:
        ro_conn = sqlite3.connect(
            f"file:{quote(str(db_path))}?mode=ro",
            uri=True,
            isolation_level=None,
        )
    except sqlite3.Error:
        fail("legacy_db_forbidden", "workspace.db")
    try:
        ro_conn.row_factory = sqlite3.Row
        tables = {
            r[0]
            for r in ro_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "workspace_meta" not in tables:
            fail("legacy_db_forbidden", "workspace.db")
        row = ro_conn.execute(
            "SELECT format_version, schema_version, experiment_id, "
            "plan_digest, scope_mode, allowed_stages_json, batch_id, "
            "projection_digest, plan_canonical_sha256, intake_halted "
            "FROM workspace_meta WHERE meta_key=?",
            (META_KEY,),
        ).fetchone()
        if (
            row is None
            or row["format_version"] != WORKSPACE_FORMAT_VERSION
            or row["schema_version"] != SCHEMA_VERSION
        ):
            fail("legacy_db_forbidden", "workspace.db")
        expected_meta = (
            plan.experiment_id,
            plan.plan_digest,
            plan.scope_mode,
            json.dumps(sorted(plan.allowed_stages)),
            plan.batch_id,
            plan.projection_digest,
            plan.plan_sha256,
        )
        actual_meta = (
            row["experiment_id"],
            row["plan_digest"],
            row["scope_mode"],
            row["allowed_stages_json"],
            row["batch_id"],
            row["projection_digest"],
            row["plan_canonical_sha256"],
        )
        if actual_meta != expected_meta:
            fail("workspace_plan_mismatch", "workspace.plan")
        return bool(row["intake_halted"])
    except sqlite3.Error:
        fail("legacy_db_forbidden", "workspace.db")
    finally:
        ro_conn.close()


def _seed_workspace_schema(
    conn: sqlite3.Connection, plan: WorkspacePlan
) -> None:
    """Create C5 tables/indexes and freeze plan + assignments atomically."""
    meta_sql = (
        "INSERT INTO workspace_meta (meta_key, format_version, "
        "schema_version, experiment_id, plan_digest, projection_digest, "
        "batch_id, scope_mode, allowed_stages_json, plan_json, "
        "plan_canonical_sha256, created_at, intake_halted, halt_reason) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,NULL)"
    )
    asg_sql = (
        "INSERT INTO planned_assignments (experiment_id, cell_id, "
        "scenario_id, replicate_id, arm_id, executor_repo, batch_id, "
        "payload_json, payload_sha256) VALUES (?,?,?,?,?,?,?,?,?)"
    )

    def _seed(tx: sqlite3.Connection) -> None:
        for ddl in SCHEMA_DDL:
            tx.execute(ddl)
        if not tx.execute(
            "SELECT 1 FROM workspace_meta WHERE meta_key=?", (META_KEY,)
        ).fetchone():
            meta = (
                META_KEY,
                WORKSPACE_FORMAT_VERSION,
                SCHEMA_VERSION,
                *plan[:4],
                plan.scope_mode,
                json.dumps(sorted(plan.allowed_stages)),
                plan.plan_json,
                plan.plan_sha256,
                utc_now_ms(),
            )
            tx.execute(meta_sql, meta)
        for idx, cell in enumerate(plan.assigned_cells):
            p = f"plan.assigned_cells[{idx}]"
            cid = req_id(cell, "cell_id", p)
            c_json, c_sha = canonical_text_and_sha(cell, p)
            prior = tx.execute(
                "SELECT payload_sha256 FROM planned_assignments "
                "WHERE experiment_id=? AND cell_id=?",
                (plan.experiment_id, cid),
            ).fetchone()
            if prior is not None:
                if prior["payload_sha256"] != c_sha:
                    fail("workspace_plan_mismatch", "plan.assigned_cells")
                continue
            tri = tuple(
                req_id(cell, k, p)
                for k in ("scenario_id", "replicate_id", "arm_id")
            )
            tx.execute(
                asg_sql,
                (
                    plan.experiment_id,
                    cid,
                    *tri,
                    plan.executor_repo,
                    plan.batch_id,
                    c_json,
                    c_sha,
                ),
            )

    atomic_exec(conn, _seed)


def open_and_init_db(
    db_path: Path, busy_timeout_ms: int, plan: WorkspacePlan
) -> tuple[sqlite3.Connection, bool]:
    """Verify compatibility read-only, then open WAL SQLite and seed schema."""
    halted = verify_existing_db_readonly(db_path, plan)
    try:
        conn = sqlite3.connect(
            str(db_path),
            timeout=max(1.0, busy_timeout_ms / 1000.0),
            isolation_level=None,
        )
    except sqlite3.Error as exc:
        fail(
            (
                "workspace_busy"
                if is_busy_error(exc)
                else "workspace_open_failed"
            ),
            "workspace.db",
        )
    try:
        try:
            conn.row_factory = sqlite3.Row
            for pragma in (
                f"busy_timeout={busy_timeout_ms}",
                "foreign_keys=ON",
                "journal_mode=WAL",
                "synchronous=FULL",
            ):
                conn.execute(f"PRAGMA {pragma}")
            _seed_workspace_schema(conn, plan)
        except sqlite3.Error as exc:
            fail(
                (
                    "workspace_busy"
                    if is_busy_error(exc)
                    else "workspace_open_failed"
                ),
                "workspace.db",
            )
        return conn, halted
    except BaseException:
        conn.close()
        raise


def _check_idempotent_row(
    conn: sqlite3.Connection,
    table: str,
    where_sql: str,
    key_params: tuple[Any, ...],
    incoming_sha: str,
) -> bool:
    """Return True if matching row already exists; raise on hash conflict."""
    row = conn.execute(
        f"SELECT payload_sha256 FROM {table} WHERE {where_sql}", key_params
    ).fetchone()
    if row is None:
        return False
    existing_sha = str(row["payload_sha256"])
    if existing_sha == incoming_sha:
        return True
    key_digest = hash_canonical_json(list(key_params), f"{table}.key")
    raise KeyConflictError(table, key_digest, existing_sha, incoming_sha)


def _check_secondary_unique(
    conn: sqlite3.Connection,
    table: str,
    uq_cols: tuple[str, ...],
    col_map: Mapping[str, Any],
    incoming_sha: str,
) -> None:
    """Quarantine-signal when a secondary unique key hits a distinct row."""
    uq_vals = tuple(col_map[col] for col in uq_cols)
    where_sql = " AND ".join(f"{col}=?" for col in uq_cols)
    row = conn.execute(
        f"SELECT payload_sha256 FROM {table} WHERE {where_sql}", uq_vals
    ).fetchone()
    if row is not None:
        key_digest = hash_canonical_json(list(uq_vals), f"{table}.key")
        raise KeyConflictError(
            table, key_digest, str(row["payload_sha256"]), incoming_sha
        )


def upsert_stream_watermark(
    conn: sqlite3.Connection,
    params: tuple[str, str, str, str, int],
    *,
    err_path: str = "events.stream_id",
) -> None:
    """Verify unified stream ownership and contiguous sequence numbers."""
    exp_id, cell_id, producer_id, stream_id, seq = params
    owner_row = conn.execute(
        "SELECT cell_id, producer_id, last_seq FROM stream_watermarks "
        "WHERE experiment_id=? AND stream_id=?",
        (exp_id, stream_id),
    ).fetchone()
    if owner_row is None:
        if seq not in (0, 1):
            fail("event_seq_gap", "events.seq")
        conn.execute(
            "INSERT INTO stream_watermarks "
            "(experiment_id, producer_id, stream_id, cell_id, last_seq) "
            "VALUES (?,?,?,?,?)",
            (exp_id, producer_id, stream_id, cell_id, seq),
        )
        return
    if (
        owner_row["cell_id"] != cell_id
        or owner_row["producer_id"] != producer_id
    ):
        fail("cross_cell_stream", err_path)
    if seq == 0:
        return
    if seq != int(owner_row["last_seq"]) + 1:
        fail("event_seq_gap", "events.seq")
    conn.execute(
        "UPDATE stream_watermarks SET last_seq=? "
        "WHERE experiment_id=? AND producer_id=? AND stream_id=?",
        (seq, exp_id, producer_id, stream_id),
    )


def insert_event_row(
    conn: sqlite3.Connection, exp_id: str, raw_event: Any
) -> None:
    """Validate and insert one event row enforcing ownership & contiguity."""
    if not isinstance(raw_event, Mapping):
        fail("invalid_type", "events")
    if req_id(raw_event, "experiment_id", "events") != exp_id:
        fail("parent_mismatch", "events.experiment_id")
    cid, pid, eid, sid = (
        req_id(raw_event, k, "events")
        for k in ("cell_id", "producer_id", "event_id", "stream_id")
    )
    seq = require_int(raw_event.get("seq"), "events.seq", minimum=1)
    p_json, p_sha = canonical_text_and_sha(raw_event, "events")
    owner_row = conn.execute(
        "SELECT cell_id, producer_id FROM stream_watermarks "
        "WHERE experiment_id=? AND stream_id=?",
        (exp_id, sid),
    ).fetchone()
    if owner_row is not None and (
        owner_row["cell_id"] != cid or owner_row["producer_id"] != pid
    ):
        fail("cross_cell_stream", "events.stream_id")
    if _check_idempotent_row(
        conn,
        "events",
        "experiment_id=? AND producer_id=? AND event_id=?",
        (exp_id, pid, eid),
        p_sha,
    ):
        return
    _check_secondary_unique(
        conn,
        "events",
        ("experiment_id", "stream_id", "seq"),
        {"experiment_id": exp_id, "stream_id": sid, "seq": seq},
        p_sha,
    )
    upsert_stream_watermark(conn, (exp_id, cid, pid, sid, seq))
    conn.execute(
        "INSERT INTO events (experiment_id, cell_id, producer_id, event_id, "
        "stream_id, seq, payload_json, payload_sha256) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (exp_id, cid, pid, eid, sid, seq, p_json, p_sha),
    )


def _resolve_work_unit_overrides(
    conn: sqlite3.Connection, ctx: RowWriteCtx, rec: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind work_unit scope_mode to workspace and resolve stage_key."""
    if "scope_mode" in rec:
        raw_mode = rec["scope_mode"]
        if not isinstance(raw_mode, str) or raw_mode not in SCOPE_MODES:
            fail("invalid_scope_mode", "work_units.scope_mode")
        if raw_mode == "business":
            fail("business_write_forbidden", "work_units.scope_mode")
        if raw_mode != ctx.scope_mode:
            fail("workspace_scope_mismatch", "work_units.scope_mode")
        resolved_mode = raw_mode
    else:
        resolved_mode = ctx.scope_mode
    cid = req_id(rec, "cell_id", "work_units")
    rid = req_id(rec, "run_id", "work_units")
    sid = req_id(rec, "stage_id", "work_units")
    parent_stage = conn.execute(
        "SELECT stage_key FROM stages "
        "WHERE experiment_id=? AND cell_id=? AND run_id=? AND stage_id=?",
        (ctx.experiment_id, cid, rid, sid),
    ).fetchone()
    if "stage_key" in rec and rec["stage_key"] is not None:
        resolved_stage = req_id(rec, "stage_key", "work_units")
        if (
            parent_stage is not None
            and str(parent_stage["stage_key"]) != resolved_stage
        ):
            fail("parent_mismatch", "work_units.stage_key")
    elif parent_stage is not None:
        resolved_stage = str(parent_stage["stage_key"])
    else:
        fail("missing_field", "work_units.stage_key")
    if (
        ctx.scope_mode == "exploratory"
        and resolved_stage not in ctx.allowed_stages
    ):
        fail("stage_not_authorized", "work_units.stage_key")
    return {"stage_key": resolved_stage, "scope_mode": resolved_mode}


def _enforce_row_domain(
    conn: sqlite3.Connection,
    ctx: RowWriteCtx,
    table: str,
    rec: Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce scope_mode and exploratory stage allowlist for ``table``."""
    if table == "stages":
        stage_key = req_id(rec, "stage_key", "stages")
        if (
            ctx.scope_mode == "exploratory"
            and stage_key not in ctx.allowed_stages
        ):
            fail("stage_not_authorized", "stages.stage_key")
        return {}
    if table == "work_units":
        return _resolve_work_unit_overrides(conn, ctx, rec)
    if table == "attempts" and ctx.scope_mode == "exploratory":
        cid = req_id(rec, "cell_id", "attempts")
        rid = req_id(rec, "run_id", "attempts")
        sid = req_id(rec, "stage_id", "attempts")
        row = conn.execute(
            "SELECT stage_key FROM stages "
            "WHERE experiment_id=? AND cell_id=? AND run_id=? AND stage_id=?",
            (ctx.experiment_id, cid, rid, sid),
        ).fetchone()
        if row is not None and str(row["stage_key"]) not in ctx.allowed_stages:
            fail("stage_not_authorized", "attempts.stage_key")
        return {}
    if table == "material_refs":
        raw_mode = rec.get("scope_mode")
        if raw_mode != ctx.scope_mode:
            fail("workspace_scope_mismatch", "material_refs.scope_mode")
        stage_key = req_id(rec, "stage_key", "material_refs")
        if (
            ctx.scope_mode == "exploratory"
            and stage_key not in ctx.allowed_stages
        ):
            fail("stage_not_authorized", "material_refs.stage_key")
    return {}


def upsert_spec_row(
    conn: sqlite3.Connection,
    ctx: RowWriteCtx,
    table: str,
    rec: Any,
    *,
    check_exp: bool = False,
) -> None:
    """Validate and idempotently insert one row enforcing all unique keys."""
    if not isinstance(rec, Mapping):
        fail("invalid_type", table)
    if check_exp and req_id(rec, "experiment_id", table) != ctx.experiment_id:
        fail("parent_mismatch", f"{table}.experiment_id")
    if table == "events":
        insert_event_row(conn, ctx.experiment_id, rec)
        return
    spec = TABLE_SPECS.get(table)
    if spec is None:
        fail("invalid_format", "fact.kind")
    overrides = _enforce_row_domain(conn, ctx, table, rec)
    pj, ps = canonical_text_and_sha(rec, table)
    extracted = (
        (
            overrides[col]
            if col in overrides
            else FIELD_EXTRACTORS[kind](rec, col, f"{table}.{col}")
        )
        for col, kind in spec.fields
    )
    vals = (ctx.experiment_id, *extracted, pj, ps)
    col_map = dict(zip(spec.columns, vals, strict=True))
    if _check_idempotent_row(
        conn,
        table,
        " AND ".join(f"{col}=?" for col in spec.key_cols),
        tuple(col_map[col] for col in spec.key_cols),
        ps,
    ):
        return
    for uq_cols in spec.unique_keys:
        _check_secondary_unique(conn, table, uq_cols, col_map, ps)
    placeholders = ",".join("?" for _ in spec.columns)
    conn.execute(
        f"INSERT INTO {table} ({','.join(spec.columns)}) "
        f"VALUES ({placeholders})",
        vals,
    )


def _check_material_grant_bounds(
    material_grant: Any, cfg: CommitMaterialCfg
) -> None:
    """Enforce workspace storage_root and byte caps on ``material_grant``."""
    if not isinstance(material_grant, Mapping):
        fail("invalid_type", "grant")
    raw_mc = material_grant.get("mount_checker")
    if raw_mc is not None and not callable(raw_mc):
        fail("invalid_type", "grant.mount_checker")
    checker: MountChecker | None = (
        (lambda p: str(raw_mc(p))) if raw_mc is not None else cfg.mount_checker
    )
    grant_root = validate_local_root(
        material_grant.get("storage_root"),
        err_path="grant.storage_root",
        mount_checker=checker,
    )
    if grant_root != cfg.materials_root:
        fail("material_storage_mismatch", "grant.storage_root")
    grant_max_mat = require_int(
        material_grant.get("max_material_bytes", DEFAULT_MAX_MATERIAL_BYTES),
        "grant.max_material_bytes",
        minimum=1,
    )
    grant_max_ws = require_int(
        material_grant.get("max_workspace_bytes", DEFAULT_MAX_WORKSPACE_BYTES),
        "grant.max_workspace_bytes",
        minimum=grant_max_mat,
    )
    if grant_max_mat > cfg.max_material_bytes:
        fail("material_too_large", "grant.max_material_bytes")
    if grant_max_ws > cfg.max_workspace_bytes:
        fail("workspace_capacity_exceeded", "grant.max_workspace_bytes")


def verify_commit_material(
    unit: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    material_grant: Row | None,
    cfg: CommitMaterialCfg,
) -> dict[str, Any] | None:
    """Verify persisted material bytes, grant bounds, and full ref binding."""
    raw_mat = unit.get("material")
    unit_ref = opt_token(unit.get("material_ref"), "id", "unit.material_ref")
    unit_sha = opt_token(
        unit.get("material_sha256"), "sha256", "unit.material_sha256"
    )
    unit_dig = opt_token(
        unit.get("material_digest"), "sha256", "unit.material_digest"
    )
    ckpt_ref = opt_token(
        checkpoint.get("material_ref"), "id", "checkpoint.material_ref"
    )
    ckpt_sha = opt_token(
        checkpoint.get("material_sha256"),
        "sha256",
        "checkpoint.material_sha256",
    )
    ckpt_dig = opt_token(
        checkpoint.get("material_digest"),
        "sha256",
        "checkpoint.material_digest",
    )
    if all(
        v is None
        for v in (
            raw_mat,
            unit_ref,
            unit_sha,
            unit_dig,
            ckpt_ref,
            ckpt_sha,
            ckpt_dig,
        )
    ):
        return None
    if raw_mat is None or material_grant is None:
        fail("material_unverified", "unit.material")
    _check_material_grant_bounds(material_grant, cfg)
    verified = verify_material(raw_mat, material_grant)
    if int(verified["size_bytes"]) > cfg.max_material_bytes:
        fail("material_too_large", "material.size_bytes")
    if workspace_material_bytes(cfg.materials_root) > cfg.max_workspace_bytes:
        fail("workspace_capacity_exceeded", "material.size_bytes")
    if verified["experiment_id"] != cfg.experiment_id:
        fail("parent_mismatch", "unit.material.experiment_id")
    if verified["scope_mode"] != cfg.scope_mode:
        fail("workspace_scope_mismatch", "unit.material.scope_mode")
    if verified["stage_key"] != cfg.stage_key:
        fail("material_stage_mismatch", "unit.material.stage_key")
    if unit_ref is not None and unit_ref != verified["material_ref"]:
        fail("material_digest_mismatch", "unit.material_ref")
    if (unit_sha is not None and unit_sha != verified["sha256"]) or (
        unit_dig is not None and unit_dig != verified["sha256"]
    ):
        fail("material_digest_mismatch", "unit.material_sha256")
    if (
        ckpt_ref != verified["material_ref"]
        or ckpt_sha != verified["sha256"]
        or (ckpt_dig is not None and ckpt_dig != verified["sha256"])
    ):
        fail("material_digest_mismatch", "checkpoint.material_sha256")
    return thaw_strict_json(verified, "unit.material")

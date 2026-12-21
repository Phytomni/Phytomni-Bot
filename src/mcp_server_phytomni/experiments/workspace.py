# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Single-host SQLite WAL workspace for C5 plans, hierarchy, and commits.

Contract: Spec §4 composite keys and unique indexes for plans, hierarchy
(scenarios/turns/runs/stages/work_units/attempts), events, checkpoints,
materials, and conflict quarantine. Single-host SQLite only (WAL, FK=ON,
synchronous=FULL, busy_timeout, BEGIN IMMEDIATE); no cross-host mutex.
Enforces scope/material caps, idempotency, conflict quarantine, and safe
close/rollback (halt intake, preserve isolated copy, never auto-delete).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    Rows,
    freeze_row,
)

from ._recovery_backup import (
    WorkspaceBackupHooks,
    backup_workspace_consistent,
    quiesce_workspace_and_reconcile,
    register_workspace_backup_hooks,
)
from ._workspace_ops import (
    META_KEY,
    WORKSPACE_FORMAT_VERSION,
    CommitMaterialCfg,
    atomic_exec,
    atomic_read,
    insert_event_row,
    is_busy_error,
    open_and_init_db,
    parse_plan,
    req_id,
    upsert_spec_row,
    upsert_stream_watermark,
    verify_commit_material,
)
from ._workspace_schema import (
    COUNTABLE_TABLES,
    TABLE_ORDER,
    KeyConflictError,
    RowWriteCtx,
)
from .budget import (
    BudgetStore,
    register_budget_store,
)
from .budget import (
    consume as budget_consume,
)
from .budget import (
    reserve as budget_reserve,
)
from .budget import (
    settle as budget_settle,
)
from .materials import (
    DEFAULT_MAX_MATERIAL_BYTES,
    DEFAULT_MAX_WORKSPACE_BYTES,
    SCOPE_MODES,
    MountChecker,
    list_unreferenced_materials,
    utc_now_ms,
    validate_local_root,
)
from .recording import (
    ExperimentError,
    fail,
    is_sequence,
    opt_token,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "WORKSPACE_FORMAT_VERSION",
    "Workspace",
    "WorkspaceOptions",
    "backup_workspace_consistent",
    "open_workspace",
    "quiesce_workspace_and_reconcile",
]

_DEFAULT_BUSY_TIMEOUT_MS: Final[int] = 5000
_WS_OPT_KEYS: Final[frozenset[str]] = word_set(
    "mount_checker busy_timeout_ms max_material_bytes max_workspace_bytes "
    "authority"
)
_COMMIT_ERRORS: Final[tuple[type[Exception], ...]] = (
    sqlite3.Error,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
)

type CommitHook = Callable[[sqlite3.Connection], None]


@dataclass(frozen=True, slots=True)
class _WorkspaceConfig:
    """Immutable workspace configuration stored on ``Workspace``."""

    root: Path
    materials_root: Path
    partition: tuple[str, str]
    scope_mode: str
    allowed_stages: frozenset[str]
    byte_caps: tuple[int, int]
    mount_checker: MountChecker | None


@dataclass(frozen=True, slots=True)
class _PreparedUnitCommit:
    """Validated unit, checkpoint, material, events, and stream watermark."""

    clean_unit: dict[str, Any]
    clean_ckpt: dict[str, Any]
    verified_mat: dict[str, Any] | None
    events: tuple[dict[str, Any], ...]
    stream_id: str | None
    producer_id: str | None
    stream_watermark: int


class WorkspaceOptions(TypedDict, total=False):
    """Optional controls accepted by ``open_workspace``."""

    mount_checker: MountChecker | None
    busy_timeout_ms: int
    max_material_bytes: int
    max_workspace_bytes: int
    authority: tuple[Row, Row] | None


def _validate_checkpoint_events(
    raw_events: Any, experiment_id: str, cell_id: str
) -> tuple[dict[str, Any], ...]:
    """Validate checkpoint event list types and experiment/cell ownership."""
    if not is_sequence(raw_events):
        fail("invalid_type", "checkpoint.events")
    out: list[dict[str, Any]] = []
    for idx, ev in enumerate(raw_events):
        path = f"checkpoint.events[{idx}]"
        if not isinstance(ev, Mapping):
            fail("invalid_type", path)
        thawed = thaw_strict_json(ev, path)
        if thawed.get("experiment_id") != experiment_id:
            fail("parent_mismatch", f"{path}.experiment_id")
        if thawed.get("cell_id") != cell_id:
            fail("parent_mismatch", f"{path}.cell_id")
        out.append(thawed)
    return tuple(out)


def _verify_checkpoint_watermark(
    conn: sqlite3.Connection,
    experiment_id: str,
    cell_id: str,
    prepared: _PreparedUnitCommit,
) -> None:
    """Verify checkpoint stream ownership and watermark match persisted DB."""
    if prepared.stream_id is None:
        if prepared.stream_watermark != 0:
            fail("stream_watermark_mismatch", "checkpoint.stream_watermark")
        return
    row = conn.execute(
        "SELECT cell_id, producer_id, last_seq FROM stream_watermarks "
        "WHERE experiment_id=? AND stream_id=?",
        (experiment_id, prepared.stream_id),
    ).fetchone()
    if row is not None:
        if row["cell_id"] != cell_id or (
            prepared.producer_id is not None
            and row["producer_id"] != prepared.producer_id
        ):
            fail("cross_cell_stream", "checkpoint.stream_id")
        actual_wm = int(row["last_seq"])
    else:
        actual_wm = 0
    if actual_wm != prepared.stream_watermark:
        fail("stream_watermark_mismatch", "checkpoint.stream_watermark")


class Workspace:
    """Isolated single-host SQLite WAL workspace for one C5 experiment."""

    def __init__(
        self,
        config: _WorkspaceConfig,
        conn: sqlite3.Connection,
        *,
        halted: bool = False,
        authority: tuple[Row, Row] | None = None,
    ) -> None:
        self._config = config
        self._conn: sqlite3.Connection | None = conn
        self._halted = halted
        grant, scope = (None, None) if authority is None else authority
        register_budget_store(
            self,
            BudgetStore(
                partition=config.partition,
                run_write_tx=self._run_write_tx,
                run_read_tx=self._run_read_tx,
                fetch_one=self._fetch_one,
                fetch_all=self._fetch_all,
                authority=(grant, scope),
            ),
        )
        register_workspace_backup_hooks(
            self,
            WorkspaceBackupHooks(
                partition=config.partition,
                materials_root=config.materials_root,
                mount_checker=config.mount_checker,
                is_halted=lambda: self.is_halted,
                halt_intake=self.halt_intake,
                require_open_conn=self._require_open_conn,
                run_read_tx=self._run_read_tx,
            ),
        )

    @property
    def root(self) -> Path:
        """Return the isolated local root directory."""
        return self._config.root

    @property
    def materials_root(self) -> Path:
        """Return the private local directory storing opaque material blobs."""
        return self._config.materials_root

    @property
    def experiment_id(self) -> str:
        """Return the frozen experiment identifier bound to this workspace."""
        return self._config.partition[0]

    @property
    def scope_mode(self) -> str:
        """Return the execution scope (``formal`` or ``exploratory``)."""
        return self._config.scope_mode

    @property
    def is_halted(self) -> bool:
        """Return True when rollback halted new intake on this workspace."""
        if not self._halted and self._conn is not None:
            row = self._fetch_one(
                "SELECT intake_halted FROM workspace_meta WHERE meta_key=?",
                (META_KEY,),
            )
            if row is not None and bool(row["intake_halted"]):
                self._halted = True
        return self._halted

    def _row_ctx(self) -> RowWriteCtx:
        """Build the immutable row-write domain context for this workspace."""
        return RowWriteCtx(
            experiment_id=self.experiment_id,
            scope_mode=self._config.scope_mode,
            allowed_stages=self._config.allowed_stages,
        )

    def _require_open_conn(
        self, *, for_write: bool = False
    ) -> sqlite3.Connection:
        """Return the active SQLite connection or raise a sanitized error."""
        if self._conn is None:
            fail("workspace_closed", "workspace")
        if for_write and self._halted:
            fail("workspace_halted", "workspace")
        return self._conn

    def _fetch_all(
        self, sql: str, params: tuple[Any, ...]
    ) -> list[sqlite3.Row]:
        """Run one read-only SQL query against the open connection."""
        conn = self._require_open_conn()
        try:
            return conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            fail(
                (
                    "workspace_busy"
                    if is_busy_error(exc)
                    else "workspace_read_failed"
                ),
                "workspace.db",
            )

    def _fetch_one(
        self, sql: str, params: tuple[Any, ...]
    ) -> sqlite3.Row | None:
        """Fetch at most one row from the open SQLite connection."""
        conn = self._require_open_conn()
        try:
            return conn.execute(sql, params).fetchone()
        except sqlite3.Error as exc:
            fail(
                (
                    "workspace_busy"
                    if is_busy_error(exc)
                    else "workspace_read_failed"
                ),
                "workspace.db",
            )

    def _quarantine_conflict(self, conflict: KeyConflictError) -> None:
        """Record a sanitized conflict entry in ``conflict_quarantine``."""
        params = (
            self.experiment_id,
            conflict.table_name,
            conflict.key_digest,
            conflict.existing_sha256,
            conflict.incoming_sha256,
            "key_conflict",
            utc_now_ms(),
        )
        sql = (
            "INSERT INTO conflict_quarantine (experiment_id, table_name, "
            "key_digest, existing_sha256, incoming_sha256, reason_code, "
            "detected_at) VALUES (?,?,?,?,?,?,?)"
        )
        try:
            atomic_exec(
                self._require_open_conn(), lambda tx: tx.execute(sql, params)
            )
        except sqlite3.Error as exc:
            fail(
                (
                    "workspace_busy"
                    if is_busy_error(exc)
                    else "workspace_commit_failed"
                ),
                conflict.table_name,
            )

    def _run_read_tx[T](
        self, body: Callable[[sqlite3.Connection], T], *, err_path: str
    ) -> T:
        """Execute ``body`` inside one ``BEGIN DEFERRED`` read snapshot."""
        conn = self._require_open_conn()
        try:
            return atomic_read(conn, body)
        except ExperimentError:
            raise
        except sqlite3.Error as exc:
            fail(
                (
                    "workspace_busy"
                    if is_busy_error(exc)
                    else "workspace_read_failed"
                ),
                err_path,
            )

    def _run_write_tx[T](
        self, body: Callable[[sqlite3.Connection], T], *, err_path: str
    ) -> T:
        """Execute ``body`` inside one short ``BEGIN IMMEDIATE`` write tx."""
        conn = self._require_open_conn(for_write=True)

        def _guarded(tx: sqlite3.Connection) -> T:
            row = tx.execute(
                "SELECT intake_halted FROM workspace_meta WHERE meta_key=?",
                (META_KEY,),
            ).fetchone()
            if row is not None and bool(row["intake_halted"]):
                self._halted = True
                fail("workspace_halted", "workspace")
            return body(tx)

        try:
            return atomic_exec(conn, _guarded)
        except KeyConflictError as conflict:
            self._quarantine_conflict(conflict)
            fail("key_conflict", conflict.table_name)
        except ExperimentError:
            raise
        except sqlite3.IntegrityError:
            fail("integrity_violation", err_path)
        except sqlite3.OperationalError as exc:
            if is_busy_error(exc):
                fail("workspace_busy", err_path)
            fail("workspace_commit_failed", err_path)
        except _COMMIT_ERRORS:
            fail("workspace_commit_failed", err_path)

    def _validate_unit_header(
        self, unit: Any, checkpoint: Any
    ) -> tuple[str, str]:
        """Validate unit/checkpoint scope, stage allowlist, and parent IDs."""
        if not isinstance(unit, Mapping):
            fail("invalid_type", "unit")
        if not isinstance(checkpoint, Mapping):
            fail("invalid_type", "checkpoint")
        unit_mode = unit.get("scope_mode", self.scope_mode)
        if not isinstance(unit_mode, str) or unit_mode not in SCOPE_MODES:
            fail("invalid_scope_mode", "unit.scope_mode")
        if unit_mode == "business":
            fail("business_write_forbidden", "unit.scope_mode")
        if unit_mode != self.scope_mode:
            fail("workspace_scope_mismatch", "unit.scope_mode")
        stage_key = req_id(unit, "stage_key", "unit")
        if (
            self.scope_mode == "exploratory"
            and stage_key not in self._config.allowed_stages
        ):
            fail("stage_not_authorized", "unit.stage_key")
        if (
            unit.get("experiment_id") != self.experiment_id
            or checkpoint.get("experiment_id") != self.experiment_id
        ):
            fail("parent_mismatch", "unit.experiment_id")
        for key in (
            "cell_id",
            "run_id",
            "stage_id",
            "work_unit_id",
            "stage_key",
        ):
            if unit.get(key) != checkpoint.get(key):
                fail("checkpoint_mismatch", f"checkpoint.{key}")
        return req_id(unit, "cell_id", "unit"), stage_key

    def _prepare_unit_commit(
        self, unit: Row, checkpoint: Row, material_grant: Row | None
    ) -> _PreparedUnitCommit:
        """Validate scope, hierarchy match, materials, and events."""
        cell_id, stage_key = self._validate_unit_header(unit, checkpoint)
        max_mat, max_ws = self._config.byte_caps
        mat_cfg = CommitMaterialCfg(
            materials_root=self._config.materials_root,
            experiment_id=self.experiment_id,
            scope_mode=self._config.scope_mode,
            stage_key=stage_key,
            max_material_bytes=max_mat,
            max_workspace_bytes=max_ws,
            mount_checker=self._config.mount_checker,
        )
        verified_mat = verify_commit_material(
            unit, checkpoint, material_grant, mat_cfg
        )
        events = _validate_checkpoint_events(
            checkpoint.get("events", ()), self.experiment_id, cell_id
        )
        clean_unit = thaw_strict_json(unit, "unit")
        clean_unit.pop("material", None)
        clean_unit["checkpoint_id"] = req_id(
            checkpoint, "checkpoint_id", "checkpoint"
        )
        clean_ckpt = thaw_strict_json(checkpoint, "checkpoint")
        clean_ckpt.pop("events", None)
        return _PreparedUnitCommit(
            clean_unit=clean_unit,
            clean_ckpt=clean_ckpt,
            verified_mat=verified_mat,
            events=events,
            stream_id=opt_token(
                checkpoint.get("stream_id"), "id", "checkpoint.stream_id"
            ),
            producer_id=opt_token(
                checkpoint.get("producer_id"), "id", "checkpoint.producer_id"
            ),
            stream_watermark=require_int(
                checkpoint.get("stream_watermark", 0),
                "checkpoint.stream_watermark",
                minimum=0,
            ),
        )

    def commit_unit(
        self,
        unit: Row,
        checkpoint: Row,
        *,
        material_grant: Row | None = None,
        before_commit_hook: CommitHook | None = None,
    ) -> None:
        """Verify persisted material first, then atomically commit unit."""
        self._require_open_conn(for_write=True)
        if before_commit_hook is not None and not callable(before_commit_hook):
            fail("invalid_type", "before_commit_hook")
        prepared = self._prepare_unit_commit(unit, checkpoint, material_grant)
        ctx = self._row_ctx()
        cell_id = str(prepared.clean_unit["cell_id"])

        def _tx(conn: sqlite3.Connection) -> None:
            if prepared.verified_mat is not None:
                upsert_spec_row(
                    conn, ctx, "material_refs", prepared.verified_mat
                )
            upsert_spec_row(
                conn, ctx, "work_units", prepared.clean_unit, check_exp=True
            )
            upsert_spec_row(conn, ctx, "checkpoints", prepared.clean_ckpt)
            for ev in prepared.events:
                insert_event_row(conn, ctx.experiment_id, ev)
            _verify_checkpoint_watermark(
                conn, ctx.experiment_id, cell_id, prepared
            )
            if before_commit_hook is not None:
                before_commit_hook(conn)

        self._run_write_tx(_tx, err_path="commit_unit")

    def record_fact(self, kind: str, record: Row) -> None:
        """Atomically persist one validated C5 table record."""
        self.record_facts(((kind, record),))

    def record_facts(
        self,
        facts: Sequence[tuple[str, Row]],
        *,
        streams: Sequence[tuple[str, str, str]] = (),
    ) -> None:
        """Atomically persist a batch of C5 facts in parent-first order."""
        if not is_sequence(facts):
            fail("invalid_type", "facts")
        if not is_sequence(streams):
            fail("invalid_type", "streams")
        validated_streams: list[tuple[str, str, str]] = []
        for item in streams:
            if not is_sequence(item) or len(item) != 3:
                fail("invalid_type", "streams")
            validated_streams.append(
                (
                    require_token(item[0], "id", "streams.cell_id"),
                    require_token(item[1], "id", "streams.producer_id"),
                    require_token(item[2], "id", "streams.stream_id"),
                )
            )
        checked_facts: list[tuple[str, Row]] = []
        for item in facts:
            if not is_sequence(item) or len(item) != 2:
                fail("invalid_type", "facts")
            kind, rec = item[0], item[1]
            if not isinstance(kind, str) or not isinstance(rec, Mapping):
                fail("invalid_type", "facts")
            checked_facts.append((kind, rec))
        ctx = self._row_ctx()
        ordered = sorted(
            checked_facts, key=lambda pair: TABLE_ORDER.get(pair[0], 99)
        )

        def _tx(conn: sqlite3.Connection) -> None:
            for cid, pid, sid in validated_streams:
                upsert_stream_watermark(
                    conn,
                    (ctx.experiment_id, cid, pid, sid, 0),
                    err_path="stream_watermarks.stream_id",
                )
            for kind, record in ordered:
                upsert_spec_row(conn, ctx, kind, record, check_exp=True)

        self._run_write_tx(_tx, err_path="record_facts")

    def committed_unit_ids(self) -> tuple[str, ...]:
        """Return sorted distinct ``work_unit_id``s with checkpoints."""
        sql = (
            "SELECT DISTINCT work_unit_id FROM checkpoints "
            "WHERE experiment_id=? ORDER BY work_unit_id ASC"
        )
        return tuple(
            str(r["work_unit_id"])
            for r in self._fetch_all(sql, (self.experiment_id,))
        )

    def get_checkpoint(
        self,
        work_unit_id: str,
        *,
        cell_id: str | None = None,
        run_id: str | None = None,
        stage_id: str | None = None,
    ) -> Row | None:
        """Return the frozen checkpoint row for ``work_unit_id`` if present."""
        require_token(work_unit_id, "id", "work_unit_id")
        clauses = ["experiment_id=?", "work_unit_id=?"]
        params: list[Any] = [self.experiment_id, work_unit_id]
        for col, val in (
            ("cell_id", cell_id),
            ("run_id", run_id),
            ("stage_id", stage_id),
        ):
            if val is not None:
                require_token(val, "id", col)
                clauses.append(f"{col}=?")
                params.append(val)
        rows = self._fetch_all(
            "SELECT payload_json FROM checkpoints WHERE "
            + " AND ".join(clauses),
            tuple(params),
        )
        if not rows:
            return None
        if len(rows) > 1:
            fail("ambiguous_work_unit", "work_unit_id")
        return freeze_row(json.loads(str(rows[0]["payload_json"])))

    def has_work_unit(self, work_unit_id: str) -> bool:
        """Return True when ``work_unit_id`` exists in ``work_units``."""
        return (
            self._fetch_one(
                "SELECT 1 FROM work_units "
                "WHERE experiment_id=? AND work_unit_id=?",
                (self.experiment_id, work_unit_id),
            )
            is not None
        )

    def stream_watermark(self, producer_id: str, stream_id: str) -> int:
        """Return persisted watermark for one stream (0 when absent)."""
        row = self._fetch_one(
            "SELECT last_seq FROM stream_watermarks "
            "WHERE experiment_id=? AND producer_id=? AND stream_id=?",
            (self.experiment_id, producer_id, stream_id),
        )
        return 0 if row is None else int(row["last_seq"])

    def table_count(self, table_name: str) -> int:
        """Return persisted row count for an allowlisted workspace table."""
        if table_name not in COUNTABLE_TABLES:
            fail("invalid_format", "table_name")
        row = self._fetch_one(
            f"SELECT COUNT(*) FROM {table_name} WHERE experiment_id=?",
            (self.experiment_id,),
        )
        return int(row[0]) if row is not None else 0

    def conflicts(self) -> Rows:
        """Return quarantined conflict rows ordered by conflict_id."""
        rows = self._fetch_all(
            "SELECT conflict_id, experiment_id, table_name, key_digest, "
            "existing_sha256, incoming_sha256, reason_code, detected_at "
            "FROM conflict_quarantine WHERE experiment_id=? "
            "ORDER BY conflict_id ASC",
            (self.experiment_id,),
        )
        return tuple(freeze_row(dict(row)) for row in rows)

    def unreferenced_materials(self) -> tuple[str, ...]:
        """List crash/orphan blobs not referenced by any committed row."""
        rows = self._fetch_all(
            "SELECT material_ref FROM material_refs WHERE experiment_id=?",
            (self.experiment_id,),
        )
        return list_unreferenced_materials(
            self._config.materials_root,
            {str(row["material_ref"]) for row in rows},
            mount_checker=self._config.mount_checker,
        )

    def reserve(
        self,
        attempt: Row,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
    ) -> Row:
        """Reserve a single-use dispatch permit within this workspace."""
        return budget_reserve(self, attempt, grant=grant, scope=scope)

    def consume(
        self,
        permit: Row,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
        now_ts: str | None = None,
    ) -> None:
        """Consume a reserved permit at the final outbound release gate."""
        budget_consume(self, permit, grant=grant, scope=scope, now_ts=now_ts)

    def settle(
        self,
        receipt: Row,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
    ) -> Row:
        """Settle a dispatch permit using independent sent/unsent evidence."""
        return budget_settle(self, receipt, grant=grant, scope=scope)

    def halt_intake(self, reason: str = "rollback_halted") -> None:
        """Rollback control: halt all new writes while preserving this copy."""
        clean_reason = require_token(reason, "reason", "workspace.halt_reason")
        sql = (
            "UPDATE workspace_meta SET intake_halted=1, halt_reason=? "
            "WHERE meta_key=?"
        )
        try:
            atomic_exec(
                self._require_open_conn(),
                lambda tx: tx.execute(sql, (clean_reason, META_KEY)),
            )
        except sqlite3.Error as exc:
            fail(
                (
                    "workspace_busy"
                    if is_busy_error(exc)
                    else "workspace_commit_failed"
                ),
                "workspace",
            )
        self._halted = True

    def close(self) -> None:
        """Idempotently close the underlying SQLite connection."""
        conn = self._conn
        if conn is not None:
            self._conn = None
            conn.close()

    def __enter__(self) -> Workspace:
        """Return this open workspace for context-managed usage."""
        self._require_open_conn()
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        """Close the workspace connection deterministically on context exit."""
        self.close()


def _parse_authority_option(raw_auth: Any) -> tuple[Row, Row] | None:
    """Validate optional ``(grant, scope)`` authority pair for a workspace."""
    if raw_auth is None:
        return None
    if (
        not is_sequence(raw_auth)
        or len(raw_auth) != 2
        or not isinstance(raw_auth[0], Mapping)
        or not isinstance(raw_auth[1], Mapping)
    ):
        fail("invalid_type", "workspace.authority")
    return raw_auth[0], raw_auth[1]


def open_workspace(
    root: Path, plan: Row, **options: Unpack[WorkspaceOptions]
) -> Workspace:
    """Open or initialize a single-host isolated C5 SQLite workspace.

    Rejects production/repository paths, network/shared filesystems, symlinks,
    relative paths, ``business`` mode plans, and legacy/non-C5 SQLite files.
    """
    validate_option_keys(
        options, required=frozenset(), allowed=_WS_OPT_KEYS, prefix="workspace"
    )
    parsed_plan = parse_plan(plan)
    timeout_ms = require_int(
        options.get("busy_timeout_ms", _DEFAULT_BUSY_TIMEOUT_MS),
        "workspace.busy_timeout_ms",
        minimum=1,
    )
    mat_cap = require_int(
        options.get("max_material_bytes", DEFAULT_MAX_MATERIAL_BYTES),
        "workspace.max_material_bytes",
        minimum=1,
    )
    ws_cap = require_int(
        options.get("max_workspace_bytes", DEFAULT_MAX_WORKSPACE_BYTES),
        "workspace.max_workspace_bytes",
        minimum=mat_cap,
    )
    mount_checker = options.get("mount_checker")
    if mount_checker is not None and not callable(mount_checker):
        fail("invalid_type", "workspace.mount_checker")
    authority = _parse_authority_option(options.get("authority"))
    safe_root = validate_local_root(
        root, err_path="root", mount_checker=mount_checker
    )
    try:
        safe_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        fail("workspace_open_failed", "root")
    db_path = safe_root / "workspace.sqlite"
    materials_root = safe_root / "materials"
    if db_path.is_symlink() or materials_root.is_symlink():
        fail("symlink_forbidden", "workspace.db")
    conn, halted = open_and_init_db(db_path, timeout_ms, parsed_plan)
    cfg = _WorkspaceConfig(
        root=safe_root,
        materials_root=materials_root,
        partition=(parsed_plan.experiment_id, parsed_plan.executor_repo),
        scope_mode=parsed_plan.scope_mode,
        allowed_stages=parsed_plan.allowed_stages,
        byte_caps=(mat_cap, ws_cap),
        mount_checker=mount_checker,
    )
    return Workspace(cfg, conn, halted=halted, authority=authority)

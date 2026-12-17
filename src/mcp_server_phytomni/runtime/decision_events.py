# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Append-only observational SQLite WAL ledger for decision provenance."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import (
    Any,
    Literal,
    NamedTuple,
    NotRequired,
    TypedDict,
    Unpack,
    get_args,
)

from langgraph.config import get_config

from ..storage.path_policy import IdFactory
from .call_ledger import current_call_correlation, current_web_request_id
from .request_context import current_request_id, current_run_id
from .sqlite import sqlite_connection
from .task_manager import resolve_tasks_db_path

__all__ = [
    "ApprovalStepsOptions",
    "DecisionAction",
    "DecisionActor",
    "DecisionAttribution",
    "DecisionEvent",
    "DecisionEventInput",
    "DecisionEventQuery",
    "DecisionStage",
    "RoutingDecisionOptions",
    "backfill_current_request",
    "backfill_decision_execution_context",
    "backfill_decision_execution_context_best_effort",
    "backfill_execution",
    "begin_review_approval",
    "classify_approval_steps",
    "content_digest",
    "current_decision_operation_id",
    "decision_operation_context",
    "ensure_decision_events_schema",
    "finish_review_approval",
    "latest_decision_event",
    "list_decision_events",
    "new_decision_id",
    "proposal_digest_tag",
    "record_a2ui_proposal",
    "record_approval_steps",
    "record_decision_event",
    "record_decision_event_best_effort",
    "record_op",
    "record_routing_decision",
    "record_runtime_operate_decision",
    "resolve_decision_attribution",
    "resolve_run_attribution",
    "sanitize_evidence_refs",
    "sanitize_summary_digest",
]

_LOGGER = logging.getLogger(__name__)
DecisionStage = Literal[
    "routing", "proposal", "approval", "resume", "execution"
]
DecisionActor = Literal[
    "explicit_user",
    "predetermined_rule",
    "agent_proposal",
    "human_override",
    "unknown",
]
DecisionAction = Literal[
    "route",
    "propose",
    "edit",
    "approve",
    "reject",
    "cancel",
    "execute",
    "fail",
]
_VALID_FIELDS = {
    k: frozenset(get_args(t))
    for k, t in (
        ("stage", DecisionStage),
        ("actor", DecisionActor),
        ("action", DecisionAction),
    )
}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_FORBIDDEN_TEXT_RE = re.compile(
    r"(?:https?://\S*|obs://\S*|sk-[A-Za-z0-9._-]*|bearer\s+\S*)",
    re.IGNORECASE,
)
_DECISION_OPERATION_ID: ContextVar[str] = ContextVar(
    "phytomni_decision_operation_id", default=""
)

_CREATE_DDL = (
    "CREATE TABLE IF NOT EXISTS decision_events ("
    "decision_id TEXT PRIMARY KEY, parent_id TEXT, "
    "revision INTEGER NOT NULL CHECK (revision >= 1), "
    "execution_id TEXT, run_id TEXT, operation_id TEXT NOT NULL DEFAULT '', "
    "submission_id TEXT, request_id TEXT, web_request_id TEXT, "
    "stage TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, "
    "summary_digest TEXT NOT NULL DEFAULT '', "
    "evidence_refs TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, "
    "UNIQUE(execution_id, operation_id, stage, revision))"
)
_MIGRATE_COLS = (
    ("parent_id", "TEXT"),
    ("operation_id", "TEXT NOT NULL DEFAULT ''"),
    ("submission_id", "TEXT"),
    ("request_id", "TEXT"),
    ("web_request_id", "TEXT"),
    ("summary_digest", "TEXT NOT NULL DEFAULT ''"),
    ("evidence_refs", "TEXT NOT NULL DEFAULT '[]'"),
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_decision_events_exec_stage "
    "ON decision_events(execution_id, stage, revision)",
    "CREATE INDEX IF NOT EXISTS idx_decision_events_run_stage "
    "ON decision_events(run_id, stage, revision)",
    "CREATE INDEX IF NOT EXISTS idx_decision_events_request_id "
    "ON decision_events(request_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_decision_events_exec_dedup "
    "ON decision_events(execution_id, operation_id, stage, revision) "
    "WHERE execution_id IS NOT NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_decision_events_run_dedup "
    "ON decision_events(run_id, operation_id, stage, revision) "
    "WHERE execution_id IS NULL AND run_id IS NOT NULL",
)
_COLS = (
    "decision_id, parent_id, revision, execution_id, run_id, operation_id, "
    "submission_id, request_id, web_request_id, stage, actor, action, "
    "summary_digest, evidence_refs, created_at"
)


class _Scope(NamedTuple):
    execution_id: str | None
    run_id: str | None
    operation_id: str = ""
    db_path: str | None = None


class DecisionEvent(NamedTuple):
    """Persisted observational decision provenance event."""

    decision_id: str
    parent_id: str | None
    revision: int
    execution_id: str | None
    run_id: str | None
    operation_id: str
    submission_id: str | None
    request_id: str | None
    web_request_id: str | None
    stage: DecisionStage
    actor: DecisionActor
    action: DecisionAction
    summary_digest: str
    evidence_refs: tuple[str, ...]
    created_at: str


class DecisionAttribution(NamedTuple):
    """Third-party attribution summary derived strictly from logged events."""

    routing_actor: DecisionActor
    proposer: DecisionActor
    editor: DecisionActor | None
    approver: DecisionActor | None
    executor: DecisionActor | None
    executed: bool
    execution_outcome: str | None
    events: tuple[DecisionEvent, ...]


class DecisionEventInput(TypedDict):
    """Keyword contract for ``record_decision_event``."""

    stage: DecisionStage
    actor: DecisionActor
    action: DecisionAction
    summary_digest: str
    decision_id: NotRequired[str | None]
    parent_id: NotRequired[str | None]
    revision: NotRequired[int]
    execution_id: NotRequired[str | None]
    run_id: NotRequired[str | None]
    operation_id: NotRequired[str | None]
    submission_id: NotRequired[str | None]
    request_id: NotRequired[str | None]
    web_request_id: NotRequired[str | None]
    evidence_refs: NotRequired[Sequence[str] | None]
    created_at: NotRequired[str | None]
    db_path: NotRequired[str | None]


class DecisionEventQuery(TypedDict):
    """Optional filter contract for querying decision events."""

    execution_id: NotRequired[str | None]
    run_id: NotRequired[str | None]
    operation_id: NotRequired[str | None]
    request_id: NotRequired[str | None]
    stage: NotRequired[DecisionStage | None]
    limit: NotRequired[int]
    db_path: NotRequired[str | None]


class ApprovalStepsOptions(TypedDict):
    """Keyword contract for ``record_approval_steps``."""

    execution_id: str | None
    run_id: str | None
    operation_id: str
    base_revision: NotRequired[int]
    parent_id: NotRequired[str | None]
    prior_digest: NotRequired[str | None]
    evidence_refs: NotRequired[Sequence[str]]
    db_path: NotRequired[str | None]


class RoutingDecisionOptions(TypedDict):
    """Keyword contract for ``record_routing_decision``."""

    mode: str
    agent_label: str
    reason_code: str
    is_rule: bool
    is_explicit: bool
    execution_id: NotRequired[str | None]
    run_id: NotRequired[str | None]
    operation_id: NotRequired[str]
    request_id: NotRequired[str | None]
    evidence_refs: NotRequired[Sequence[str]]
    db_path: NotRequired[str | None]


def new_decision_id() -> str:
    """Mint an opaque decision event identifier."""
    return f"dec-{IdFactory().new_id('decision')}"


def current_decision_operation_id() -> str:
    """Return the active operation ID, or empty string when unscoped."""
    return _DECISION_OPERATION_ID.get()


@contextmanager
def decision_operation_context(operation_id: str | None) -> Iterator[str]:
    """Bind a non-null operation ID across a resume/control block."""
    normalized = _safe_id(operation_id) or ""
    token = _DECISION_OPERATION_ID.set(normalized)
    try:
        yield normalized
    finally:
        with suppress(ValueError):
            _DECISION_OPERATION_ID.reset(token)


def content_digest(value: object) -> str:
    """Return a bounded deterministic SHA-256 digest without raw payload."""
    raw = (
        json.dumps(
            value,
            sort_keys=True,
            default=str,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if isinstance(value, (Mapping, list, tuple))
        else ("" if value is None else str(value))
    )
    return f"sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def proposal_digest_tag(event: DecisionEvent | None) -> str | None:
    """Extract the ``sha256:...`` digest tag from a proposal event."""
    if event is None or "sha256:" not in event.summary_digest:
        return None
    return f"sha256:{event.summary_digest.split('sha256:', 1)[1][:16]}"


def sanitize_summary_digest(value: object) -> str:
    """Strip URLs/secrets and bound a summary digest to 256 characters."""
    if not isinstance(value, str):
        return ""
    return _FORBIDDEN_TEXT_RE.sub("[redacted]", value.strip())[:256]


def sanitize_evidence_refs(refs: Sequence[str] | None) -> tuple[str, ...]:
    """Return bounded, secret-free evidence reference identifiers."""
    if not refs:
        return ()
    cleaned: list[str] = []
    for item in refs:
        text = item.strip() if isinstance(item, str) else ""
        if text and not _FORBIDDEN_TEXT_RE.search(text):
            cleaned.append(text[:128])
            if len(cleaned) >= 16:
                break
    return tuple(cleaned)


def ensure_decision_events_schema(connection: sqlite3.Connection) -> None:
    """Create or additively migrate the ``decision_events`` table."""
    connection.execute(_CREATE_DDL)
    cols = {
        str(r[1])
        for r in connection.execute(
            "PRAGMA table_info(decision_events)"
        ).fetchall()
    }
    for name, ddl in _MIGRATE_COLS:
        if name not in cols:
            connection.execute(
                f"ALTER TABLE decision_events ADD COLUMN {name} {ddl}"
            )
    for stmt in _INDEXES:
        connection.execute(stmt)


def _safe_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if (
        not text
        or _SAFE_ID_RE.fullmatch(text) is None
        or _FORBIDDEN_TEXT_RE.search(text)
    ):
        return None
    return text


def _parse_refs(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return ()
    return (
        tuple(str(item) for item in parsed if isinstance(item, str))
        if isinstance(parsed, list)
        else ()
    )


def _opt_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _row_to_event(row: Sequence[Any]) -> DecisionEvent:
    return DecisionEvent(
        str(row[0]),
        _opt_str(row[1]),
        int(row[2]),
        _opt_str(row[3]),
        _opt_str(row[4]),
        str(row[5] or ""),
        _opt_str(row[6]),
        _opt_str(row[7]),
        _opt_str(row[8]),
        row[9],
        row[10],
        row[11],
        str(row[12] or ""),
        _parse_refs(row[13]),
        str(row[14]),
    )


def _table_exists(conn: sqlite3.Connection) -> bool:
    q = (
        "SELECT 1 FROM sqlite_master "
        "WHERE type='table' AND name='decision_events'"
    )
    return conn.execute(q).fetchone() is not None


def _lookup_existing(
    conn: sqlite3.Connection, ev: DecisionEvent
) -> DecisionEvent | None:
    if ev.execution_id is not None:
        where = (
            "execution_id = ? AND operation_id = ? "
            "AND stage = ? AND revision = ?"
        )
        key: tuple[Any, ...] = (
            ev.execution_id,
            ev.operation_id,
            ev.stage,
            ev.revision,
        )
    elif ev.run_id is not None:
        where = (
            "execution_id IS NULL AND run_id = ? AND operation_id = ? "
            "AND stage = ? AND revision = ?"
        )
        key = (ev.run_id, ev.operation_id, ev.stage, ev.revision)
    else:
        return None
    row = conn.execute(
        f"SELECT {_COLS} FROM decision_events WHERE {where} LIMIT 1", key
    ).fetchone()
    return _row_to_event(row) if row is not None else None


def _build_decision_event(fields: DecisionEventInput) -> DecisionEvent:
    for key in ("stage", "actor", "action"):
        val = fields[key]
        if val not in _VALID_FIELDS[key]:
            raise ValueError(f"invalid decision {key}: {val!r}")
    revision = fields.get("revision", 1)
    if isinstance(revision, bool) or revision < 1:
        raise ValueError("revision must be >= 1")
    corr = current_call_correlation()
    op_raw = fields.get("operation_id")
    op_id = (
        (_safe_id(op_raw) or "")
        if op_raw is not None
        else current_decision_operation_id()
    )
    return DecisionEvent(
        _safe_id(fields.get("decision_id")) or new_decision_id(),
        _safe_id(fields.get("parent_id")),
        revision,
        _safe_id(fields.get("execution_id", corr.execution_id)),
        _safe_id(fields.get("run_id", corr.run_id or current_run_id())),
        op_id,
        _safe_id(fields.get("submission_id")),
        _safe_id(fields.get("request_id", current_request_id())),
        _safe_id(fields.get("web_request_id", current_web_request_id())),
        fields["stage"],
        fields["actor"],
        fields["action"],
        sanitize_summary_digest(fields["summary_digest"]),
        sanitize_evidence_refs(fields.get("evidence_refs")),
        fields.get("created_at") or datetime.now(UTC).isoformat(),
    )


def record_decision_event(
    **fields: Unpack[DecisionEventInput],
) -> DecisionEvent:
    """Append one idempotent decision event and return the stored record."""
    event = _build_decision_event(fields)
    db_path = fields.get("db_path") or resolve_tasks_db_path()
    Path(db_path).expanduser().resolve().parent.mkdir(
        parents=True, exist_ok=True
    )
    refs_json = json.dumps(
        list(event.evidence_refs), ensure_ascii=True, separators=(",", ":")
    )
    values = (*event[:13], refs_json, event.created_at)
    with sqlite_connection(db_path) as conn:
        ensure_decision_events_schema(conn)
        cur = conn.execute(
            f"INSERT OR IGNORE INTO decision_events ({_COLS}) "
            f"VALUES ({', '.join('?' * 15)})",
            values,
        )
        if cur.rowcount == 0:
            existing = _lookup_existing(conn, event)
            if existing is not None:
                return existing
    return event


def record_decision_event_best_effort(
    **fields: Unpack[DecisionEventInput],
) -> DecisionEvent | None:
    """Append one decision event without propagating storage failures."""
    try:
        return record_decision_event(**fields)
    except (sqlite3.Error, OSError, ValueError) as exc:
        _LOGGER.warning("Decision event write failed: %s", type(exc).__name__)
        return None


def _emit(
    sc: _Scope,
    step: tuple[DecisionStage, DecisionActor, DecisionAction],
    digest: str,
    **extra: Any,
) -> DecisionEvent | None:
    return record_decision_event_best_effort(
        stage=step[0],
        actor=step[1],
        action=step[2],
        summary_digest=digest,
        execution_id=sc.execution_id,
        run_id=sc.run_id,
        operation_id=sc.operation_id,
        db_path=sc.db_path,
        **extra,
    )


def list_decision_events(
    **query: Unpack[DecisionEventQuery],
) -> tuple[DecisionEvent, ...]:
    """Read decision events matching optional filters in causal order."""
    limit = query.get("limit", 500)
    resolved = query.get("db_path") or resolve_tasks_db_path()
    if limit <= 0 or not Path(resolved).expanduser().exists():
        return ()
    clauses: list[str] = []
    params: list[Any] = []
    for col in (
        "execution_id",
        "run_id",
        "operation_id",
        "request_id",
        "stage",
    ):
        val = query.get(col)
        if val is not None:
            clauses.append(f"{col} = ?")
            params.append(val)
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with sqlite_connection(resolved) as conn:
        if not _table_exists(conn):
            return ()
        ensure_decision_events_schema(conn)
        rows = conn.execute(
            f"SELECT {_COLS} FROM decision_events{where_sql} "
            "ORDER BY created_at ASC, revision ASC, decision_id ASC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return tuple(_row_to_event(row) for row in rows)


def latest_decision_event(
    **query: Unpack[DecisionEventQuery],
) -> DecisionEvent | None:
    """Return the latest matching decision event, or ``None``."""
    events = list_decision_events(**query)
    return events[-1] if events else None


def _latest_scoped(
    ex_id: str | None,
    r_id: str | None,
    st: DecisionStage,
    db: str | None,
    op: str | None = None,
) -> DecisionEvent | None:
    return latest_decision_event(
        execution_id=ex_id,
        run_id=None if ex_id is not None else r_id,
        operation_id=op,
        stage=st,
        db_path=db,
    )


def backfill_decision_execution_context(
    request_id: str,
    *,
    execution_id: str | None,
    run_id: str | None,
    db_path: str | None = None,
) -> int:
    """Attach ``execution_id`` and ``run_id`` to pre-admission decisions."""
    safe_req = _safe_id(request_id)
    resolved = db_path or resolve_tasks_db_path()
    if (
        safe_req is None
        or (execution_id is None and run_id is None)
        or not Path(resolved).expanduser().exists()
    ):
        return 0
    with sqlite_connection(resolved) as conn:
        if not _table_exists(conn):
            return 0
        ensure_decision_events_schema(conn)
        cur = conn.execute(
            "UPDATE OR IGNORE decision_events SET "
            "execution_id = COALESCE(execution_id, ?), "
            "run_id = COALESCE(run_id, ?) WHERE request_id = ? "
            "AND (execution_id IS NULL OR run_id IS NULL)",
            (_safe_id(execution_id), _safe_id(run_id), safe_req),
        )
        return int(cur.rowcount)


def backfill_decision_execution_context_best_effort(
    request_id: str,
    *,
    execution_id: str | None,
    run_id: str | None,
    db_path: str | None = None,
) -> int:
    """Best-effort backfill of execution IDs onto pre-admission decisions."""
    try:
        return backfill_decision_execution_context(
            request_id,
            db_path=db_path,
            run_id=run_id,
            execution_id=execution_id,
        )
    except (sqlite3.Error, OSError) as exc:
        _LOGGER.warning(
            "Decision event backfill failed: %s", type(exc).__name__
        )
        return 0


def _journal_db_path(journal: object) -> str | None:
    path = getattr(journal, "db_path", None)
    return path if isinstance(path, str) and path else None


def backfill_current_request(
    execution_id: str | None,
    run_id: str | None,
    journal: object = None,
    db_path: str | None = None,
) -> None:
    """Backfill active request routing decisions when an execution starts."""
    req_id = current_request_id()
    if req_id:
        backfill_decision_execution_context_best_effort(
            req_id,
            execution_id=execution_id,
            run_id=run_id,
            db_path=db_path or _journal_db_path(journal),
        )


def backfill_execution(context: Any, journal: object = None) -> None:
    """Backfill active request routing decisions from an ExecutionContext."""
    backfill_current_request(context.execution_id, context.run_id, journal)


def record_routing_decision(
    **options: Unpack[RoutingDecisionOptions],
) -> DecisionEvent | None:
    """Record a V0 or V2 routing decision, linking overrides via parent_id."""
    ex_id, req_id = options.get("execution_id"), options.get("request_id")
    op_id, db = options.get("operation_id", ""), options.get("db_path")
    parent_id, rev = None, 1
    actor: DecisionActor = "agent_proposal"
    if options["is_rule"]:
        actor = "predetermined_rule"
    elif options["is_explicit"]:
        prior = (
            latest_decision_event(
                execution_id=ex_id,
                request_id=None if ex_id else req_id,
                operation_id=op_id or None,
                stage="routing",
                db_path=db,
            )
            if (ex_id or req_id)
            else None
        )
        if prior is not None and prior.actor == "agent_proposal":
            actor, parent_id, rev = (
                "human_override",
                prior.decision_id,
                prior.revision + 1,
            )
        else:
            actor = "explicit_user"
    dig = (
        f"route:{options['mode']}:{options['agent_label']}:"
        f"{options['reason_code']}"
    )
    return _emit(
        _Scope(ex_id, options.get("run_id"), op_id, db),
        ("routing", actor, "route"),
        dig,
        revision=rev,
        parent_id=parent_id,
        request_id=req_id,
        evidence_refs=options.get("evidence_refs", ()),
    )


def classify_approval_steps(
    payload: Mapping[str, Any], *, prior_digest: str | None = None
) -> tuple[tuple[DecisionAction, str], ...]:
    """Derive bounded edit and approval/reject/cancel steps from input."""
    inner = payload.get("payload")
    eff = inner if isinstance(inner, Mapping) else payload
    edits, fields, sel = (
        eff.get("edits"),
        eff.get("fields"),
        eff.get("selected"),
    )
    has_edits = edits not in (None, "", {}, [])
    base = prior_digest or "unknown"
    if has_edits or fields is not None or sel is not None:
        edited = (
            edits if has_edits else (fields if fields is not None else sel)
        )
        tag = content_digest(edited)
        steps: list[tuple[DecisionAction, str]] = [
            ("edit", f"edit:{base}->{tag}")
        ]
        if eff.get("cancelled") is True:
            steps.append(("cancel", f"cancel:{tag}"))
        elif eff.get("approved") is False or eff.get("accepted") is False:
            steps.append(("reject", f"reject:{tag}"))
        else:
            steps.append(("approve", f"approve:{tag}"))
        return tuple(steps)
    if eff.get("cancelled") is True:
        return (("cancel", f"cancel:{base}"),)
    if eff.get("approved") is True or eff.get("accepted") is True:
        return (("approve", f"approve:{base}"),)
    return (("reject", f"reject:{base}"),)


def record_approval_steps(
    payload: Mapping[str, Any], **options: Unpack[ApprovalStepsOptions]
) -> tuple[DecisionEvent, ...]:
    """Persist approval/edit/reject/cancel events in causal chain order."""
    steps = classify_approval_steps(
        payload, prior_digest=options.get("prior_digest")
    )
    sc = _Scope(
        options["execution_id"],
        options["run_id"],
        options["operation_id"],
        options.get("db_path"),
    )
    recorded: list[DecisionEvent] = []
    parent_id, base_rev = options.get("parent_id"), options.get(
        "base_revision", 1
    )
    refs = options.get("evidence_refs", ())
    for offset, (action, summary) in enumerate(steps):
        ev = _emit(
            sc,
            ("approval", "human_override", action),
            summary,
            revision=base_rev + offset,
            parent_id=parent_id,
            evidence_refs=refs,
        )
        if ev is not None:
            recorded.append(ev)
            parent_id = ev.decision_id
    return tuple(recorded)


def record_a2ui_proposal(
    *,
    execution_id: str | None,
    run_id: str | None,
    surface: Mapping[str, Any],
    db_path: str | None = None,
) -> DecisionEvent | None:
    """Persist an idempotent A2UI surface proposal event."""
    widget, sfc_id = str(surface.get("widget") or "a2ui"), str(
        surface.get("surface_id") or ""
    )
    digest = f"proposal:a2ui:{widget}:{sfc_id}:{content_digest(surface)}"
    refs = (f"surface:{sfc_id}",) if sfc_id else ()
    return _emit(
        _Scope(execution_id, run_id, "", db_path),
        ("proposal", "agent_proposal", "propose"),
        digest,
        evidence_refs=refs,
    )


def record_op(
    operation: object,
    context: Any,
    command: Any,
    outcome: Any,
    journal: object = None,
) -> None:
    """Record Runtime V2 resume/cancel execution provenance."""
    op_val = getattr(operation, "value", str(operation))
    ex_id, r_id = context.execution_id, context.run_id
    sc = _Scope(
        ex_id, r_id, command.action_id or "", _journal_db_path(journal)
    )
    slug = context.agent.slug
    if op_val == "cancel":
        if outcome.status.value == "cancelled":
            _emit(
                sc,
                ("execution", "explicit_user", "cancel"),
                f"execution:{slug}:cancelled",
                evidence_refs=(f"action:{sc.operation_id}",),
            )
        return
    if op_val != "resume":
        return
    res_ev = _record_runtime_resume(sc, slug, command)
    st_val = outcome.status.value
    if st_val == "waiting_input":
        return
    act: DecisionAction = (
        "cancel"
        if st_val == "cancelled"
        or (
            res_ev and res_ev.action in {"reject", "cancel"} and slug == "chat"
        )
        else (
            "fail"
            if st_val in {"failed", "timed_out", "partial"}
            else "execute"
        )
    )
    refs = [f"action:{sc.operation_id}"]
    if outcome.result is not None:
        refs.extend(
            f"artifact:{a.target_id}" for a in outcome.result.artifacts[:8]
        )
    pid = res_ev.decision_id if res_ev else None
    _emit(
        sc,
        ("execution", "predetermined_rule", act),
        f"execution:{slug}:{st_val}",
        parent_id=pid,
        evidence_refs=refs,
    )


record_runtime_operate_decision = record_op


def _record_runtime_resume(
    sc: _Scope, slug: str, command: Any
) -> DecisionEvent | None:
    inner = command.arguments.get("payload")
    has_keys = isinstance(inner, Mapping) or any(
        k in command.arguments
        for k in ("approved", "accepted", "cancelled", "edits", "fields")
    )
    act: DecisionAction = (
        classify_approval_steps(command.arguments)[-1][0]
        if has_keys
        else "approve"
    )
    prior = _latest_scoped(
        sc.execution_id, sc.run_id, "approval", sc.db_path, sc.operation_id
    ) or _latest_scoped(sc.execution_id, sc.run_id, "proposal", sc.db_path)
    pid = prior.decision_id if prior else None
    return _emit(
        sc,
        ("resume", "explicit_user", act),
        f"resume:{slug}:{act}",
        parent_id=pid,
        evidence_refs=(f"action:{sc.operation_id}",),
    )


def _review_approval_scope(boundary: Any) -> _Scope:
    if boundary is not None:
        return _Scope(
            boundary.context.execution_id,
            boundary.context.run_id,
            "",
            _journal_db_path(boundary.services.journal),
        )
    run_id = current_run_id()
    if run_id is None:
        with suppress(RuntimeError):
            cfg = get_config().get("configurable", {})
            raw = cfg.get("thread_id") if isinstance(cfg, Mapping) else None
            if isinstance(raw, str) and raw:
                run_id = raw
    return _Scope(None, run_id, "", None)


def begin_review_approval(
    state: Mapping[str, Any], boundary: Any
) -> tuple[
    tuple[str | None, str | None, str | None], str, DecisionEvent | None
]:
    """Record pre-interrupt Review proposal snapshot idempotently."""
    sc = _review_approval_scope(boundary)
    rnd = int(state.get("a2ui_round") or 0) + 1
    dig = content_digest(state.get("summary_content") or "")
    st: DecisionStage = "routing" if rnd == 1 else "approval"
    prior = (
        _latest_scoped(sc.execution_id, sc.run_id, st, sc.db_path)
        if (sc.execution_id is not None or sc.run_id is not None)
        else None
    )
    refs = [f"round:{rnd}"]
    art = state.get("report_artifact_id")
    if isinstance(art, str) and art:
        refs.append(f"artifact:{art}")
    pid = prior.decision_id if prior else None
    prop = _emit(
        sc,
        ("proposal", "agent_proposal", "propose"),
        f"proposal:review:round={rnd}:{dig}",
        revision=rnd,
        parent_id=pid,
        evidence_refs=refs,
    )
    return (sc.execution_id, sc.run_id, sc.db_path), dig, prop


def finish_review_approval(
    scope: tuple[str | None, str | None, str | None],
    decision: object,
    *,
    draft_digest: str,
    proposal: DecisionEvent | None,
    state: Mapping[str, Any],
) -> None:
    """Record post-interrupt human edit/approval decision."""
    if not isinstance(decision, Mapping):
        return
    exec_id, run_id, db_path = scope
    rnd = int(state.get("a2ui_round") or 0) + 1
    record_approval_steps(
        decision,
        execution_id=exec_id,
        run_id=run_id,
        operation_id=current_decision_operation_id(),
        base_revision=((rnd - 1) * 2) + 1,
        parent_id=proposal.decision_id if proposal is not None else None,
        prior_digest=draft_digest,
        evidence_refs=(f"round:{rnd}",),
        db_path=db_path,
    )


def resolve_decision_attribution(
    events: Sequence[DecisionEvent],
) -> DecisionAttribution:
    """Summarize actors across stages without inferring missing history."""
    r_act: DecisionActor = "unknown"
    prop: DecisionActor = "unknown"
    ed, app, ex = None, None, None
    executed, outcome = False, None
    for ev in events:
        if ev.stage == "routing":
            r_act = ev.actor
        elif ev.stage == "proposal" and prop == "unknown":
            prop = ev.actor
        elif ev.stage == "approval":
            if ev.action == "edit":
                ed = ev.actor
            elif ev.action in {"approve", "reject", "cancel"}:
                app = ev.actor
        elif ev.stage == "execution":
            ex, executed, outcome = ev.actor, ev.action == "execute", ev.action
    return DecisionAttribution(
        r_act, prop, ed, app, ex, executed, outcome, tuple(events)
    )


def resolve_run_attribution(
    *,
    execution_id: str | None = None,
    run_id: str | None = None,
    db_path: str | None = None,
) -> DecisionAttribution:
    """Load persisted events for a run/execution and resolve attribution."""
    if execution_id is None and run_id is None:
        return resolve_decision_attribution(())
    return resolve_decision_attribution(
        list_decision_events(
            execution_id=execution_id,
            run_id=None if execution_id is not None else run_id,
            db_path=db_path,
        )
    )

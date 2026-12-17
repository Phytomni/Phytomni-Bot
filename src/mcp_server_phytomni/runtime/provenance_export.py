# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline read-only SQLite provenance and delivery cutoff exporter."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..agents.deep_genome.coordinator import derive_workflow_outcome
from .stage_trace import DataStage

__all__ = [
    "collect_provenance_records",
    "export_provenance_jsonl",
    "normalize_cutoff_at",
    "resolve_git_commit_sha",
]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SAFE_CAT_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_FORBIDDEN = ("http://", "https://", "obs://", "sk-", "bearer ")
_DATA_STAGES = frozenset(s.value for s in DataStage)
_RUNNING_RE = re.compile(
    r"^(?:running|admitted|queued|dispatching|pending|submitted|"
    r"input_required|waiting_input)$"
)
_DLV_ERR_RE = re.compile(
    r"^(?:result_archive_delivery_failed|archive_publish_failed|"
    r"object_storage_upload_failed)$"
)
_TABLE_SPECS: dict[str, str] = {
    "runs": "created_at, run_id|run_id,status,result_json,created_at,"
    "updated_at,request_id,external_execution_id,execution_id,revision,"
    "submission_id,web_request_id",
    "execution_reservations_v2": "created_at, execution_id|execution_id,"
    "run_id,submission_id,request_id,bot_request_id,web_request_id,status,"
    "admission_state,created_at",
    "execution_events_v2": "execution_id, seq|execution_id,seq,event_type,"
    "status,occurred_at,span_id,attempt,public_payload_json,target_json,"
    "source_idempotency_key",
    "execution_projection_v2": "execution_id|execution_id,latest_seq,"
    "projection_json,updated_at",
    "execution_spans": "execution_id, started_at, span_id|execution_id,"
    "span_id,kind,label_key,status,attempt,started_at,ended_at",
    "execution_operations_v2": "execution_id, created_at, operation_id|"
    "execution_id,operation,state,outcome_json,created_at,updated_at",
    "run_events": "run_id, seq|run_id,seq,idempotency_key,occurred_at,"
    "kind,status,public_payload_json,target_json",
    "run_a2ui_actions": "claimed_at, run_id|run_id,outcome,claimed_at,"
    "completed_at",
    "deep_genome_work_items": "|run_id,execution_id,status,"
    "summary_markdown,summary,updated_at,created_at",
    "call_ledger_entries": "started_at, attempt, call_id|request_id,"
    "web_request_id,execution_id,run_id,call_id,attempt,outcome,error_code,"
    "admission_state,submission_id,started_at",
    "decision_events": "created_at, revision, decision_id|decision_id,"
    "revision,execution_id,run_id,stage,actor,action,submission_id,"
    "request_id,web_request_id,created_at",
    "relay_audit": "created_at, id|id,request_id,created_at,call_id",
}


@dataclass(slots=True)
class _RunAccumulator:
    meta: dict[str, Any] = field(default_factory=dict)
    lists: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def bucket(self, name: str) -> list[dict[str, Any]]:
        """Return or initialize a named event/span list bucket."""
        return self.lists.setdefault(name, [])


@dataclass(slots=True)
class _ProvenanceWorkspace:
    cutoff_at: str
    cutoff_dt: datetime
    runs: list[_RunAccumulator] = field(default_factory=list)
    rejected: dict[str, dict[str, str | None]] = field(default_factory=dict)
    indices: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"exec": {}, "run": {}, "web": {}, "call": {}}
    )

    def get_run(
        self, exec_id: object = None, run_id: object = None
    ) -> _RunAccumulator:
        """Return an existing run accumulator or register a new one."""
        c_exec, c_run = _clean(exec_id), _clean(run_id)
        acc = self.find_run(c_exec, c_run)
        if acc is None:
            acc = _RunAccumulator()
            self.runs.append(acc)
        for idx_k, meta_k, val in (
            ("exec", "execution_id", c_exec),
            ("run", "run_id", c_run),
        ):
            if val is not None:
                acc.meta.setdefault(meta_k, val)
                self.indices[idx_k][val] = acc
        return acc

    def find_run(
        self, exec_id: object, run_id: object
    ) -> _RunAccumulator | None:
        """Find an existing run accumulator by execution or run id."""
        c_exec, c_run = _clean(exec_id), _clean(run_id)
        ex = self.indices["exec"].get(c_exec or "")
        return ex or self.indices["run"].get(c_run or "")


def _parse_utc_datetime(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def normalize_cutoff_at(cutoff_at: str | None) -> str:
    """Normalize a cutoff timestamp into canonical UTC ``Z`` ISO-8601."""
    dt = (
        datetime.now(UTC)
        if cutoff_at is None
        else _parse_utc_datetime(cutoff_at)
    )
    if dt is None:
        raise ValueError(f"invalid ISO-8601 cutoff_at: {cutoff_at!r}")
    return dt.isoformat().replace("+00:00", "Z")


def resolve_git_commit_sha(repo_root: Path | None = None) -> str | None:
    """Resolve the current Git HEAD SHA if available."""
    cwd = str(repo_root or Path(__file__).resolve().parents[3])
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return _clean(res.stdout.strip()) if res.returncode == 0 else None


def _open_readonly_sqlite(db_path: str | Path) -> sqlite3.Connection:
    resolved = Path(db_path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(db_path)
    uri, conn = resolved.as_uri(), None
    try:
        conn = sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=10)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.OperationalError:
        if conn is not None:
            conn.close()
        conn = sqlite3.connect(
            f"{uri}?mode=ro&immutable=1", uri=True, timeout=10
        )
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    q = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
    if conn.execute(q, (table_name,)).fetchone() is None:
        return set()
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row[1]) for row in rows}


def _query_table(
    conn: sqlite3.Connection, table_name: str
) -> list[dict[str, Any]]:
    order_by, wanted_csv = _TABLE_SPECS[table_name].split("|", maxsplit=1)
    available = _table_columns(conn, table_name)
    selected = [col for col in wanted_csv.split(",") if col in available]
    if not selected:
        return []
    sql = f"SELECT {', '.join(selected)} FROM {table_name}"
    if order_by and all(
        p.strip().split()[0] in available for p in order_by.split(",")
    ):
        sql = f"{sql} ORDER BY {order_by}"
    return [dict(row) for row in conn.execute(sql).fetchall()]


def _clean(
    value: object,
    pattern: re.Pattern[str] = _SAFE_ID_RE,
    fallback: str | None = None,
) -> str | None:
    if not isinstance(value, str):
        return fallback
    text = value.strip()
    if not text or not pattern.fullmatch(text):
        return fallback
    low = text.lower()
    return fallback if any(m in low for m in _FORBIDDEN) else text


def _parse_json(raw: object) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _in_cutoff(
    ts: object, cutoff_dt: datetime, *, allow_missing: bool = True
) -> bool:
    if ts is None:
        return allow_missing
    parsed = _parse_utc_datetime(ts)
    return allow_missing if parsed is None else parsed <= cutoff_dt


def _copy_row_ids(
    target: dict[str, Any],
    row: Mapping[str, Any],
    ts_key: str,
    *,
    with_sub: bool = True,
) -> None:
    if with_sub and not target.get("submission_id"):
        target["submission_id"] = _clean(row.get("submission_id"))
    target["web_request_id"] = target.get("web_request_id") or _clean(
        row.get("web_request_id")
    )
    bot = row.get("bot_request_id") or row.get("request_id")
    target["bot_request_id"] = target.get("bot_request_id") or _clean(bot)
    ts = row.get(ts_key)
    if target.get("created_at") is None and isinstance(ts, str):
        target["created_at"] = ts


def _record_rejected(
    ws: _ProvenanceWorkspace,
    row: Mapping[str, Any],
    fallback_id: object,
    ts_key: str = "created_at",
) -> None:
    bot = row.get("bot_request_id") or row.get("request_id")
    sub_id = _clean(row.get("submission_id") or bot or fallback_id)
    if sub_id is None:
        return
    entry = ws.rejected.setdefault(sub_id, {"submission_id": sub_id})
    _copy_row_ids(entry, row, ts_key, with_sub=False)


def _load_runs_and_reservations(
    conn: sqlite3.Connection, ws: _ProvenanceWorkspace
) -> None:
    for table, fb_key, overwrite in (
        ("runs", "run_id", True),
        ("execution_reservations_v2", "execution_id", False),
    ):
        for row in _query_table(conn, table):
            ts = row.get("created_at") or row.get("updated_at")
            if not _in_cutoff(ts, ws.cutoff_dt):
                continue
            status = str(row.get("status") or "").strip().lower()
            adm = str(row.get("admission_state") or "").strip().lower()
            if adm == "rejected" or status in {"rejected", "not_admitted"}:
                _record_rejected(ws, row, row.get(fb_key))
                continue
            exec_id = row.get("execution_id") or row.get(
                "external_execution_id"
            )
            acc = ws.get_run(exec_id, row.get("run_id"))
            _copy_row_ids(acc.meta, row, "created_at")
            if overwrite:
                if isinstance(row.get("updated_at"), str):
                    acc.meta["updated_at"] = row["updated_at"]
                acc.meta["status"] = status or acc.meta.get("status")
                acc.meta["result"] = _parse_json(row.get("result_json"))
                rev = row.get("revision", 0)
                if isinstance(rev, int) and not isinstance(rev, bool):
                    acc.meta["revision"] = max(
                        acc.meta.get("revision", 0), rev
                    )
            elif status and acc.meta.get("status") is None:
                acc.meta["status"] = status


def _load_journals_and_spans(
    conn: sqlite3.Connection, ws: _ProvenanceWorkspace
) -> None:
    for table, bucket, id_key in (
        ("execution_events_v2", "v2_events", "execution_id"),
        ("run_events", "v1_events", "run_id"),
    ):
        for row in _query_table(conn, table):
            occ, ent = row.get("occurred_at"), _clean(row.get(id_key))
            if ent is None or not _in_cutoff(occ, ws.cutoff_dt):
                continue
            is_v2 = id_key == "execution_id"
            acc = ws.get_run(ent if is_v2 else None, None if is_v2 else ent)
            _copy_row_ids(
                acc.meta, {"created_at": occ}, "created_at", with_sub=False
            )
            acc.bucket(bucket).append(
                {
                    "seq": int(row.get("seq") or 0),
                    "event_type": str(
                        row.get("event_type") or row.get("kind") or ""
                    ),
                    "status": str(row.get("status") or ""),
                    "occurred_at": occ,
                    "span_id": row.get("span_id"),
                    "attempt": int(row.get("attempt") or 1),
                    "public_payload": _parse_json(
                        row.get("public_payload_json")
                    ),
                    "target": _parse_json(row.get("target_json")),
                    "idempotency_key": row.get("source_idempotency_key")
                    or row.get("idempotency_key"),
                }
            )
    for row in _query_table(conn, "execution_projection_v2"):
        exec_id = _clean(row.get("execution_id"))
        if exec_id and _in_cutoff(row.get("updated_at"), ws.cutoff_dt):
            acc = ws.get_run(exec_id, None)
            seq = row.get("latest_seq")
            acc.meta["proj_at_cutoff"] = True
            acc.meta["proj_seq"] = seq if isinstance(seq, int) else None
            acc.meta["proj_payload"] = _parse_json(row.get("projection_json"))


def _load_run_children(
    conn: sqlite3.Connection, ws: _ProvenanceWorkspace
) -> None:
    children = (
        ("execution_spans", "exec", "execution_id", "started_at", "spans"),
        (
            "execution_operations_v2",
            "exec",
            "execution_id",
            "created_at",
            "operations",
        ),
        ("run_a2ui_actions", "run", "run_id", "claimed_at", "a2ui"),
    )
    for table, idx_k, id_k, ts_k, bucket in children:
        for row in _query_table(conn, table):
            ent = _clean(row.get(id_k))
            if (
                ent
                and ent in ws.indices[idx_k]
                and _in_cutoff(row.get(ts_k), ws.cutoff_dt)
            ):
                ws.indices[idx_k][ent].bucket(bucket).append(row)


def _load_deep_genome_work_items(
    conn: sqlite3.Connection, ws: _ProvenanceWorkspace
) -> None:
    rows = _query_table(conn, "deep_genome_work_items")
    t_c, r_c = _table_columns(conn, "tasks"), _table_columns(
        conn, "deep_genome_remote_tasks"
    )
    if {"task_id", "run_id"}.issubset(t_c) and {
        "umbrella_task_id",
        "status",
    }.issubset(r_c):
        cols = [
            f"r.{c} AS {c}" if c in r_c else f"NULL AS {c}"
            for c in ("summary_markdown", "created_at", "updated_at")
        ]
        sql = (
            f"SELECT t.run_id AS run_id, r.status AS status, {', '.join(cols)}"
            " FROM deep_genome_remote_tasks AS r JOIN tasks AS t ON "
            "t.task_id = r.umbrella_task_id WHERE t.run_id IS NOT NULL"
        )
        rows.extend(dict(item) for item in conn.execute(sql).fetchall())
    for row in rows:
        if not _in_cutoff(row.get("created_at"), ws.cutoff_dt):
            continue
        acc = ws.find_run(row.get("execution_id"), row.get("run_id"))
        if acc is not None:
            in_cut = _in_cutoff(row.get("updated_at"), ws.cutoff_dt)
            st = str(row.get("status") or "") if in_cut else "running"
            md = row.get("summary_markdown") or row.get("summary")
            acc.bucket("work_items").append(
                {"status": st, "summary_markdown": md}
            )


def _load_call_ledger_and_decisions(
    conn: sqlite3.Connection, ws: _ProvenanceWorkspace
) -> None:
    for row in _query_table(conn, "call_ledger_entries"):
        if not _in_cutoff(row.get("started_at"), ws.cutoff_dt):
            continue
        req_id, web_id = _clean(row.get("request_id")), _clean(
            row.get("web_request_id")
        )
        if req_id and web_id:
            ws.indices["web"].setdefault(req_id, web_id)
        exec_id, run_id = _clean(row.get("execution_id")), _clean(
            row.get("run_id")
        )
        if exec_id is None and run_id is None:
            vals = {
                str(row.get(k) or "").strip().lower()
                for k in ("outcome", "error_code", "admission_state")
            }
            if vals & {"rejected", "admission_rejected"}:
                _record_rejected(ws, row, row.get("call_id"), "started_at")
            continue
        acc = ws.get_run(exec_id, run_id)
        _copy_row_ids(acc.meta, row, "started_at")
        call_id = _clean(row.get("call_id"))
        if call_id:
            ws.indices["call"][call_id] = acc
        acc.bucket("ledger").append(row)
    for row in _query_table(conn, "decision_events"):
        if not _in_cutoff(row.get("created_at"), ws.cutoff_dt):
            continue
        exec_id, run_id = _clean(row.get("execution_id")), _clean(
            row.get("run_id")
        )
        if exec_id is None and run_id is None:
            if (
                str(row.get("action") or "").strip().lower() == "reject"
                or str(row.get("stage") or "").strip().lower() == "admission"
            ):
                _record_rejected(ws, row, row.get("decision_id"))
            continue
        ws.get_run(exec_id, run_id).bucket("decisions").append(row)


def _load_relay_audit(
    relay_audit_db: str | Path | None, ws: _ProvenanceWorkspace
) -> None:
    if relay_audit_db is None:
        return
    with closing(_open_readonly_sqlite(relay_audit_db)) as conn:
        rows = _query_table(conn, "relay_audit")
    by_req: dict[str, list[_RunAccumulator]] = {}
    for acc in ws.runs:
        if acc.meta.get("bot_request_id"):
            by_req.setdefault(acc.meta["bot_request_id"], []).append(acc)
    for row in rows:
        if not _in_cutoff(row.get("created_at"), ws.cutoff_dt):
            continue
        call_id, req_id = _clean(row.get("call_id")), _clean(
            row.get("request_id")
        )
        targets = (
            [ws.indices["call"][call_id]]
            if call_id and call_id in ws.indices["call"]
            else by_req.get(req_id or "", [])
        )
        for tgt in targets:
            if req_id and not tgt.meta.get("bot_request_id"):
                tgt.meta["bot_request_id"] = req_id
            tgt.meta["relay_calls"] = tgt.meta.get("relay_calls", 0) + 1


def _map_status_string(status: str | None) -> str:
    low = (status or "").strip().lower()
    for target, keys in (
        ("succeeded", {"succeeded", "success", "completed", "done"}),
        ("failed", {"failed", "error", "partial"}),
        ("cancelled", {"cancelled", "canceled"}),
        ("timed_out", {"timed_out", "timeout"}),
    ):
        if low in keys:
            return target
    return "running" if _RUNNING_RE.match(low) else "unknown"


def _compute_status_from_events(
    events: Sequence[dict[str, Any]],
) -> str | None:
    resolved: str | None = None
    for ev in sorted(events, key=lambda item: int(item.get("seq", 0))):
        ev_type = str(ev.get("event_type") or "").strip().lower()
        if ev_type.startswith(("execution.", "run.")):
            suffix = ev_type.split(".", 1)[1]
            if suffix in {"succeeded", "failed", "cancelled", "timed_out"}:
                resolved = suffix
            else:
                resolved = "failed" if suffix == "partial" else "running"
        elif ev_type:
            resolved = "running"
    return resolved


def _compute_status_from_row(
    acc: _RunAccumulator, cutoff_dt: datetime
) -> str | None:
    if acc.meta.get("proj_at_cutoff") and acc.meta.get("proj_payload"):
        proj_status = acc.meta["proj_payload"].get("status")
        if isinstance(proj_status, str):
            return _map_status_string(proj_status)
    row_status = acc.meta.get("status")
    if row_status is None:
        return None
    if not _in_cutoff(acc.meta.get("updated_at"), cutoff_dt):
        return "running" if _RUNNING_RE.match(row_status) else "unknown"
    res = acc.meta.get("result")
    if row_status == "running" and isinstance(res, Mapping):
        ex = res.get("execution")
        dlv = ex.get("delivery") if isinstance(ex, Mapping) else None
        if isinstance(dlv, Mapping) and dlv.get("status") == "pending":
            digest = dlv.get("inventory_digest")
            if isinstance(digest, str) and digest.strip():
                return "succeeded"
    return _map_status_string(row_status)


def _derive_compute_status(acc: _RunAccumulator, cutoff_dt: datetime) -> str:
    ev_st = _compute_status_from_events(acc.bucket("v2_events"))
    if ev_st is None:
        ev_st = _compute_status_from_events(acc.bucket("v1_events"))
    row_st = _compute_status_from_row(acc, cutoff_dt)
    term = {"succeeded", "failed", "cancelled", "timed_out"}
    status = ev_st if ev_st in term else (row_st if row_st in term else None)
    status = status or ev_st or row_st
    if status in {None, "unknown"} and acc.bucket("work_items"):
        res = derive_workflow_outcome(acc.bucket("work_items"))
        return (
            ("succeeded" if res.may_synthesize else "failed")
            if res.all_terminal
            else "running"
        )
    if status is None and acc.bucket("ledger"):
        latest = str(acc.bucket("ledger")[-1].get("outcome") or "").lower()
        return (
            latest
            if latest in {"succeeded", "failed", "cancelled"}
            else "running"
        )
    return status or "unknown"


def _derive_event_seq(acc: _RunAccumulator) -> int:
    for bucket in ("v2_events", "v1_events"):
        events = acc.bucket(bucket)
        if events:
            return max(int(item.get("seq", 0)) for item in events)
    if acc.meta.get("proj_at_cutoff") and acc.meta.get("proj_seq") is not None:
        return max(0, int(acc.meta["proj_seq"]))
    return max(0, int(acc.meta.get("revision", 0)))


def _derive_attempt(acc: _RunAccumulator, cutoff_dt: datetime) -> int:
    candidates = [1]
    for name in ("v2_events", "spans", "ledger"):
        candidates.extend(
            int(item["attempt"])
            for item in acc.bucket(name)
            if isinstance(item.get("attempt"), int) and item["attempt"] > 0
        )
    res = acc.meta.get("result")
    if _in_cutoff(acc.meta.get("updated_at"), cutoff_dt) and isinstance(
        res, Mapping
    ):
        ex = res.get("execution")
        dlv = ex.get("delivery") if isinstance(ex, Mapping) else None
        rev = dlv.get("revision") if isinstance(dlv, Mapping) else 0
        if isinstance(rev, int) and not isinstance(rev, bool) and rev > 0:
            candidates.append(rev)
    if acc.meta.get("relay_calls", 0) > 1:
        candidates.append(int(acc.meta["relay_calls"]))
    return max(candidates)


def _collect_delivery_events(
    acc: _RunAccumulator,
) -> list[tuple[str, str | None]]:
    combined: list[tuple[str, int, str, str | None]] = []
    for ev in (*acc.bucket("v1_events"), *acc.bucket("v2_events")):
        kind = str(ev.get("event_type") or "").lower()
        key = str(ev.get("idempotency_key") or "")
        pl = (
            ev["public_payload"]
            if isinstance(ev.get("public_payload"), Mapping)
            else {}
        )
        tgt = ev["target"] if isinstance(ev.get("target"), Mapping) else {}
        code, ts, seq = (
            pl.get("code"),
            str(ev.get("occurred_at") or ""),
            ev["seq"],
        )
        if (
            kind == "tracking.degraded"
            or pl.get("stage") == "result_delivery"
            or (isinstance(code, str) and bool(_DLV_ERR_RE.match(code)))
        ):
            cat = _clean(code, _SAFE_CAT_RE, "result_archive_delivery_failed")
            combined.append((ts, seq, "failed", cat))
        elif kind in {"artifact.published", "result.published"} and (
            key.startswith("delivery:")
            or tgt.get("kind") == "download"
            or str(pl.get("name") or "").endswith("-results.zip")
        ):
            combined.append((ts, seq, "ready", None))
    combined.sort(key=lambda item: (item[0], item[1]))
    return [(item[2], item[3]) for item in combined]


def _warnings_have_delivery_failure(execution: object) -> bool:
    raw = execution.get("warnings") if isinstance(execution, Mapping) else None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return False
    return any(
        isinstance(i, Mapping)
        and (
            i.get("stage") == "result_delivery"
            or _DLV_ERR_RE.match(str(i.get("code") or ""))
        )
        for i in raw
    )


def _no_delivery_tuple(
    compute_status: str,
) -> tuple[str, str | None, str, str] | None:
    if compute_status in {"failed", "cancelled", "timed_out"}:
        return ("not_applicable", None, "not_applicable", "not_applicable")
    if compute_status in {"running", "unknown"}:
        return ("not_started", None, "not_started", "not_started")
    return None


def _delivery_from_block(
    res: Mapping[str, Any] | None,
    delivery: Mapping[str, Any],
    execution: Mapping[str, Any] | None,
    compute_status: str,
    events: Sequence[tuple[str, str | None]],
) -> tuple[str, str | None, str, str]:
    status = str(delivery.get("status") or "").strip().lower()
    rev, private = delivery.get("revision"), (
        res.get("delivery_internal") if res else None
    )
    last_err = (
        private.get("last_error_code")
        if isinstance(private, Mapping)
        else None
    )
    prior_fail = (
        (isinstance(rev, int) and rev > 1)
        or (last_err is not None)
        or any(out == "failed" for out, _ in events)
        or _warnings_have_delivery_failure(execution)
    )
    if status == "failed":
        cat = _clean(
            delivery.get("error_code") or last_err,
            _SAFE_CAT_RE,
            "delivery_failed",
        )
        return ("failed", cat, "failed", "failed")
    if status == "ready":
        return ("ready", None, "failed" if prior_fail else "ready", "ready")
    if not delivery.get("inventory_digest") and compute_status in {
        "running",
        "unknown",
    }:
        return ("not_started", None, "not_started", "not_started")
    no_dlv = _no_delivery_tuple(compute_status)
    if no_dlv is not None:
        return no_dlv
    cat = _clean(last_err, _SAFE_CAT_RE) if prior_fail else None
    return ("pending", cat, "failed" if prior_fail else "pending", "pending")


def _derive_delivery_facets(
    acc: _RunAccumulator, compute_status: str, cutoff_dt: datetime
) -> tuple[str, str | None, str, str]:
    events = _collect_delivery_events(acc)
    raw_res = acc.meta.get("result")
    res = (
        raw_res
        if _in_cutoff(acc.meta.get("updated_at"), cutoff_dt)
        and isinstance(raw_res, Mapping)
        else None
    )
    execution = res.get("execution") if res else None
    delivery = (
        execution.get("delivery") if isinstance(execution, Mapping) else None
    )
    if isinstance(delivery, Mapping):
        return _delivery_from_block(
            res, delivery, execution, compute_status, events
        )
    no_dlv = _no_delivery_tuple(compute_status)
    if no_dlv is not None:
        return no_dlv
    if events:
        cat = events[-1][1] if events[-1][0] == "failed" else None
        return (events[-1][0], cat, events[0][0], events[-1][0])
    if _warnings_have_delivery_failure(execution):
        return ("failed", "result_archive_delivery_failed", "failed", "failed")
    return ("ready", None, "ready", "ready")


def _norm_action(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    for target, keys in (
        ("approved", {"approve", "approved", "succeeded"}),
        ("edited", {"edit", "edited"}),
        ("rejected", {"reject", "rejected"}),
        ("cancelled", {"cancel", "cancelled", "canceled"}),
        ("resolved", {"resolved"}),
    ):
        if low in keys:
            return target
    return _clean(low, _SAFE_CAT_RE)


def _derive_human_intervention(
    acc: _RunAccumulator, cutoff_dt: datetime
) -> dict[str, Any]:
    required, action = False, None
    for d in acc.bucket("decisions"):
        act = str(d.get("action") or "").lower()
        if (
            str(d.get("actor") or "").lower() == "human_override"
            or str(d.get("stage") or "").lower() in {"approval", "resume"}
            or act in {"approve", "edit", "reject"}
        ):
            required, action = True, _norm_action(act) or action
    for ev in acc.bucket("v2_events"):
        ev_t = str(ev.get("event_type") or "").lower()
        if ev_t == "input.resolved":
            required = True
            pl = ev.get("public_payload") or {}
            action = _norm_action(pl.get("outcome")) or action
        elif ev_t.startswith("input.") or ev_t == "execution.waiting_input":
            required = True
    for item in acc.bucket("a2ui"):
        required = True
        done_at = item.get("completed_at")
        if done_at and _in_cutoff(done_at, cutoff_dt, allow_missing=False):
            action = _norm_action(item.get("outcome")) or action
    for op in acc.bucket("operations"):
        op_name = str(op.get("operation") or "").lower()
        if op_name in {"approve", "reject", "edit", "resume"}:
            required = True
            if str(
                op.get("state") or ""
            ).lower() == "succeeded" and _in_cutoff(
                op.get("updated_at"), cutoff_dt, allow_missing=False
            ):
                action = _norm_action(op_name) or action
    st = acc.meta.get("status")
    if st in {"input_required", "waiting_input"} and _in_cutoff(
        acc.meta.get("updated_at"), cutoff_dt
    ):
        required = True
    return {"required": required, "action": action}


def _normalize_stage_name(label_key: object) -> str | None:
    clean = _clean(label_key, _SAFE_CAT_RE)
    if clean is None:
        return None
    for prefix in ("data_stage.", "data.", "stage.", "tool."):
        if (
            clean.startswith(prefix)
            and clean.removeprefix(prefix) in _DATA_STAGES
        ):
            return clean.removeprefix(prefix)
    return clean


def _derive_data_stages(
    acc: _RunAccumulator, cutoff_dt: datetime
) -> list[dict[str, Any]]:
    stages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for span in acc.bucket("spans"):
        name = _normalize_stage_name(span.get("label_key"))
        if name is None:
            continue
        span_id = _clean(span.get("span_id"))
        if span_id:
            seen.add(span_id)
        s_dt = _parse_utc_datetime(span.get("started_at"))
        e_dt = _parse_utc_datetime(span.get("ended_at"))
        dur = (
            max(0, int((e_dt - s_dt).total_seconds() * 1000))
            if s_dt and e_dt and e_dt <= cutoff_dt
            else None
        )
        st = (
            _clean(span.get("status"), _SAFE_CAT_RE, "unknown")
            if _in_cutoff(span.get("ended_at"), cutoff_dt)
            else "running"
        )
        stages.append(
            {
                "stage": name,
                "kind": _clean(span.get("kind"), _SAFE_CAT_RE, "span"),
                "status": st or "unknown",
                "attempt": int(span.get("attempt") or 1),
                "duration_ms": dur,
            }
        )
    for ev in acc.bucket("v2_events"):
        if not str(ev.get("event_type") or "").lower().startswith("span."):
            continue
        span_id = _clean(ev.get("span_id"))
        pl = ev.get("public_payload") or {}
        name = _normalize_stage_name(pl.get("stage") or pl.get("phase"))
        if name is None or (span_id and span_id in seen):
            continue
        if span_id:
            seen.add(span_id)
        raw_dur = pl.get("duration_ms")
        dur = (
            raw_dur
            if isinstance(raw_dur, int) and not isinstance(raw_dur, bool)
            else None
        )
        stages.append(
            {
                "stage": name,
                "kind": "span_event",
                "status": _clean(ev.get("status"), _SAFE_CAT_RE, "unknown"),
                "attempt": int(ev.get("attempt") or 1),
                "duration_ms": dur,
            }
        )
    return stages


def _project_record(
    meta: Mapping[str, Any],
    ws: _ProvenanceWorkspace,
    commit_sha: str | None,
    accepted: _RunAccumulator | None = None,
) -> dict[str, Any]:
    web_id, bot_id = meta.get("web_request_id"), meta.get("bot_request_id")
    if web_id is None and bot_id is not None:
        web_id = ws.indices["web"].get(bot_id)
    sub_id = (
        meta.get("submission_id")
        or meta.get("execution_id")
        or meta.get("run_id")
        or bot_id
        or "unknown"
    )
    if accepted is not None:
        c_st = _derive_compute_status(accepted, ws.cutoff_dt)
        dlv = _derive_delivery_facets(accepted, c_st, ws.cutoff_dt)
        attempt, seq = _derive_attempt(
            accepted, ws.cutoff_dt
        ), _derive_event_seq(accepted)
    else:
        c_st, dlv, attempt, seq = (
            "not_admitted",
            ("not_applicable", None, "not_applicable", "not_applicable"),
            0,
            0,
        )
    return {
        "schema_version": 1,
        "submission_id": sub_id,
        "web_request_id": web_id,
        "bot_request_id": bot_id,
        "execution_id": meta.get("execution_id") if accepted else None,
        "run_id": meta.get("run_id") if accepted else None,
        "attempt": attempt,
        "event_seq": seq,
        "admission_state": "accepted" if accepted else "rejected",
        "compute_status": c_st,
        "delivery_status": dlv[0],
        "delivery_failure_category": dlv[1],
        "first_delivery_outcome": dlv[2],
        "final_delivery_outcome": dlv[3],
        "human_intervention": (
            _derive_human_intervention(accepted, ws.cutoff_dt)
            if accepted
            else {"required": False, "action": None}
        ),
        "data_stages": (
            _derive_data_stages(accepted, ws.cutoff_dt) if accepted else []
        ),
        "cutoff_at": ws.cutoff_at,
        "commit_sha": commit_sha,
    }


def _build_export_records(
    ws: _ProvenanceWorkspace, commit_sha: str | None, manuscript_aliases: bool
) -> list[dict[str, Any]]:
    accepted: list[tuple[tuple[str, str, str, str], dict[str, Any]]] = []
    seen: set[tuple[str, int]] = set()
    for acc in ws.runs:
        proj = _project_record(acc.meta, ws, commit_sha, acc)
        identity = proj["execution_id"] or proj["run_id"]
        if not identity or (str(identity), int(proj["event_seq"])) in seen:
            continue
        seen.add((str(identity), int(proj["event_seq"])))
        k = (
            acc.meta.get("created_at") or "",
            str(proj["execution_id"] or ""),
            str(proj["run_id"] or ""),
            str(proj["submission_id"]),
        )
        accepted.append((k, proj))
    accepted.sort(key=lambda item: item[0])
    rej = [
        _project_record(e, ws, commit_sha)
        for _, e in sorted(
            ws.rejected.items(),
            key=lambda kv: (kv[1].get("created_at") or "", kv[0]),
        )
    ]
    records = [row for _, row in accepted] + rej
    if manuscript_aliases:
        for r in records:
            for dst, src in (
                ("bot_run_id", "run_id"),
                ("attempt_index", "attempt"),
                ("compute_outcome", "compute_status"),
                ("delivery_outcome", "delivery_status"),
                ("cutoff_ts", "cutoff_at"),
            ):
                r[dst] = r[src]
    return records


def collect_provenance_records(
    tasks_db: str | Path,
    *,
    relay_audit_db: str | Path | None = None,
    cutoff_at: str | None = None,
    commit_sha: str | None = None,
    manuscript_aliases: bool = False,
) -> list[dict[str, Any]]:
    """Collect idempotent, sanitized run and delivery records up to cutoff."""
    norm_cut = normalize_cutoff_at(cutoff_at)
    cutoff_dt = _parse_utc_datetime(norm_cut)
    assert cutoff_dt is not None
    sha = (
        _clean(commit_sha)
        if commit_sha is not None
        else resolve_git_commit_sha()
    )
    ws = _ProvenanceWorkspace(cutoff_at=norm_cut, cutoff_dt=cutoff_dt)
    with closing(_open_readonly_sqlite(tasks_db)) as conn:
        for loader in (
            _load_runs_and_reservations,
            _load_journals_and_spans,
            _load_run_children,
            _load_deep_genome_work_items,
            _load_call_ledger_and_decisions,
        ):
            loader(conn, ws)
    _load_relay_audit(relay_audit_db, ws)
    return _build_export_records(ws, sha, manuscript_aliases)


def export_provenance_jsonl(
    tasks_db: str | Path,
    *,
    relay_audit_db: str | Path | None = None,
    cutoff_at: str | None = None,
    commit_sha: str | None = None,
    manuscript_aliases: bool = False,
) -> str:
    """Serialize provenance cutoff records as deterministic JSONL."""
    recs = collect_provenance_records(
        tasks_db,
        relay_audit_db=relay_audit_db,
        cutoff_at=cutoff_at,
        commit_sha=commit_sha,
        manuscript_aliases=manuscript_aliases,
    )
    return "".join(
        json.dumps(r, ensure_ascii=True, separators=(",", ":")) + "\n"
        for r in recs
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for offline read-only SQLite provenance cutoff export."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from scripts.export_provenance_cutoff import main as export_cli_main

from mcp_server_phytomni.api.relay.audit import (
    RelayAuditRecord,
    RelayAuditStore,
)
from mcp_server_phytomni.mcp.formatting.models import ResultArchiveDescriptor
from mcp_server_phytomni.runtime.execution_event_store import (
    SQLiteExecutionEventStore,
)
from mcp_server_phytomni.runtime.execution_journal_schema import (
    migrate_execution_journal_v2,
)
from mcp_server_phytomni.runtime.provenance_export import (
    collect_provenance_records,
    export_provenance_jsonl,
    normalize_cutoff_at,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_delivery import (
    DeliveryFailure,
    DeliveryRevision,
    begin_delivery_retry,
    claim_delivery_attempt,
    settle_delivery_failure,
    settle_delivery_ready,
)
from mcp_server_phytomni.runtime.run_registry_models import (
    RunOutcome,
    RunRequestInfo,
    RunSpec,
)

pytestmark = pytest.mark.unit


def _create_optional_tables(db_path: Path) -> None:
    """Create optional provenance ledger, reservation, and work-item tables."""
    ddl = """
    CREATE TABLE IF NOT EXISTS execution_reservations_v2 (
        execution_id TEXT PRIMARY KEY,
        run_id TEXT,
        submission_id TEXT,
        request_id TEXT,
        bot_request_id TEXT,
        web_request_id TEXT,
        status TEXT NOT NULL,
        admission_state TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS deep_genome_work_items (
        work_item_id TEXT PRIMARY KEY,
        run_id TEXT,
        execution_id TEXT,
        status TEXT NOT NULL,
        summary_markdown TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS call_ledger_entries (
        call_id TEXT PRIMARY KEY,
        request_id TEXT,
        web_request_id TEXT,
        execution_id TEXT,
        run_id TEXT,
        attempt INTEGER NOT NULL DEFAULT 1,
        outcome TEXT,
        error_code TEXT,
        admission_state TEXT,
        submission_id TEXT,
        started_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS decision_events (
        decision_id TEXT PRIMARY KEY,
        revision INTEGER NOT NULL DEFAULT 1,
        execution_id TEXT,
        run_id TEXT,
        stage TEXT,
        actor TEXT,
        action TEXT,
        submission_id TEXT,
        request_id TEXT,
        web_request_id TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        agent TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        run_id TEXT
    );
    CREATE TABLE IF NOT EXISTS deep_genome_remote_tasks (
        remote_task_id TEXT PRIMARY KEY,
        umbrella_task_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        section_id TEXT NOT NULL,
        status TEXT NOT NULL,
        summary_markdown TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(ddl)
        conn.commit()


def _pending_delivery_result(digest_hex: str) -> dict[str, object]:
    """Build a valid pending result-delivery payload for RunRegistry."""
    delivery: dict[str, object] = {
        "inventory_digest": f"sha256:{digest_hex}",
        "revision": 1,
        "status": "pending",
        "required": True,
        "schema_version": 1,
        "archive": None,
        "error_code": None,
        "retryable": False,
    }
    inv_ref = (
        f"obs://bucket/delivery/{digest_hex}/.phytomni-result-inventory.json"
    )
    return {
        "execution": {"delivery": delivery, "warnings": []},
        "delivery_internal": {
            "inventory_ref": inv_ref,
            "attempts_claimed": 0,
            "last_error_code": None,
        },
    }


def _insert_v2_event(
    conn: sqlite3.Connection,
    row: tuple[str, int, str, str, str],
    *,
    span_id: str = "sp-root",
    payload: str = "{}",
) -> None:
    """Insert a valid V2 journal event row satisfying schema constraints."""
    execution_id, seq, event_type, status, occurred_at = row
    conn.execute(
        "INSERT INTO execution_events_v2 (owner_ref, execution_id, seq, "
        "event_id, schema_version, event_type, status, occurred_at, source, "
        "span_id, attempt, summary_json, public_payload_json, created_at) "
        "VALUES ('u1', ?, ?, ?, 2, ?, ?, ?, 'runtime', ?, 1, '{}', ?, ?)",
        (
            execution_id,
            seq,
            f"{execution_id}-ev-{seq}",
            event_type,
            status,
            occurred_at,
            span_id,
            payload,
            occurred_at,
        ),
    )


def _seed_v2_db(db_path: Path) -> None:
    """Initialize RunRegistry tables plus V2 journal and optional tables."""
    RunRegistry(str(db_path))
    SQLiteExecutionEventStore(str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        migrate_execution_journal_v2(conn)
        conn.commit()
    _create_optional_tables(db_path)


def test_reconciled_run_retains_delivery_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconciled runs preserve compute success alongside delivery failure."""
    db_path = tmp_path / "tasks.db"
    registry = RunRegistry(str(db_path))
    spec = RunSpec(
        run_id="run-dlv-fail",
        user_id="user-1",
        agent="deep_genome",
        origin="local",
    )
    dig = "a" * 64
    registry.create_run(
        spec,
        outcome=RunOutcome(
            status="running", result=_pending_delivery_result(dig)
        ),
        request_info=RunRequestInfo(
            request_id="req-dlv-1", execution_id="exec-dlv-1"
        ),
    )
    target = DeliveryRevision(spec.run_id, spec.user_id, 1, f"sha256:{dig}")
    assert claim_delivery_attempt(registry, target) is not None
    assert (
        settle_delivery_failure(
            registry,
            target,
            DeliveryFailure(
                error_code="result_archive_delivery_failed", retryable=False
            ),
        )
        == "failed"
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.run_registry.reconcile_task",
        lambda *_args, **_kwargs: None,
    )
    asyncio.run(registry.reconcile(spec.run_id, owner=spec.user_id))

    records = collect_provenance_records(
        db_path,
        cutoff_at="2099-01-01T00:00:00Z",
        commit_sha="abc1234",
    )
    assert len(records) == 1
    row = records[0]
    assert row["admission_state"] == "accepted"
    assert row["compute_status"] == "succeeded"
    assert row["delivery_status"] == "failed"
    assert row["delivery_failure_category"] == "result_archive_delivery_failed"
    assert row["first_delivery_outcome"] == "failed"
    assert row["final_delivery_outcome"] == "failed"


def test_delivery_retry_preserves_first_and_final_outcomes(
    tmp_path: Path,
) -> None:
    """Retried deliveries retain first failure even after later success."""
    db_path = tmp_path / "tasks.db"
    registry = RunRegistry(str(db_path))
    spec_a = RunSpec("run-retry-a", "user-1", "deep_genome", "local")
    dig_a = "a" * 64
    registry.create_run(
        spec_a,
        outcome=RunOutcome(
            status="running", result=_pending_delivery_result(dig_a)
        ),
        request_info=RunRequestInfo(
            request_id="req-ra", execution_id="exec-ra"
        ),
    )
    rev1_a = DeliveryRevision(
        spec_a.run_id, spec_a.user_id, 1, f"sha256:{dig_a}"
    )
    for _ in range(3):
        assert claim_delivery_attempt(registry, rev1_a) is not None
    assert (
        settle_delivery_failure(
            registry, rev1_a, DeliveryFailure("archive_publish_failed", True)
        )
        == "failed"
    )
    assert begin_delivery_retry(registry, spec_a.run_id, owner=spec_a.user_id)
    rev2_a = DeliveryRevision(
        spec_a.run_id, spec_a.user_id, 2, f"sha256:{dig_a}"
    )
    assert claim_delivery_attempt(registry, rev2_a) is not None
    archive_a = ResultArchiveDescriptor(
        role="result_archive",
        name="research-results.zip",
        media_type="application/zip",
        size_bytes=128,
        downloadable=True,
        report_context_eligible=False,
        download_ref=f"result-archive:sha256:{dig_a}",
    )
    assert settle_delivery_ready(registry, rev2_a, archive_a)

    spec_b = RunSpec("run-retry-b", "user-1", "deep_genome", "local")
    dig_b = "b" * 64
    registry.create_run(
        spec_b,
        outcome=RunOutcome(
            status="running", result=_pending_delivery_result(dig_b)
        ),
        request_info=RunRequestInfo(
            request_id="req-rb", execution_id="exec-rb"
        ),
    )
    rev1_b = DeliveryRevision(
        spec_b.run_id, spec_b.user_id, 1, f"sha256:{dig_b}"
    )
    assert claim_delivery_attempt(registry, rev1_b) is not None
    assert (
        settle_delivery_failure(
            registry,
            rev1_b,
            DeliveryFailure("object_storage_upload_failed", True),
        )
        == "retry"
    )
    assert claim_delivery_attempt(registry, rev1_b) is not None
    archive_b = ResultArchiveDescriptor(
        role="result_archive",
        name="research-results.zip",
        media_type="application/zip",
        size_bytes=128,
        downloadable=True,
        report_context_eligible=False,
        download_ref=f"result-archive:sha256:{dig_b}",
    )
    assert settle_delivery_ready(registry, rev1_b, archive_b)

    by_id = {
        r["run_id"]: r
        for r in collect_provenance_records(
            db_path, cutoff_at="2099-01-01T00:00:00Z", commit_sha="deadbeef"
        )
    }
    for run_id in ("run-retry-a", "run-retry-b"):
        row = by_id[run_id]
        assert row["compute_status"] == "succeeded"
        assert row["delivery_status"] == "ready"
        assert row["delivery_failure_category"] is None
        assert row["first_delivery_outcome"] == "failed"
        assert row["final_delivery_outcome"] == "ready"
    assert by_id["run-retry-a"]["attempt"] >= 2


def test_idempotent_dedup_and_readonly_replay(tmp_path: Path) -> None:
    """Replaying read-only DBs twice yields identical deduplicated JSONL."""
    db_path = tmp_path / "tasks.db"
    _seed_v2_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, user_id, agent, origin, status, "
            "created_at, updated_at, request_id, external_execution_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "run-dup",
                "u1",
                "expert",
                "http",
                "succeeded",
                "2026-06-01T10:00:00Z",
                "2026-06-01T10:02:00Z",
                "req-dup",
                "exec-dup",
            ),
        )
        for seq in (1, 2):
            ev_t = "execution.succeeded" if seq == 2 else "execution.started"
            ev_s = "succeeded" if seq == 2 else "running"
            _insert_v2_event(
                conn,
                ("exec-dup", seq, ev_t, ev_s, f"2026-06-01T10:0{seq}:00Z"),
            )
        for idx in (1, 2):
            conn.execute(
                "INSERT INTO call_ledger_entries (call_id, request_id, "
                "web_request_id, outcome, admission_state, submission_id, "
                "started_at) VALUES (?, ?, ?, 'rejected', 'rejected', ?, ?)",
                (
                    f"call-rej-{idx}",
                    f"req-rej-{idx}",
                    "web-rej-1",
                    "sub-rej-same",
                    f"2026-06-01T10:0{idx}:00Z",
                ),
            )
        conn.commit()
    os.chmod(db_path, 0o444)
    try:
        first = export_provenance_jsonl(
            db_path, cutoff_at="2026-06-01T12:00:00Z", commit_sha="111aaa"
        )
        second = export_provenance_jsonl(
            db_path, cutoff_at="2026-06-01T12:00:00Z", commit_sha="111aaa"
        )
    finally:
        os.chmod(db_path, 0o644)
    assert first == second
    parsed = [json.loads(line) for line in first.splitlines()]
    assert len(parsed) == 2
    assert parsed[0]["event_seq"] == 2
    assert parsed[1]["submission_id"] == "sub-rej-same"
    assert parsed[1]["admission_state"] == "rejected"


def test_readonly_wal_dir_without_shm_uses_immutable_fallback(
    tmp_path: Path,
) -> None:
    """WAL DBs with -wal and no -shm inside 0o555 dirs export cleanly."""
    ro_dir = tmp_path / "ro_wal_dir"
    ro_dir.mkdir()
    db_path = ro_dir / "tasks.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT, "
            "created_at TEXT, updated_at TEXT)"
        )
        conn.execute(
            "INSERT INTO runs VALUES ('run-wal-ro', 'succeeded', "
            "'2026-06-01T01:00:00Z', '2026-06-01T01:02:00Z')"
        )
        conn.commit()
    shm_path = ro_dir / "tasks.db-shm"
    if shm_path.exists():
        shm_path.unlink()
    for item in ro_dir.iterdir():
        os.chmod(item, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        recs = collect_provenance_records(
            db_path, cutoff_at="2026-06-01T02:00:00Z", commit_sha="walro"
        )
    finally:
        os.chmod(ro_dir, 0o755)
        for item in ro_dir.iterdir():
            os.chmod(item, 0o644)
    assert len(recs) == 1
    assert recs[0]["run_id"] == "run-wal-ro"
    assert recs[0]["compute_status"] == "succeeded"


def test_cutoff_states_and_projection_filtering(tmp_path: Path) -> None:
    """Cutoff filtering preserves running, unknown, terminal, rejected."""
    db_path = tmp_path / "tasks.db"
    _seed_v2_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        rows = [
            ("r-run", "running", "2026-06-01T09:00:00Z", "ex-run"),
            ("r-unk", "mystery_state", "2026-06-01T09:01:00Z", "ex-unk"),
            ("r-can", "cancelled", "2026-06-01T09:02:00Z", "ex-can"),
            ("r-tmo", "timed_out", "2026-06-01T09:03:00Z", "ex-tmo"),
            ("r-post", "succeeded", "2026-06-01T11:30:00Z", "ex-post"),
        ]
        for rid, status, ts, ex_id in rows:
            conn.execute(
                "INSERT INTO runs (run_id, user_id, agent, origin, status, "
                "created_at, updated_at, external_execution_id) "
                "VALUES (?, 'u1', 'analyst', 'local', ?, ?, ?, ?)",
                (rid, status, ts, ts, ex_id),
            )
        _insert_v2_event(
            conn,
            (
                "ex-run",
                1,
                "execution.started",
                "running",
                "2026-06-01T09:00:01Z",
            ),
        )
        _insert_v2_event(
            conn,
            (
                "ex-run",
                2,
                "execution.succeeded",
                "succeeded",
                "2026-06-01T10:30:00Z",
            ),
        )
        conn.execute(
            "INSERT INTO execution_projection_v2 (owner_ref, execution_id, "
            "latest_seq, projection_json, updated_at) "
            "VALUES ('u1', ?, 3, ?, ?)",
            (
                "ex-unk",
                json.dumps({"status": "unknown"}),
                "2026-06-01T09:05:00Z",
            ),
        )
        conn.execute(
            "INSERT INTO execution_reservations_v2 (execution_id, "
            "submission_id, bot_request_id, web_request_id, status, "
            "admission_state, created_at) VALUES "
            "('ex-rej', 'sub-rej-res', 'bot-r', 'web-r', 'rejected', "
            "'rejected', '2026-06-01T09:10:00Z')"
        )
        conn.commit()

    out = {
        r["submission_id"]: r
        for r in collect_provenance_records(
            db_path, cutoff_at="2026-06-01T10:00:00Z", commit_sha="abc"
        )
    }
    assert "ex-post" not in out
    assert out["ex-run"]["compute_status"] == "running"
    assert out["ex-run"]["delivery_status"] == "not_started"
    assert out["ex-unk"]["compute_status"] == "unknown"
    assert out["ex-can"]["compute_status"] == "cancelled"
    assert out["ex-can"]["delivery_status"] == "not_applicable"
    assert out["ex-tmo"]["compute_status"] == "timed_out"
    assert out["sub-rej-res"]["compute_status"] == "not_admitted"
    assert out["sub-rej-res"]["delivery_status"] == "not_applicable"


def test_human_intervention_and_data_stages(tmp_path: Path) -> None:
    """Human intervention and DataStage spans obey cutoff boundaries."""
    db_path = tmp_path / "tasks.db"
    _seed_v2_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, user_id, agent, origin, status, "
            "created_at, updated_at, external_execution_id) VALUES "
            "('run-hi', 'u1', 'analyst', 'local', 'succeeded', "
            "'2026-06-01T08:00:00Z', '2026-06-01T08:10:00Z', 'exec-hi')"
        )
        _insert_v2_event(
            conn,
            (
                "exec-hi",
                1,
                "input.resolved",
                "succeeded",
                "2026-06-01T08:02:00Z",
            ),
            payload=json.dumps({"outcome": "approve"}),
        )
        _insert_v2_event(
            conn,
            (
                "exec-hi",
                2,
                "span.completed",
                "succeeded",
                "2026-06-01T08:05:00Z",
            ),
            span_id="sp-ev",
            payload=json.dumps(
                {"stage": "data_stage.result_format", "duration_ms": 42}
            ),
        )
        _insert_v2_event(
            conn,
            (
                "exec-hi",
                3,
                "execution.succeeded",
                "succeeded",
                "2026-06-01T08:09:00Z",
            ),
        )
        conn.execute(
            "INSERT INTO execution_spans (owner_ref, execution_id, span_id, "
            "kind, label_key, status, attempt, started_at, ended_at) VALUES "
            "('u1', 'exec-hi', 'sp-1', 'stage', 'data_stage.nl2sql_request', "
            "'succeeded', 1, '2026-06-01T08:01:00Z', '2026-06-01T08:01:02Z'),"
            "('u1', 'exec-hi', 'sp-2', 'stage', 'data_stage.database_query', "
            "'succeeded', 1, '2026-06-01T08:03:00Z', '2026-06-01T09:00:00Z')"
        )
        conn.execute(
            "INSERT INTO decision_events (decision_id, revision, "
            "execution_id, run_id, stage, actor, action, created_at) "
            "VALUES ('d1', 1, 'exec-hi', 'run-hi', 'approval', "
            "'human_override', 'edit', '2026-06-01T08:03:00Z')"
        )
        conn.commit()

    recs = collect_provenance_records(
        db_path, cutoff_at="2026-06-01T08:30:00Z", commit_sha="def456"
    )
    assert len(recs) == 1
    row = recs[0]
    assert row["human_intervention"] == {
        "required": True,
        "action": "approved",
    }
    stages = {item["stage"]: item for item in row["data_stages"]}
    assert stages["nl2sql_request"]["duration_ms"] == 2000
    assert stages["database_query"]["status"] == "running"
    assert stages["database_query"]["duration_ms"] is None
    assert stages["result_format"]["duration_ms"] == 42


def test_deep_genome_relay_and_manuscript_aliases(tmp_path: Path) -> None:
    """Work-item outcomes, relay correlation, and manuscript aliases align."""
    tasks_db = tmp_path / "tasks.db"
    relay_db = tmp_path / "relay.db"
    _seed_v2_db(tasks_db)
    relay_store = RelayAuditStore(str(relay_db))
    relay_store.record(
        RelayAuditRecord(
            request_id="bot-req-1",
            user_id="u1",
            key_prefix="pk-test",
            service="llm",
            call_id="call-1",
        )
    )
    with closing(sqlite3.connect(tasks_db)) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, user_id, agent, origin, status, "
            "created_at, updated_at, request_id, external_execution_id) "
            "VALUES ('run-dg', 'u1', 'deep_genome', 'local', 'mystery', "
            "'2026-06-01T07:00:00Z', '2026-06-01T07:10:00Z', 'bot-req-1', "
            "'exec-dg')"
        )
        conn.execute(
            "INSERT INTO deep_genome_work_items (work_item_id, run_id, "
            "execution_id, status, summary_markdown, created_at, updated_at) "
            "VALUES ('w1', 'run-dg', 'exec-dg', 'succeeded', 'ok', "
            "'2026-06-01T07:01:00Z', '2026-06-01T07:05:00Z')"
        )
        conn.execute(
            "INSERT INTO call_ledger_entries (call_id, request_id, "
            "web_request_id, execution_id, run_id, attempt, outcome, "
            "submission_id, started_at) VALUES ('call-1', 'bot-req-1', "
            "'web-req-1', 'exec-dg', 'run-dg', 2, 'succeeded', 'sub-dg', "
            "'2026-06-01T07:00:00Z')"
        )
        conn.commit()

    default_recs = collect_provenance_records(
        tasks_db,
        relay_audit_db=relay_db,
        cutoff_at="2026-06-01T08:00:00Z",
        commit_sha="sha1",
    )
    assert "bot_run_id" not in default_recs[0]
    alias_recs = collect_provenance_records(
        tasks_db,
        relay_audit_db=relay_db,
        cutoff_at="2026-06-01T08:00:00Z",
        commit_sha="sha1",
        manuscript_aliases=True,
    )
    row = alias_recs[0]
    assert row["web_request_id"] == "web-req-1"
    assert row["compute_status"] == "succeeded"
    assert row["bot_run_id"] == "run-dg"
    assert row["attempt_index"] == 2
    assert row["compute_outcome"] == "succeeded"
    assert row["delivery_outcome"] == "ready"
    assert row["cutoff_ts"] == "2026-06-01T08:00:00Z"


def test_missing_optional_tables_and_error_paths(tmp_path: Path) -> None:
    """Missing optional tables and empty DBs degrade cleanly without writes."""
    legacy_db = tmp_path / "legacy.db"
    with closing(sqlite3.connect(legacy_db)) as conn:
        conn.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT, "
            "created_at TEXT, updated_at TEXT)"
        )
        conn.execute(
            "INSERT INTO runs VALUES ('r-legacy', 'completed', "
            "'2026-06-01T01:00:00Z', '2026-06-01T01:02:00Z')"
        )
        conn.commit()
    recs = collect_provenance_records(
        legacy_db, cutoff_at="2026-06-01T02:00:00Z", commit_sha="legacy"
    )
    assert len(recs) == 1
    assert recs[0]["compute_status"] == "succeeded"

    empty_db = tmp_path / "empty.db"
    with closing(sqlite3.connect(empty_db)) as conn:
        conn.commit()
    assert (
        export_provenance_jsonl(empty_db, cutoff_at="2026-06-01T02:00:00Z")
        == ""
    )

    with pytest.raises(FileNotFoundError):
        collect_provenance_records(tmp_path / "missing.db")
    with pytest.raises(ValueError):
        normalize_cutoff_at("not-a-timestamp")


def test_privacy_sanitization_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Secrets, URLs, and raw prompts never leak into CLI JSONL output."""
    db_path = tmp_path / "tasks.db"
    RunRegistry(str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, user_id, agent, origin, status, "
            "result_json, error, created_at, updated_at, request_id, query) "
            "VALUES (?, ?, 'analyst', 'local', 'failed', ?, ?, ?, ?, ?, ?)",
            (
                "run-priv",
                "secret-user-999",
                json.dumps(
                    {
                        "execution": {
                            "delivery": {
                                "status": "failed",
                                "error_code": "https://secret.example/x",
                            }
                        },
                        "answer": "Bearer topsecret",
                    }
                ),
                "sk-secret-token-value",
                "2026-06-01T05:00:00Z",
                "2026-06-01T05:01:00Z",
                "https://bad.url/req",
                "raw prompt text never exported",
            ),
        )
        conn.commit()

    out_file = tmp_path / "out.jsonl"
    rc = export_cli_main(
        [
            "--tasks-db",
            str(db_path),
            "--cutoff-at",
            "2026-06-01T06:00:00Z",
            "--commit-sha",
            "cafebabe",
            "--manuscript-aliases",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    exported = out_file.read_text(encoding="utf-8")
    for forbidden in (
        "https://",
        "sk-secret",
        "Bearer",
        "secret-user-999",
        "raw prompt text",
    ):
        assert forbidden not in exported
    payload = json.loads(exported.splitlines()[0])
    assert payload["delivery_failure_category"] == "delivery_failed"
    assert payload["bot_request_id"] is None

    rc_stdout = export_cli_main(
        ["--tasks-db", str(db_path), "--cutoff-at", "2026-06-01T06:00:00Z"]
    )
    assert rc_stdout == 0
    assert "run-priv" in capsys.readouterr().out
    assert export_cli_main(["--tasks-db", str(tmp_path / "nope.db")]) == 2


def test_v1_events_a2ui_operations_and_remote_tasks(tmp_path: Path) -> None:
    """V1 events, A2UI actions, ops, and remote tasks project cleanly."""
    tasks_db = tmp_path / "tasks.db"
    relay_db = tmp_path / "relay.db"
    _seed_v2_db(tasks_db)
    RelayAuditStore(str(relay_db)).record(
        RelayAuditRecord(
            request_id="req-v1",
            user_id="u1",
            key_prefix="pk-v1",
            service="llm",
        )
    )
    with closing(sqlite3.connect(tasks_db)) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, user_id, agent, origin, status, "
            "created_at, updated_at, request_id, external_execution_id) "
            "VALUES ('run-v1', 'u1', 'deep_genome', 'local', 'succeeded', "
            "'2026-06-01T04:00:00Z', '2026-06-01T04:10:00Z', 'req-v1', "
            "'exec-v1'), "
            "('run-op', 'u1', 'analyst', 'local', 'waiting_input', "
            "'2026-06-01T04:05:00Z', '2026-06-01T04:06:00Z', 'req-op', "
            "'exec-op')"
        )
        conn.execute(
            "INSERT INTO run_events (run_id, seq, event_id, "
            "idempotency_key, schema_version, occurred_at, kind, status, "
            "summary_json, public_payload_json, target_json, created_at) "
            "VALUES ('run-v1', 1, 're-1', 'k-fail', 1, "
            "'2026-06-01T04:07:00Z', 'tracking.degraded', 'failed', '{}', "
            "?, '{}', '2026-06-01T04:07:00Z'), "
            "('run-v1', 2, 're-2', 'delivery:1', 1, "
            "'2026-06-01T04:08:00Z', 'artifact.published', 'succeeded', "
            "'{}', ?, ?, '2026-06-01T04:08:00Z')",
            (
                json.dumps({"code": "archive_publish_failed"}),
                json.dumps({"name": "run-v1-results.zip"}),
                json.dumps({"kind": "download"}),
            ),
        )
        conn.execute(
            "INSERT INTO run_a2ui_actions (run_id, user_id, surface_id, "
            "widget, action_id, channel, outcome, claimed_at, completed_at) "
            "VALUES ('run-v1', 'u1', 's1', 'confirm', 'a1', 'http', "
            "'approved', '2026-06-01T04:02:00Z', '2026-06-01T04:03:00Z')"
        )
        conn.execute(
            "INSERT INTO execution_operations_v2 (owner_ref, execution_id, "
            "operation_id, operation, expected_revision, command_hash, state, "
            "created_at, updated_at) VALUES ('u1', 'exec-op', 'op-1', "
            "'approve', 0, 'h1', 'succeeded', '2026-06-01T04:05:30Z', "
            "'2026-06-01T04:06:00Z')"
        )
        conn.execute(
            "INSERT INTO tasks (task_id, user_id, agent, status, created_at, "
            "updated_at, run_id) VALUES ('t-umb', 'u1', 'deep_genome', "
            "'running', '2026-06-01T04:01:00Z', '2026-06-01T04:05:00Z', "
            "'run-v1')"
        )
        conn.execute(
            "INSERT INTO deep_genome_remote_tasks (remote_task_id, "
            "umbrella_task_id, user_id, section_id, status, "
            "summary_markdown, created_at, updated_at) VALUES ('rem-1', "
            "'t-umb', 'u1', 'sec-1', 'succeeded', 'done', "
            "'2026-06-01T04:01:00Z', '2026-06-01T04:05:00Z')"
        )
        conn.commit()

    by_id = {
        r["run_id"]: r
        for r in collect_provenance_records(
            tasks_db,
            relay_audit_db=relay_db,
            cutoff_at="2026-06-01T05:00:00Z",
            commit_sha="v1sha",
        )
    }
    assert by_id["run-v1"]["first_delivery_outcome"] == "failed"
    assert by_id["run-v1"]["final_delivery_outcome"] == "ready"
    assert by_id["run-v1"]["human_intervention"] == {
        "required": True,
        "action": "approved",
    }
    assert by_id["run-op"]["human_intervention"] == {
        "required": True,
        "action": "approved",
    }

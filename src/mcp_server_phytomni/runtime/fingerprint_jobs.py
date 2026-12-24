# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""First-class fingerprint jobs and per-user-task claims.

One ``(fingerprint, generation)`` row is the real analysis-platform
job. Each caller-owned task is a claim on that generation. Stop
detaches the claim; the EI job is terminated only when the last
active claim leaves a still-running generation. A cancelled or
failed generation is skipped so the next submit relaunches.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Unpack, cast

from .genome_execution.admission_record import Parent
from .genome_execution.groups import Group
from .genome_execution.references import Pins
from .genome_execution.reuse import Match, ReuseOptions, reuse
from .sqlite import sqlite_connection, sqlite_transaction

__all__ = [
    "ACTIVE_CLAIM",
    "DEAD_JOB_STATUSES",
    "ClaimRecord",
    "FingerprintClaim",
    "FingerprintJob",
    "FingerprintJobDeadError",
    "FingerprintSharingForbiddenError",
    "RegisterResult",
    "RunCancelResult",
    "VerifiedReuseOptions",
    "attach_reuse_claim",
    "cancel_run_claims",
    "ensure_schema",
    "get_latest_job",
    "list_job_claims",
    "mark_job_terminal",
    "register_submitted_job",
    "reject_inflight_fingerprint_claim",
    "reusable_job_status",
    "select_verified_immutable_reuse",
    "try_attach_reuse_claim",
]

_JOB_RUNNING = "running"
_JOB_SUCCEEDED = "succeeded"
_JOB_FAILED = "failed"
_JOB_CANCELLED = "cancelled"
_JOB_CANCELLING = "cancelling"

ACTIVE_CLAIM = "active"
_CLAIM_CANCELLED = "cancelled"

DEAD_JOB_STATUSES = frozenset({_JOB_FAILED, _JOB_CANCELLED, _JOB_CANCELLING})
_REUSABLE_JOB_STATUSES = frozenset({_JOB_RUNNING, _JOB_SUCCEEDED})

_CREATE_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS fingerprint_jobs (
    fingerprint TEXT NOT NULL,
    generation INTEGER NOT NULL,
    ei_task_id TEXT NOT NULL,
    status TEXT NOT NULL,
    output_dir TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (fingerprint, generation)
)
"""

_CREATE_CLAIMS_DDL = """
CREATE TABLE IF NOT EXISTS fingerprint_job_claims (
    claimant_task_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    generation INTEGER NOT NULL,
    claim_state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

_CREATE_INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_fingerprint_jobs_ei "
    "ON fingerprint_jobs(ei_task_id)",
    "CREATE INDEX IF NOT EXISTS idx_fingerprint_jobs_fp "
    "ON fingerprint_jobs(fingerprint, generation DESC)",
    "CREATE INDEX IF NOT EXISTS idx_fingerprint_claims_run "
    "ON fingerprint_job_claims(run_id, user_id)",
    "CREATE INDEX IF NOT EXISTS idx_fingerprint_claims_job "
    "ON fingerprint_job_claims(fingerprint, generation, claim_state)",
)


class FingerprintJobDeadError(RuntimeError):
    """Raised when a claim cannot attach to a dead generation."""


class FingerprintSharingForbiddenError(RuntimeError):
    """Raised when isolated execution tries to share a fingerprint job."""


class VerifiedReuseOptions(ReuseOptions, total=False):
    """Optional arguments forwarded to ``genome_execution.reuse``."""

    claimant_task_id: str | None


@dataclass(frozen=True, slots=True)
class _ClaimTarget:
    """Ownership and fingerprint target fields for one claim row."""

    claimant_task_id: str
    run_id: str
    user_id: str
    fingerprint: str
    generation: int


@dataclass(frozen=True, slots=True)
class ClaimRecord(_ClaimTarget):
    """Read-only view of one persisted ``fingerprint_job_claims`` row."""

    claim_state: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class FingerprintClaim:
    """Caller identity attached to one fingerprint generation."""

    fingerprint: str
    ei_task_id: str
    output_dir: str
    claimant_task_id: str
    run_id: str
    user_id: str


@dataclass(frozen=True, slots=True)
class FingerprintJob:
    """One analysis-platform job keyed by fingerprint generation."""

    fingerprint: str
    generation: int
    ei_task_id: str
    status: str
    output_dir: str


@dataclass(frozen=True, slots=True)
class RegisterResult:
    """Outcome of recording a freshly submitted EI job."""

    job: FingerprintJob
    orphan_ei_task_id: str | None


@dataclass(frozen=True, slots=True)
class RunCancelResult:
    """Claims detached for one user run, plus EI ids to terminate."""

    detached_claimants: tuple[str, ...]
    terminate_ei_ids: tuple[str, ...]


def _now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def reusable_job_status(
    prior_status: object,
) -> Literal["running", "succeeded"]:
    """Map a platform or cache status onto a reusable fingerprint job."""
    if str(prior_status or "").lower() in {
        "succeeded",
        "success",
        "completed",
        "done",
    }:
        return "succeeded"
    return "running"


def try_attach_reuse_claim(
    db_path: str,
    *,
    fingerprint: str,
    prior: Mapping[str, Any],
    reuse_ids: tuple[str, str] | None,
    identity: tuple[str, str],
) -> tuple[str, str] | None:
    """Attach a reuse claim, or return None when the generation is dead."""
    if reuse_ids is None:
        return None
    caller_task_id, source_task_id = reuse_ids
    run_id, user_id = identity
    try:
        attach_reuse_claim(
            db_path,
            FingerprintClaim(
                fingerprint=fingerprint,
                ei_task_id=str(source_task_id),
                output_dir=str(prior.get("output_dir") or ""),
                claimant_task_id=caller_task_id,
                run_id=run_id,
                user_id=user_id,
            ),
            job_status=reusable_job_status(prior.get("status")),
        )
    except FingerprintJobDeadError:
        return None
    return reuse_ids


def ensure_schema(db_path: str) -> None:
    """Create fingerprint job tables and indexes when missing."""
    with sqlite_transaction(db_path) as connection:
        connection.execute(_CREATE_JOBS_DDL)
        connection.execute(_CREATE_CLAIMS_DDL)
        for statement in _CREATE_INDEXES:
            connection.execute(statement)


def _ensure_schema_on(connection: object) -> None:
    """Create tables on an already-open transaction."""
    execute = getattr(connection, "execute")
    execute(_CREATE_JOBS_DDL)
    execute(_CREATE_CLAIMS_DDL)
    for statement in _CREATE_INDEXES:
        execute(statement)


def _row_to_job(row: object) -> FingerprintJob:
    """Project one SELECT row into a job value."""
    fingerprint, generation, ei_task_id, status, output_dir = cast(
        tuple[Any, Any, Any, Any, Any],
        row,
    )
    return FingerprintJob(
        fingerprint=str(fingerprint),
        generation=int(generation),
        ei_task_id=str(ei_task_id),
        status=str(status),
        output_dir=str(output_dir or ""),
    )


def _select_latest(
    connection: object, fingerprint: str
) -> FingerprintJob | None:
    """Return the newest generation for ``fingerprint``, if any."""
    with closing(
        getattr(connection, "execute")(
            "SELECT fingerprint, generation, ei_task_id, status, output_dir "
            "FROM fingerprint_jobs WHERE fingerprint = ? "
            "ORDER BY generation DESC LIMIT 1",
            (fingerprint,),
        )
    ) as cursor:
        row = cursor.fetchone()
    if row is None:
        return None
    return _row_to_job(row)


def get_latest_job(db_path: str, fingerprint: str) -> FingerprintJob | None:
    """Return the newest fingerprint generation, creating schema first."""
    with sqlite_connection(db_path) as connection:
        _ensure_schema_on(connection)
        return _select_latest(connection, fingerprint)


def _has_table(connection: object, table_name: str) -> bool:
    with closing(
        getattr(connection, "execute")(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        )
    ) as cursor:
        return cursor.fetchone() is not None


def list_job_claims(
    db_path: str,
    *,
    fingerprint: str | None = None,
    run_id: str | None = None,
    user_id: str | None = None,
) -> tuple[ClaimRecord, ...]:
    """Query legacy or active fingerprint claims without mutating rows."""
    clauses: list[str] = []
    params: list[object] = []
    if fingerprint is not None:
        clauses.append("fingerprint = ?")
        params.append(fingerprint)
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(run_id)
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(user_id)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with sqlite_connection(db_path) as connection:
        if not _has_table(connection, "fingerprint_job_claims"):
            return ()
        with closing(
            connection.execute(
                "SELECT claimant_task_id, run_id, user_id, fingerprint, "
                "generation, claim_state, created_at, updated_at "
                f"FROM fingerprint_job_claims {where_sql} "
                "ORDER BY created_at ASC, claimant_task_id ASC",
                tuple(params),
            )
        ) as cursor:
            rows = cursor.fetchall()
    return tuple(
        ClaimRecord(
            claimant_task_id=str(row[0]),
            run_id=str(row[1]),
            user_id=str(row[2]),
            fingerprint=str(row[3]),
            generation=int(row[4]),
            claim_state=str(row[5]),
            created_at=str(row[6]),
            updated_at=str(row[7]),
        )
        for row in rows
    )


def reject_inflight_fingerprint_claim(
    db_path: str,
    fingerprint: str,
    *,
    claimant_task_id: str | None = None,
) -> None:
    """Raise when an active fingerprint job would be shared in flight."""
    with sqlite_connection(db_path) as connection:
        if not _has_table(connection, "fingerprint_jobs"):
            return
        latest = _select_latest(connection, fingerprint)
    if latest is None or latest.status != _JOB_RUNNING:
        return
    suffix = f" for claimant {claimant_task_id}" if claimant_task_id else ""
    raise FingerprintSharingForbiddenError(
        f"cannot share active fingerprint job {latest.ei_task_id}{suffix}"
    )


def select_verified_immutable_reuse(
    db_path: str,
    fingerprint: str,
    *,
    parent: Parent,
    pins: Pins,
    versions: tuple[Group, ...],
    **options: Unpack[VerifiedReuseOptions],
) -> Match:
    """Reject in-flight sharing, then evaluate verified immutable reuse.

    Complements ``reject_inflight_fingerprint_claim`` without altering
    legacy fingerprint job reads or writes. A legacy ``succeeded`` row
    never grants reuse without verified immutable provenance.
    """
    claimant_task_id = options.get("claimant_task_id")
    reuse_opts = cast(
        ReuseOptions,
        {k: v for k, v in options.items() if k != "claimant_task_id"},
    )
    if not (parent.replayed or bool(options.get("is_replayed_request"))):
        reject_inflight_fingerprint_claim(
            db_path,
            fingerprint,
            claimant_task_id=claimant_task_id,
        )
    return reuse(parent, pins, versions, **reuse_opts)


def _insert_claim(
    connection: object,
    claim: FingerprintClaim,
    generation: int,
    now: str,
) -> None:
    """Insert or refresh one active claim."""
    getattr(connection, "execute")(
        "INSERT INTO fingerprint_job_claims ("
        "claimant_task_id, run_id, user_id, fingerprint, generation, "
        "claim_state, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(claimant_task_id) DO UPDATE SET "
        "run_id = excluded.run_id, "
        "user_id = excluded.user_id, "
        "fingerprint = excluded.fingerprint, "
        "generation = excluded.generation, "
        "claim_state = excluded.claim_state, "
        "updated_at = excluded.updated_at",
        (
            claim.claimant_task_id,
            claim.run_id,
            claim.user_id,
            claim.fingerprint,
            generation,
            ACTIVE_CLAIM,
            now,
            now,
        ),
    )


def attach_reuse_claim(
    db_path: str,
    claim: FingerprintClaim,
    job_status: Literal["running", "succeeded"] = "running",
    *,
    allow_inflight_sharing: bool = True,
) -> FingerprintJob:
    """Attach a caller-owned task to a live generation, promoting if needed.

    A missing job row is inserted as generation 1 so legacy ``tasks``
    reuse rows become first-class jobs. A dead or cancelling latest
    generation raises ``FingerprintJobDeadError`` so the caller relaunches.
    """
    if not allow_inflight_sharing:
        raise FingerprintSharingForbiddenError(
            "isolated execution cannot attach fingerprint reuse claims"
        )
    if job_status not in _REUSABLE_JOB_STATUSES:
        raise ValueError("job_status must be running or succeeded")
    now = _now_iso()
    with sqlite_connection(db_path) as connection:
        _ensure_schema_on(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            latest = _select_latest(connection, claim.fingerprint)
            if latest is not None and latest.status in DEAD_JOB_STATUSES:
                raise FingerprintJobDeadError(
                    "fingerprint generation is no longer reusable"
                )
            status: str
            if latest is None:
                connection.execute(
                    "INSERT INTO fingerprint_jobs ("
                    "fingerprint, generation, ei_task_id, status, "
                    "output_dir, created_at, updated_at"
                    ") VALUES (?, 1, ?, ?, ?, ?, ?)",
                    (
                        claim.fingerprint,
                        claim.ei_task_id,
                        job_status,
                        claim.output_dir,
                        now,
                        now,
                    ),
                )
                generation = 1
                status = job_status
            else:
                if latest.ei_task_id != claim.ei_task_id:
                    raise FingerprintJobDeadError(
                        "reuse ei_task_id does not match the live generation"
                    )
                if (
                    job_status == _JOB_SUCCEEDED
                    and latest.status == _JOB_RUNNING
                ):
                    connection.execute(
                        "UPDATE fingerprint_jobs SET status = ?, "
                        "updated_at = ? WHERE fingerprint = ? "
                        "AND generation = ?",
                        (
                            job_status,
                            now,
                            claim.fingerprint,
                            latest.generation,
                        ),
                    )
                    status = job_status
                else:
                    status = latest.status
                generation = latest.generation
            _insert_claim(connection, claim, generation, now)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return FingerprintJob(
            fingerprint=claim.fingerprint,
            generation=generation,
            ei_task_id=claim.ei_task_id,
            status=status,
            output_dir=claim.output_dir,
        )


def register_submitted_job(
    db_path: str,
    claim: FingerprintClaim,
    *,
    force_new: bool = False,
    rejected_ei_task_id: str | None = None,
    allow_inflight_sharing: bool = True,
) -> RegisterResult:
    """Record a newly submitted EI job or attach after a lost race.

    ``force_new`` opens the next generation even when a running job
    exists (DeepGenome polling callers that must own a terminal task).
    Otherwise a concurrent miss attaches to the winner and returns the
    caller's EI id as ``orphan_ei_task_id`` so the caller can terminate
    the duplicate.

    ``rejected_ei_task_id`` excludes the actual source rejected by the
    caller, including a generation materialized while its probe awaited.
    A concurrent replacement remains eligible for submit-race sharing.
    Compare this identity inside the write transaction, not a pre-probe
    snapshot of whether any generation exists.
    """
    now = _now_iso()
    with sqlite_connection(db_path) as connection:
        _ensure_schema_on(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            latest = _select_latest(connection, claim.fingerprint)
            open_new = (
                force_new
                or latest is None
                or latest.status in DEAD_JOB_STATUSES
                or latest.ei_task_id == rejected_ei_task_id
            )
            if not open_new and latest is not None:
                if not allow_inflight_sharing:
                    raise FingerprintSharingForbiddenError(
                        "isolated execution cannot share active fingerprint "
                        f"job {latest.ei_task_id}"
                    )
                _insert_claim(connection, claim, latest.generation, now)
                orphan = (
                    claim.ei_task_id
                    if claim.ei_task_id != latest.ei_task_id
                    else None
                )
                connection.execute("COMMIT")
                return RegisterResult(latest, orphan)
            generation = 1 if latest is None else latest.generation + 1
            connection.execute(
                "INSERT INTO fingerprint_jobs ("
                "fingerprint, generation, ei_task_id, status, "
                "output_dir, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    claim.fingerprint,
                    generation,
                    claim.ei_task_id,
                    _JOB_RUNNING,
                    claim.output_dir,
                    now,
                    now,
                ),
            )
            _insert_claim(connection, claim, generation, now)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return RegisterResult(
            FingerprintJob(
                fingerprint=claim.fingerprint,
                generation=generation,
                ei_task_id=claim.ei_task_id,
                status=_JOB_RUNNING,
                output_dir=claim.output_dir,
            ),
            None,
        )


def mark_job_terminal(
    db_path: str,
    ei_task_id: str,
    status: Literal["succeeded", "failed", "cancelled"],
) -> bool:
    """Settle running jobs without overriding pending cancellation intent."""
    if status not in {_JOB_SUCCEEDED, _JOB_FAILED, _JOB_CANCELLED}:
        raise ValueError("status must be a terminal fingerprint job state")
    now = _now_iso()
    with sqlite_connection(db_path) as connection:
        _ensure_schema_on(connection)
        cursor = connection.execute(
            "UPDATE fingerprint_jobs SET status = ?, updated_at = ? "
            "WHERE ei_task_id = ? AND "
            "(status = ? OR (status = ? AND ? = ?))",
            (
                status,
                now,
                ei_task_id,
                _JOB_RUNNING,
                _JOB_CANCELLING,
                status,
                _JOB_CANCELLED,
            ),
        )
        return int(cursor.rowcount) == 1


def _fetch_active_run_claims(
    connection: object, run_id: str, user_id: str
) -> list[tuple[object, object, object]]:
    """Return active claims for one owner run, joining tasks when present."""
    with closing(
        getattr(connection, "execute")(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    ) as cursor:
        tables = {str(row[0]) for row in cursor}
    if "tasks" in tables:
        with closing(
            getattr(connection, "execute")(
                "SELECT claimant_task_id, fingerprint, generation "
                "FROM fingerprint_job_claims "
                "WHERE claim_state = ? AND ("
                "(run_id = ? AND user_id = ?) OR claimant_task_id IN ("
                "SELECT task_id FROM tasks WHERE run_id = ? "
                "AND user_id = ?))",
                (ACTIVE_CLAIM, run_id, user_id, run_id, user_id),
            )
        ) as cursor:
            return list(cursor.fetchall())
    with closing(
        getattr(connection, "execute")(
            "SELECT claimant_task_id, fingerprint, generation "
            "FROM fingerprint_job_claims "
            "WHERE run_id = ? AND user_id = ? AND claim_state = ?",
            (run_id, user_id, ACTIVE_CLAIM),
        )
    ) as cursor:
        return list(cursor.fetchall())


def _active_claim_count(
    connection: object, fingerprint: str, generation: int
) -> int:
    """Count still-active claims on one generation."""
    with closing(
        getattr(connection, "execute")(
            "SELECT COUNT(*) FROM fingerprint_job_claims "
            "WHERE fingerprint = ? AND generation = ? AND claim_state = ?",
            (fingerprint, generation, ACTIVE_CLAIM),
        )
    ) as cursor:
        row = cursor.fetchone()
    if row is None:
        return 0
    return int(row[0])


def _detach_active_claims(
    connection: object,
    claims: list[tuple[object, object, object]],
    now: str,
) -> tuple[list[str], set[tuple[str, int]]]:
    """Mark the given claims cancelled and return touched generations."""
    detached: list[str] = []
    touched: set[tuple[str, int]] = set()
    execute = getattr(connection, "execute")
    for claimant_task_id, fingerprint, generation in claims:
        execute(
            "UPDATE fingerprint_job_claims SET claim_state = ?, "
            "updated_at = ? WHERE claimant_task_id = ? "
            "AND claim_state = ?",
            (
                _CLAIM_CANCELLED,
                now,
                claimant_task_id,
                ACTIVE_CLAIM,
            ),
        )
        detached.append(str(claimant_task_id))
        touched.add((str(fingerprint), int(cast(Any, generation))))
    return detached, touched


def _mark_zero_claim_jobs_cancelling(
    connection: object,
    touched: set[tuple[str, int]],
    now: str,
) -> list[str]:
    """Mark last-claim running jobs cancelling and return their EI ids."""
    terminate: list[str] = []
    execute = getattr(connection, "execute")
    for fingerprint, generation in touched:
        if _active_claim_count(connection, fingerprint, generation) > 0:
            continue
        with closing(
            execute(
                "SELECT ei_task_id, status FROM fingerprint_jobs "
                "WHERE fingerprint = ? AND generation = ?",
                (fingerprint, generation),
            )
        ) as cursor:
            job = cursor.fetchone()
        if job is None:
            continue
        ei_task_id, status = str(job[0]), str(job[1])
        if status != _JOB_RUNNING:
            continue
        with closing(
            execute(
                "UPDATE fingerprint_jobs SET status = ?, "
                "updated_at = ? WHERE fingerprint = ? "
                "AND generation = ? AND status = ?",
                (
                    _JOB_CANCELLING,
                    now,
                    fingerprint,
                    generation,
                    _JOB_RUNNING,
                ),
            )
        ) as cursor:
            rowcount = int(cursor.rowcount)
        if rowcount == 1:
            terminate.append(ei_task_id)
    return terminate


def _apply_run_claim_cancel(
    connection: object, run_id: str, user_id: str, now: str
) -> RunCancelResult:
    """Detach one run's claims and mark last-claim jobs for terminate."""
    claims = _fetch_active_run_claims(connection, run_id, user_id)
    detached, touched = _detach_active_claims(connection, claims, now)
    terminate = _mark_zero_claim_jobs_cancelling(connection, touched, now)
    return RunCancelResult(tuple(detached), tuple(terminate))


def cancel_run_claims(
    db_path: str,
    *,
    run_id: str,
    user_id: str,
) -> RunCancelResult:
    """Detach this run's claims and mark last-claim jobs for terminate.

    Succeeded generations are never terminated. A running generation
    whose active count reaches zero is marked ``cancelling`` and its
    ``ei_task_id`` is returned so the caller can ``task_delete``.
    """
    if not run_id or not user_id:
        return RunCancelResult((), ())
    now = _now_iso()
    with sqlite_connection(db_path) as connection:
        _ensure_schema_on(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            result = _apply_run_claim_cancel(connection, run_id, user_id, now)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return result

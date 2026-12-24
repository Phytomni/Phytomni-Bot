# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable cutoff snapshot builders, comparators, and SQLite reader."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ._outcomes_classify import classify
from ._outcomes_models import (
    OUTCOMES_SCHEMA_VERSION,
    TARGET_BOT,
    TARGET_WEB,
    TERMINATION_CAUSE_DELIVERY_FAILURE,
    TERMINATION_CAUSE_TIMEOUT,
    CutoffSnapshot,
    DeliveryFacts,
    LinkedLateDelivery,
    Outcome,
    OutcomesError,
    SnapshotComparison,
    SnapshotEntry,
    SnapshotTransition,
    TargetReadback,
    ThreePartyVerification,
    validate_cutoff,
    validate_party,
    validate_target,
)
from .exit_obligations import table_exists
from .result_revision import FormalEntry, ResultRevision

__all__ = [
    "build_cutoff_snapshot",
    "collect_genome_outcomes_from_conn",
    "compare_cutoff_snapshots",
    "compute_snapshot_digest",
    "export_genome_outcomes_jsonl",
    "load_cutoff_snapshot_jsonl",
    "snapshot_comparison_to_dict",
    "snapshot_to_dicts",
    "verify_three_party_snapshots",
]

_FORBIDDEN_MARKERS = ("http://", "https://", "obs://", "sk-", "bearer ")


def _sanitize_text(value: object) -> str:
    text = str(value or "").strip()
    low = text.lower()
    if any(marker in low for marker in _FORBIDDEN_MARKERS):
        return "redacted"
    return text


def _entry_to_dict(entry: SnapshotEntry) -> dict[str, Any]:
    return {
        "schema_version": OUTCOMES_SCHEMA_VERSION,
        "record_type": "genome_outcome",
        "submission_id": _sanitize_text(entry.submission_id),
        "owner_id": _sanitize_text(entry.owner_id),
        "parent_id": _sanitize_text(entry.parent_id),
        "business_attempt": entry.business_attempt,
        "manifest_digest": _sanitize_text(entry.manifest_digest),
        "revision_id": (
            _sanitize_text(entry.revision_id)
            if entry.revision_id is not None
            else None
        ),
        "target": entry.target,
        "service": entry.service,
        "execution_status": entry.execution_status,
        "complete": entry.complete,
        "timeout": entry.timeout,
        "degraded": entry.degraded,
        "accepted_count": entry.accepted_count,
        "delivery_phase": entry.delivery_phase,
        "delivery_index": entry.delivery_index,
        "late": entry.late,
        "late_delivery_at": entry.late_delivery_at,
        "original_unchanged": entry.original_unchanged,
        "linked_late_count": entry.linked_late_count,
        "supplemental_count": entry.supplemental_count,
        "save_failure_count": entry.save_failure_count,
        "reproducibility_incomplete": entry.reproducibility_incomplete,
    }


def _dict_to_entry(raw: Mapping[str, Any]) -> SnapshotEntry:
    rev = raw.get("revision_id")
    idx = raw.get("delivery_index")
    late_at = raw.get("late_delivery_at")
    return SnapshotEntry(
        submission_id=str(raw["submission_id"]),
        owner_id=str(raw["owner_id"]),
        parent_id=str(raw["parent_id"]),
        business_attempt=int(raw["business_attempt"]),
        manifest_digest=str(raw["manifest_digest"]),
        revision_id=str(rev) if rev is not None else None,
        target=str(raw["target"]),
        service=str(raw["service"]),
        execution_status=str(raw["execution_status"]),
        complete=bool(raw["complete"]),
        timeout=bool(raw["timeout"]),
        degraded=bool(raw["degraded"]),
        accepted_count=int(raw["accepted_count"]),
        delivery_phase=str(raw["delivery_phase"]),
        delivery_index=int(idx) if idx is not None else None,
        late=bool(raw["late"]),
        late_delivery_at=int(late_at) if late_at is not None else None,
        original_unchanged=bool(raw["original_unchanged"]),
        linked_late_count=int(raw["linked_late_count"]),
        supplemental_count=int(raw["supplemental_count"]),
        save_failure_count=int(raw["save_failure_count"]),
        reproducibility_incomplete=bool(raw["reproducibility_incomplete"]),
    )


def compute_snapshot_digest(
    *,
    batch_id: str,
    party: str,
    cutoff: int,
    accepted_count: int,
    records: tuple[SnapshotEntry, ...],
) -> str:
    """Compute canonical SHA-256 over all immutable snapshot fields."""
    return canonical_sha256(
        {
            "accepted_count": accepted_count,
            "batch_id": batch_id,
            "cutoff": cutoff,
            "party": party,
            "records": [_entry_to_dict(item) for item in records],
            "schema_version": OUTCOMES_SCHEMA_VERSION,
        }
    )


def _entry_from_outcome(
    facts: DeliveryFacts, outcome: Outcome
) -> SnapshotEntry:
    return SnapshotEntry(
        submission_id=facts.submission_id,
        owner_id=facts.owner_id,
        parent_id=facts.parent_id,
        business_attempt=facts.business_attempt,
        manifest_digest=facts.manifest_digest,
        revision_id=outcome.revision_id,
        target=outcome.target,
        service=outcome.service,
        execution_status=outcome.execution_status,
        complete=outcome.complete,
        timeout=outcome.timeout,
        degraded=outcome.degraded,
        accepted_count=outcome.accepted_count,
        delivery_phase=outcome.delivery_phase,
        delivery_index=outcome.delivery_index,
        late=outcome.late,
        late_delivery_at=outcome.late_delivery_at,
        original_unchanged=outcome.original_unchanged,
        linked_late_count=len(outcome.linked_late_deliveries),
        supplemental_count=len(outcome.supplemental_group_ids),
        save_failure_count=len(outcome.save_failure_events),
        reproducibility_incomplete=outcome.reproducibility_incomplete,
    )


def build_cutoff_snapshot(
    facts_list: Sequence[DeliveryFacts],
    *,
    batch_id: str,
    party: str,
    cutoff: int,
) -> CutoffSnapshot:
    """Build a frozen immutable snapshot strictly evaluated at ``cutoff``."""
    checked_party = validate_party(party)
    checked_cutoff = validate_cutoff(cutoff)
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise OutcomesError("invalid_batch_id", repr(batch_id))
    clean_batch = batch_id.strip()
    entries = [
        _entry_from_outcome(facts, classify(facts, checked_cutoff))
        for facts in facts_list
    ]
    ordered = tuple(
        sorted(
            entries,
            key=lambda item: (
                item.submission_id,
                item.business_attempt,
                item.target,
            ),
        )
    )
    accepted_total = sum(item.accepted_count for item in ordered)
    digest = compute_snapshot_digest(
        batch_id=clean_batch,
        party=checked_party,
        cutoff=checked_cutoff,
        accepted_count=accepted_total,
        records=ordered,
    )
    return CutoffSnapshot(
        schema_version=OUTCOMES_SCHEMA_VERSION,
        batch_id=clean_batch,
        party=checked_party,
        cutoff=checked_cutoff,
        accepted_count=accepted_total,
        records=ordered,
        snapshot_digest=digest,
    )


def _snapshot_intact(snapshot: CutoffSnapshot) -> bool:
    expected = compute_snapshot_digest(
        batch_id=snapshot.batch_id,
        party=snapshot.party,
        cutoff=snapshot.cutoff,
        accepted_count=snapshot.accepted_count,
        records=snapshot.records,
    )
    return expected == snapshot.snapshot_digest


_SnapKey = tuple[str, str, str, int]


def _index_snapshot_records(
    snapshot: CutoffSnapshot,
) -> tuple[dict[_SnapKey, SnapshotEntry], bool]:
    indexed: dict[_SnapKey, SnapshotEntry] = {}
    has_dup = False
    for item in snapshot.records:
        key: _SnapKey = (
            item.owner_id,
            item.parent_id,
            item.submission_id,
            item.business_attempt,
        )
        if key in indexed:
            has_dup = True
            continue
        indexed[key] = item
    return indexed, has_dup


def compare_cutoff_snapshots(
    before: CutoffSnapshot, after: CutoffSnapshot
) -> SnapshotComparison:
    """Compare two independent snapshots while checking frozen immutability."""
    before_map, before_dup = _index_snapshot_records(before)
    after_map, after_dup = _index_snapshot_records(after)
    if before_dup or after_dup:
        raise OutcomesError(
            "duplicate_snapshot_key",
            f"before={before_dup} after={after_dup}",
        )
    keys = sorted(set(before_map) | set(after_map))
    transitions = tuple(
        SnapshotTransition(
            submission_id=key[2],
            business_attempt=key[3],
            parent_id=key[1],
            owner_id=key[0],
            before_service=(
                before_map[key].service if key in before_map else None
            ),
            after_service=after_map[key].service if key in after_map else None,
            before_phase=(
                before_map[key].delivery_phase if key in before_map else None
            ),
            after_phase=(
                after_map[key].delivery_phase if key in after_map else None
            ),
            before_complete=(
                before_map[key].complete if key in before_map else None
            ),
            after_complete=(
                after_map[key].complete if key in after_map else None
            ),
            after_late_delivery_at=(
                after_map[key].late_delivery_at if key in after_map else None
            ),
            after_linked_late_count=(
                after_map[key].linked_late_count if key in after_map else 0
            ),
        )
        for key in keys
    )
    return SnapshotComparison(
        before_unchanged=_snapshot_intact(before),
        independent_batches=(
            before.batch_id != after.batch_id and before.cutoff < after.cutoff
        ),
        before_batch_id=before.batch_id,
        after_batch_id=after.batch_id,
        before_cutoff=before.cutoff,
        after_cutoff=after.cutoff,
        accepted_delta=after.accepted_count - before.accepted_count,
        transitions=transitions,
    )


def _compare_three_party_rows(
    web_by: dict[_SnapKey, SnapshotEntry],
    bot_by: dict[_SnapKey, SnapshotEntry],
    stats_by: dict[_SnapKey, SnapshotEntry],
) -> list[str]:
    reasons: list[str] = []
    if set(web_by) != set(stats_by) or set(web_by) != set(bot_by):
        return ["submission_set_mismatch"]
    for key, web_row in web_by.items():
        sid = key[2]
        stats_row = stats_by[key]
        bot_row = bot_by[key]
        if web_row.target != TARGET_WEB:
            reasons.append(f"non_web_target_in_web_snapshot:{sid}")
        if (
            web_row.service != stats_row.service
            or web_row.complete != stats_row.complete
        ):
            reasons.append(f"web_stats_verdict_mismatch:{sid}")
        if (
            bot_row.target == TARGET_BOT
            and bot_row.complete
            and not web_row.complete
            and stats_row.complete
        ):
            reasons.append(f"bot_impersonated_web:{sid}")
    return reasons


def verify_three_party_snapshots(
    web_snap: CutoffSnapshot,
    bot_snap: CutoffSnapshot,
    stats_snap: CutoffSnapshot,
) -> ThreePartyVerification:
    """Verify Web, Bot, and Statistics snapshots at one common cutoff."""
    reasons: list[str] = []
    for snap in (web_snap, bot_snap, stats_snap):
        if not _snapshot_intact(snap):
            reasons.append(f"digest_mismatch:{snap.party}")
    if len({web_snap.cutoff, bot_snap.cutoff, stats_snap.cutoff}) != 1:
        reasons.append("cutoff_mismatch")
    if not (
        web_snap.accepted_count
        == bot_snap.accepted_count
        == stats_snap.accepted_count
    ):
        reasons.append("accepted_count_mismatch")
    web_by, web_dup = _index_snapshot_records(web_snap)
    bot_by, bot_dup = _index_snapshot_records(bot_snap)
    stats_by, stats_dup = _index_snapshot_records(stats_snap)
    if web_dup:
        reasons.append(f"duplicate_snapshot_key:{web_snap.party}")
    if bot_dup:
        reasons.append(f"duplicate_snapshot_key:{bot_snap.party}")
    if stats_dup:
        reasons.append(f"duplicate_snapshot_key:{stats_snap.party}")
    if not (web_dup or bot_dup or stats_dup):
        reasons.extend(_compare_three_party_rows(web_by, bot_by, stats_by))
    return ThreePartyVerification(
        aligned=not reasons,
        cutoff=web_snap.cutoff,
        web_accepted_count=web_snap.accepted_count,
        bot_accepted_count=bot_snap.accepted_count,
        stats_accepted_count=stats_snap.accepted_count,
        reasons=tuple(reasons),
    )


def snapshot_comparison_to_dict(
    comparison: SnapshotComparison,
) -> dict[str, Any]:
    """Serialize a :class:`SnapshotComparison` as JSON-friendly dict."""
    return {
        "before_unchanged": comparison.before_unchanged,
        "independent_batches": comparison.independent_batches,
        "before_batch_id": comparison.before_batch_id,
        "after_batch_id": comparison.after_batch_id,
        "before_cutoff": comparison.before_cutoff,
        "after_cutoff": comparison.after_cutoff,
        "accepted_delta": comparison.accepted_delta,
        "transitions": [
            {
                "owner_id": item.owner_id,
                "parent_id": item.parent_id,
                "submission_id": item.submission_id,
                "business_attempt": item.business_attempt,
                "before_service": item.before_service,
                "after_service": item.after_service,
                "before_phase": item.before_phase,
                "after_phase": item.after_phase,
                "before_complete": item.before_complete,
                "after_complete": item.after_complete,
                "after_late_delivery_at": item.after_late_delivery_at,
                "after_linked_late_count": item.after_linked_late_count,
            }
            for item in comparison.transitions
        ],
    }


def snapshot_to_dicts(snapshot: CutoffSnapshot) -> list[dict[str, Any]]:
    """Serialize a cutoff snapshot into JSONL-ready metadata + item rows."""
    header: dict[str, Any] = {
        "schema_version": snapshot.schema_version,
        "record_type": "genome_outcome_snapshot",
        "batch_id": _sanitize_text(snapshot.batch_id),
        "party": snapshot.party,
        "cutoff": snapshot.cutoff,
        "accepted_count": snapshot.accepted_count,
        "snapshot_digest": snapshot.snapshot_digest,
    }
    rows = [header]
    for item in snapshot.records:
        row = _entry_to_dict(item)
        row["batch_id"] = _sanitize_text(snapshot.batch_id)
        row["party"] = snapshot.party
        row["cutoff"] = snapshot.cutoff
        rows.append(row)
    return rows


def load_cutoff_snapshot_jsonl(path: str | Path) -> CutoffSnapshot:
    """Load an immutable cutoff snapshot exported as JSONL."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header: dict[str, Any] | None = None
    entries: list[SnapshotEntry] = []
    for line in lines:
        if not line.strip():
            continue
        parsed = json.loads(line)
        rec_type = parsed.get("record_type")
        if rec_type == "genome_outcome_snapshot":
            header = parsed
        elif rec_type == "genome_outcome":
            entries.append(_dict_to_entry(parsed))
    if header is None:
        raise OutcomesError("missing_snapshot_header", str(path))
    snap = CutoffSnapshot(
        schema_version=int(header["schema_version"]),
        batch_id=str(header["batch_id"]),
        party=validate_party(header["party"]),
        cutoff=validate_cutoff(header["cutoff"]),
        accepted_count=int(header["accepted_count"]),
        records=tuple(entries),
        snapshot_digest=str(header["snapshot_digest"]),
    )
    if not _snapshot_intact(snap):
        raise OutcomesError("snapshot_digest_mismatch", str(path))
    return snap


def _decode_str_tuple(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw.strip():
        return ()
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


class _ParentCtx(NamedTuple):
    conn: sqlite3.Connection
    owner_id: str
    parent_id: str
    submission_id: str
    attempt: int
    manifest_digest: str
    cutoff: int


def _load_revision(
    ctx: _ParentCtx, revision_id: str | None
) -> ResultRevision | None:
    if not table_exists(ctx.conn, "ge_result_revisions"):
        return None
    cols = (
        "revision_id, owner_id, parent_id, submission_id, business_attempt, "
        "execution_id, manifest_digest, contract_version, revision_number, "
        "base_revision_id, mapping_digest, formal_map_json, entries_json, "
        "sealed_at"
    )
    scope_sql = (
        "owner_id = ? AND parent_id = ? AND submission_id = ? "
        "AND business_attempt = ? AND manifest_digest = ? "
    )
    scope_args = (
        ctx.owner_id,
        ctx.parent_id,
        ctx.submission_id,
        ctx.attempt,
        ctx.manifest_digest,
    )
    if revision_id is not None:
        row = ctx.conn.execute(
            f"SELECT {cols} FROM ge_result_revisions WHERE {scope_sql}"
            "AND revision_id = ? AND sealed_at <= ?",
            (*scope_args, revision_id, ctx.cutoff),
        ).fetchone()
    else:
        row = ctx.conn.execute(
            f"SELECT {cols} FROM ge_result_revisions WHERE {scope_sql}"
            "AND sealed_at <= ? ORDER BY revision_number DESC LIMIT 1",
            (*scope_args, ctx.cutoff),
        ).fetchone()
    if row is None:
        return None
    raw_entries = json.loads(str(row[12]))
    entries = tuple(
        FormalEntry(
            child_id=str(item["child_id"]),
            group_id=str(item["group_id"]),
            group_revision=int(item["group_revision"]),
            source=int(item["source"]),
            source_id=str(item["source_id"]),
            generation=int(item["generation"]),
            dispatch_key=str(item["dispatch_key"]),
            required_items=tuple(str(x) for x in item["required_items"]),
            covered_required=tuple(str(x) for x in item["covered_required"]),
            missing_items=tuple(str(x) for x in item["missing_items"]),
            member_digests=tuple(
                (str(p[0]), str(p[1]), str(p[2]))
                for p in item["member_digests"]
            ),
            ready=bool(item.get("ready", True)),
            transfer_complete=bool(item.get("transfer_complete", True)),
            visible=bool(item.get("visible", True)),
        )
        for item in raw_entries
    )
    formal_map = json.loads(str(row[11]))
    return ResultRevision(
        id=str(row[0]),
        owner_id=str(row[1]),
        parent_id=str(row[2]),
        submission_id=str(row[3]),
        business_attempt=int(row[4]),
        execution_id=str(row[5]),
        manifest_digest=str(row[6]),
        contract_version=int(row[7]),
        revision_number=int(row[8]),
        base_revision_id=str(row[9]) if row[9] is not None else None,
        mapping_digest=str(row[10]),
        formal=MappingProxyType(
            {str(k): str(v) for k, v in formal_map.items()}
        ),
        entries=entries,
        sealed_at=int(row[13]),
    )


def _resolve_effective_at(ctx: _ParentCtx, row: Sequence[Any]) -> int | None:
    if not table_exists(ctx.conn, "ge_late_delivery_deliveries"):
        return None
    eff_rows = ctx.conn.execute(
        "SELECT DISTINCT effective_at FROM ge_late_delivery_deliveries "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND target = ? AND child_id = ? "
        "AND group_id = ? AND revision_id = ? AND category = 'formal' "
        "AND original_delivery_closed = 0",
        (
            ctx.owner_id,
            ctx.parent_id,
            ctx.attempt,
            ctx.manifest_digest,
            str(row[5]),
            str(row[3]),
            str(row[4]),
            str(row[2]),
        ),
    ).fetchall()
    return int(eff_rows[0][0]) if len(eff_rows) == 1 else None


def _load_readbacks(
    ctx: _ParentCtx, revision_id: str | None
) -> tuple[TargetReadback, ...]:
    if revision_id is None or not table_exists(
        ctx.conn, "ge_result_readback_evidence"
    ):
        return ()
    rows = ctx.conn.execute(
        "SELECT business_attempt, manifest_digest, revision_id, child_id, "
        "group_id, target, delivery_index, saved, owner_readable, "
        "receipt_digest, recorded_at FROM ge_result_readback_evidence "
        "WHERE owner_id = ? AND parent_id = ? AND revision_id = ? "
        "AND recorded_at <= ? ORDER BY recorded_at, evidence_id",
        (ctx.owner_id, ctx.parent_id, revision_id, ctx.cutoff),
    ).fetchall()
    return tuple(
        TargetReadback(
            owner_id=ctx.owner_id,
            parent_id=ctx.parent_id,
            submission_id=ctx.submission_id,
            business_attempt=int(r[0]),
            manifest_digest=str(r[1]),
            revision_id=str(r[2]),
            child_id=str(r[3]),
            group_id=str(r[4]),
            target=str(r[5]),
            delivery_index=int(r[6]),
            saved=bool(r[7]),
            owner_readable=bool(r[8]),
            effective_at=_resolve_effective_at(ctx, r),
            recorded_at=int(r[10]),
            receipt_digest=str(r[9]),
        )
        for r in rows
    )


def _load_late_links(
    ctx: _ParentCtx, target: str
) -> tuple[LinkedLateDelivery, ...]:
    if not table_exists(ctx.conn, "ge_late_delivery_deliveries"):
        return ()
    rows = ctx.conn.execute(
        "SELECT group_id, revision_id, effective_at, target, debit_id "
        "FROM ge_late_delivery_deliveries "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND target = ? AND category = 'formal' "
        "AND original_delivery_closed = 1 AND effective_at <= ? "
        "ORDER BY effective_at, group_id",
        (
            ctx.owner_id,
            ctx.parent_id,
            ctx.attempt,
            ctx.manifest_digest,
            target,
            ctx.cutoff,
        ),
    ).fetchall()
    return tuple(
        LinkedLateDelivery(
            delivery_id=str(r[4] or f"{r[0]}@{r[2]}"),
            group_id=str(r[0]),
            revision_id=str(r[1]),
            delivered_at=int(r[2]),
            proven_non_effective_before_link=False,
            target=str(r[3]),
        )
        for r in rows
    )


def _load_supplementals(
    ctx: _ParentCtx, revision_id: str | None
) -> tuple[str, ...]:
    if revision_id is None or not table_exists(
        ctx.conn, "ge_result_revision_supplementals"
    ):
        return ()
    rows = ctx.conn.execute(
        "SELECT group_id FROM ge_result_revision_supplementals "
        "WHERE owner_id = ? AND parent_id = ? AND revision_id = ? "
        "AND attached_at <= ? ORDER BY group_id",
        (ctx.owner_id, ctx.parent_id, revision_id, ctx.cutoff),
    ).fetchall()
    return tuple(str(r[0]) for r in rows)


def _load_pub_state(
    ctx: _ParentCtx,
) -> tuple[str | None, str | None, str | None, int | None, str | None]:
    if not table_exists(ctx.conn, "ge_parent_publications"):
        return (None, None, None, None, None)
    row = ctx.conn.execute(
        "SELECT terminal_status, cancel_state, bound_revision_id, settled_at, "
        "failure_reason FROM ge_parent_publications "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? LIMIT 1",
        (ctx.owner_id, ctx.parent_id, ctx.attempt, ctx.manifest_digest),
    ).fetchone()
    if row is None:
        return (None, None, None, None, None)
    settled_at = int(row[3]) if row[3] is not None else None
    if settled_at is not None and settled_at > ctx.cutoff:
        return (None, None, None, None, None)
    term = str(row[0]) if row[0] is not None else None
    cancel = str(row[1]) if row[1] is not None else None
    bound_rev = str(row[2]) if row[2] is not None else None
    reason = str(row[4]) if row[4] is not None else None
    return (term, cancel, bound_rev, settled_at, reason)


def _facts_from_parent_row(
    conn: sqlite3.Connection,
    p_row: Sequence[Any],
    target: str,
    cutoff: int,
    batch_id: str,
) -> DeliveryFacts:
    ctx = _ParentCtx(
        conn=conn,
        owner_id=str(p_row[1]),
        parent_id=str(p_row[0]),
        submission_id=str(p_row[2]),
        attempt=int(p_row[3]),
        manifest_digest=str(p_row[7] or ""),
        cutoff=cutoff,
    )
    pub = _load_pub_state(ctx)
    rev = _load_revision(ctx, pub[2])
    rev_id = rev.id if rev is not None else pub[2]
    readbacks = _load_readbacks(ctx, rev_id)
    is_failed = pub[0] == "failed"
    is_cancelled = pub[0] == "cancelled" or pub[1] == "confirmed"
    return DeliveryFacts(
        owner_id=ctx.owner_id,
        parent_id=ctx.parent_id,
        submission_id=ctx.submission_id,
        business_attempt=ctx.attempt,
        manifest_digest=ctx.manifest_digest,
        target=target,
        accepted=True,
        manifest_locked=bool(p_row[4]),
        required_items=_decode_str_tuple(p_row[5]),
        optional_items=_decode_str_tuple(p_row[6]),
        revision=rev,
        readbacks=readbacks,
        supplemental_group_ids=_load_supplementals(ctx, rev_id),
        linked_late_deliveries=_load_late_links(ctx, target),
        execution_status=pub[0] or "running",
        cancel_confirmed=is_cancelled,
        cancel_confirmed_at=pub[3] if is_cancelled else None,
        conflicting_terminals=pub[1] == "conflict",
        original_delivery_closed=is_failed or is_cancelled,
        closed_at=pub[3] if (is_failed or is_cancelled) else None,
        service_failure_terminated=is_failed,
        service_timeout_terminated=(
            is_failed and pub[4] == TERMINATION_CAUSE_TIMEOUT
        ),
        terminated_at=pub[3] if is_failed else None,
        termination_cause=(
            (pub[4] or TERMINATION_CAUSE_DELIVERY_FAILURE)
            if is_failed
            else None
        ),
        parent_deadline_utc=int(p_row[8]),
        late_delivery_cutoff_utc=int(p_row[8]) + int(p_row[9]),
        delivery_index=max(
            (rb.delivery_index for rb in readbacks if rb.delivery_index),
            default=None,
        ),
        target_ordering_unknown=pub[1] == "pending",
        frozen_batch_id=batch_id,
    )


def collect_genome_outcomes_from_conn(
    conn: sqlite3.Connection,
    *,
    cutoff: int,
    target: str = TARGET_WEB,
    batch_id: str = "cutoff-snapshot",
    party: str = "statistics",
) -> CutoffSnapshot:
    """Read authoritative ``ge_*`` tables into an immutable cutoff snapshot."""
    checked_cutoff = validate_cutoff(cutoff)
    checked_target = validate_target(target)
    if not table_exists(conn, "ge_parents"):
        return build_cutoff_snapshot(
            (), batch_id=batch_id, party=party, cutoff=checked_cutoff
        )
    parents = conn.execute(
        "SELECT parent_id, owner_id, submission_id, attempt_index, "
        "manifest_locked, required_deliverables_json, "
        "optional_deliverables_json, manifest_digest, deadline, "
        "late_delivery_window_seconds FROM ge_parents "
        "WHERE accepted_at <= ? ORDER BY accepted_at, submission_id",
        (checked_cutoff,),
    ).fetchall()
    facts_list = [
        _facts_from_parent_row(
            conn, p_row, checked_target, checked_cutoff, batch_id
        )
        for p_row in parents
    ]
    return build_cutoff_snapshot(
        facts_list, batch_id=batch_id, party=party, cutoff=checked_cutoff
    )


def export_genome_outcomes_jsonl(snapshot: CutoffSnapshot) -> str:
    """Serialize an immutable cutoff snapshot as deterministic JSONL."""
    return "".join(
        json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n"
        for row in snapshot_to_dicts(snapshot)
    )

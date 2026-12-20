# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal C5 pack-vs-witness reconciliation and ledger correlation."""

from __future__ import annotations

import os
import sqlite3
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple
from urllib.parse import quote

from mcp_server_phytomni.contracts.bot_run_config import Pack, Row, freeze_row
from mcp_server_phytomni.runtime.call_ledger import CallLedgerEntry

from ._witness_ops import (
    CALL_CATEGORIES,
    DISPATCH_CONFIRMATIONS,
    DISPATCH_OUTCOMES,
    SETTLEMENT_STATES,
    is_unknown_send,
    validate_stream_dir_rows,
)
from .materials import PRODUCTION_DB_FILENAMES, validate_local_root
from .recording import (
    fail,
    is_sequence,
    require_bool,
    require_int,
    require_token,
)

_LEDGER_SELECT: Final[str] = (
    "SELECT id, request_id, web_request_id, execution_id, run_id, span_id, "
    "work_unit_id, call_id, attempt, caller, cache_state, requested_model, "
    "reported_model, route_mode, outcome, error_code, started_at, ended_at, "
    "duration_ms FROM call_ledger_entries"
)


class CellVerification(NamedTuple):
    """Per-cell reconciliation result against the independent witness."""

    cell_id: str
    zero_call: bool
    verified: bool
    budget: Literal["verified", "unverified"]
    missing_streams: tuple[str, ...]
    missing_dispatches: tuple[str, ...]
    unknown_dispatches: tuple[str, ...]
    reasons: tuple[str, ...]


class WitnessReconciliation(NamedTuple):
    """Batch-level reconciliation of a sealed C5 pack vs witness proof."""

    witness_ref: str
    witness_manifest_sha256: str
    missing_streams: tuple[str, ...]
    extra_streams: tuple[str, ...]
    watermark_mismatches: tuple[str, ...]
    missing_dispatches: tuple[str, ...]
    unexpected_dispatches: tuple[str, ...]
    unknown_dispatches: tuple[str, ...]
    budget: Literal["verified", "unverified"]
    verified: bool
    reasons: tuple[str, ...]
    cells: Mapping[str, CellVerification]


class _DispatchFacts(NamedTuple):
    """Comparable 7-field dispatch identity and outcome summary."""

    cell_id: str
    call_id: str
    attempt_no: int
    call_category: str
    counts_against_tool_budget: bool
    dispatch_confirmation: str
    outcome: str


class _ParsedCellAttestation(NamedTuple):
    """Strictly typed per-cell attestation flags and reason codes."""

    verified: bool
    zero_call: bool
    reasons: tuple[str, ...]


class _ReconcileIndex(NamedTuple):
    """Pre-indexed stream, dispatch, and attestation lookup tables."""

    binding_reasons: tuple[str, ...]
    w_streams: dict[str, tuple[str, str, int]]
    p_streams: dict[str, tuple[str, str, int]]
    w_by_cell: dict[str, set[str]]
    p_by_cell: dict[str, set[str]]
    unk_by_cell: dict[str, set[str]]
    att_by_cell: dict[str, _ParsedCellAttestation]
    field_reasons_by_cell: dict[str, set[str]]


def _parse_dispatch_facts(
    row: Mapping[str, Any], err_path: str
) -> tuple[str, _DispatchFacts]:
    did = require_token(
        row.get("dispatch_id"), "id", f"{err_path}.dispatch_id"
    )
    cid = require_token(row.get("cell_id"), "id", f"{err_path}.cell_id")
    call_id = require_token(row.get("call_id"), "id", f"{err_path}.call_id")
    att_no = require_int(
        row.get("attempt_no"), f"{err_path}.attempt_no", minimum=1
    )
    cat = row.get("call_category")
    if not isinstance(cat, str) or cat not in CALL_CATEGORIES:
        fail("invalid_value", f"{err_path}.call_category")
    counts = require_bool(
        row.get("counts_against_tool_budget"),
        f"{err_path}.counts_against_tool_budget",
    )
    conf = row.get("dispatch_confirmation")
    if not isinstance(conf, str) or conf not in DISPATCH_CONFIRMATIONS:
        fail("invalid_value", f"{err_path}.dispatch_confirmation")
    outcome = row.get("outcome")
    if not isinstance(outcome, str) or outcome not in DISPATCH_OUTCOMES:
        fail("invalid_value", f"{err_path}.outcome")
    return did, _DispatchFacts(
        cell_id=cid,
        call_id=call_id,
        attempt_no=att_no,
        call_category=cat,
        counts_against_tool_budget=counts,
        dispatch_confirmation=conf,
        outcome=outcome,
    )


def _index_witness_sends(
    witness_receipt: Mapping[str, Any],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, _DispatchFacts],
    set[str],
]:
    by_cell: dict[str, set[str]] = {}
    unk_by_cell: dict[str, set[str]] = {}
    records: dict[str, _DispatchFacts] = {}
    sends_obs: set[str] = set()
    raw_sends = witness_receipt.get("sends", ())
    if not is_sequence(raw_sends):
        fail("invalid_type", "witness.sends")
    for idx, row in enumerate(raw_sends):
        row_path = f"witness.sends[{idx}]"
        if not isinstance(row, Mapping):
            fail("invalid_type", row_path)
        did, facts = _parse_dispatch_facts(row, row_path)
        if did in records:
            fail("duplicate_key", f"{row_path}.dispatch_id")
        settle = row.get("settlement_state")
        if not isinstance(settle, str) or settle not in SETTLEMENT_STATES:
            fail("invalid_value", f"{row_path}.settlement_state")
        records[did] = facts
        if facts.dispatch_confirmation != "proved_unsent":
            sends_obs.add(did)
            by_cell.setdefault(facts.cell_id, set()).add(did)
        if is_unknown_send(row):
            unk_by_cell.setdefault(facts.cell_id, set()).add(did)
    return by_cell, unk_by_cell, records, sends_obs


def _index_pack_attempts(
    pack: Pack,
) -> tuple[set[str], dict[str, set[str]], dict[str, _DispatchFacts]]:
    p_obs_all: set[str] = set()
    p_by_cell: dict[str, set[str]] = {}
    records: dict[str, _DispatchFacts] = {}
    for idx, att in enumerate(pack.attempts):
        row_path = f"pack.attempts[{idx}]"
        if not isinstance(att, Mapping):
            fail("invalid_type", row_path)
        did, facts = _parse_dispatch_facts(att, row_path)
        if did in records:
            fail("duplicate_key", f"{row_path}.dispatch_id")
        records[did] = facts
        if facts.dispatch_confirmation != "proved_unsent":
            p_obs_all.add(did)
            p_by_cell.setdefault(facts.cell_id, set()).add(did)
    return p_obs_all, p_by_cell, records


def _compare_matched_dispatches(
    w_records: Mapping[str, _DispatchFacts],
    p_records: Mapping[str, _DispatchFacts],
) -> dict[str, set[str]]:
    by_cell: dict[str, set[str]] = {}
    for did in sorted(set(w_records) & set(p_records)):
        w_row = w_records[did]
        p_row = p_records[did]
        if (
            w_row.cell_id,
            w_row.call_id,
            w_row.attempt_no,
            w_row.call_category,
            w_row.counts_against_tool_budget,
        ) != (
            p_row.cell_id,
            p_row.call_id,
            p_row.attempt_no,
            p_row.call_category,
            p_row.counts_against_tool_budget,
        ):
            by_cell.setdefault(w_row.cell_id, set()).add("dispatch_mismatch")
            by_cell.setdefault(p_row.cell_id, set()).add("dispatch_mismatch")
        if (w_row.dispatch_confirmation, w_row.outcome) != (
            p_row.dispatch_confirmation,
            p_row.outcome,
        ):
            by_cell.setdefault(w_row.cell_id, set()).add("settlement_conflict")
            by_cell.setdefault(p_row.cell_id, set()).add("settlement_conflict")
    return by_cell


def _check_pack_binding(
    manifest: Mapping[str, Any],
    witness_receipt: Mapping[str, Any],
    expected_witness_sha256: str | None,
) -> tuple[str, str, tuple[str, ...]]:
    w_ref = require_token(
        witness_receipt.get("witness_ref"), "id", "witness.witness_ref"
    )
    w_sha = require_token(
        witness_receipt.get("witness_manifest_sha256"),
        "sha256",
        "witness.witness_manifest_sha256",
    )
    reasons: list[str] = []
    if manifest.get("witness_ref") != w_ref:
        reasons.append("witness_ref_mismatch")
    if manifest.get("witness_manifest_sha256") != w_sha or (
        expected_witness_sha256 is not None
        and w_sha != expected_witness_sha256
    ):
        reasons.append("witness_digest_mismatch")
    if manifest.get("experiment_id") != witness_receipt.get("experiment_id"):
        reasons.append("experiment_mismatch")
    if manifest.get("batch_id") != witness_receipt.get("batch_id"):
        reasons.append("batch_mismatch")
    return w_ref, w_sha, tuple(sorted(set(reasons)))


def _reconcile_one_cell(
    cell_id: str, idx: _ReconcileIndex
) -> CellVerification:
    w_sids = {s for s, m in idx.w_streams.items() if m[0] == cell_id}
    p_sids = {s for s, m in idx.p_streams.items() if m[0] == cell_id}
    miss_s = tuple(sorted(w_sids - p_sids))
    wm_bad = any(
        idx.w_streams[s] != idx.p_streams[s] for s in (w_sids & p_sids)
    )
    w_disp = idx.w_by_cell.get(cell_id, set())
    p_disp = idx.p_by_cell.get(cell_id, set())
    miss_d = tuple(sorted(w_disp - p_disp))
    unk_d = tuple(sorted(idx.unk_by_cell.get(cell_id, set())))
    att = idx.att_by_cell.get(cell_id)
    reasons = list(idx.binding_reasons)
    reasons.extend(idx.field_reasons_by_cell.get(cell_id, ()))
    reasons.extend(
        ("missing_cell_attestation",) if att is None else att.reasons
    )
    reasons.extend(
        code
        for hit, code in (
            (bool(miss_s), "missing_stream"),
            (bool(p_sids - w_sids), "unexpected_stream"),
            (wm_bad, "stream_watermark_mismatch"),
            (bool(miss_d), "missing_dispatch"),
            (bool(p_disp - w_disp), "unexpected_dispatch"),
            (bool(unk_d), "unknown_dispatch_outcome"),
        )
        if hit
    )
    dedup = tuple(sorted(set(reasons)))
    verified = not dedup and att is not None and att.verified
    return CellVerification(
        cell_id=cell_id,
        zero_call=verified and att is not None and att.zero_call,
        verified=verified,
        budget="verified" if verified else "unverified",
        missing_streams=miss_s,
        missing_dispatches=miss_d,
        unknown_dispatches=unk_d,
        reasons=dedup,
    )


def _collect_batch_reasons(
    bind_reasons: tuple[str, ...],
    diffs: tuple[tuple[str, ...], ...],
    cells: Mapping[str, CellVerification],
) -> tuple[str, ...]:
    names = (
        "missing_streams",
        "extra_streams",
        "stream_watermark_mismatch",
        "missing_dispatches",
        "unexpected_dispatches",
        "unknown_dispatches",
    )
    reasons = list(bind_reasons)
    for name, items in zip(names, diffs, strict=True):
        if items:
            reasons.append(name)
    for cv in cells.values():
        if not cv.verified:
            reasons.extend(cv.reasons)
    return tuple(sorted(set(reasons)))


def _parse_observed_ids(raw_obs: Any) -> set[str]:
    if not is_sequence(raw_obs):
        fail("invalid_type", "witness.observed_dispatches")
    out: set[str] = set()
    for idx, item in enumerate(raw_obs):
        did = require_token(item, "id", f"witness.observed_dispatches[{idx}]")
        if did in out:
            fail("duplicate_key", f"witness.observed_dispatches[{idx}]")
        out.add(did)
    return out


def _index_cell_attestations(
    raw_atts: Any,
) -> dict[str, _ParsedCellAttestation]:
    if not is_sequence(raw_atts):
        fail("invalid_type", "witness.cell_attestations")
    out: dict[str, _ParsedCellAttestation] = {}
    for idx, item in enumerate(raw_atts):
        p = f"witness.cell_attestations[{idx}]"
        if not isinstance(item, Mapping):
            fail("invalid_type", p)
        cid = require_token(item.get("cell_id"), "id", f"{p}.cell_id")
        if cid in out:
            fail("duplicate_key", f"{p}.cell_id")
        verified = require_bool(item.get("verified"), f"{p}.verified")
        zero_call = require_bool(item.get("zero_call"), f"{p}.zero_call")
        raw_reasons = item.get("reasons", ())
        if not is_sequence(raw_reasons):
            fail("invalid_type", f"{p}.reasons")
        parsed_reasons: list[str] = []
        for r_idx, code in enumerate(raw_reasons):
            if not isinstance(code, str):
                fail("invalid_type", f"{p}.reasons[{r_idx}]")
            parsed_reasons.append(code)
        out[cid] = _ParsedCellAttestation(
            verified=verified,
            zero_call=zero_call,
            reasons=tuple(parsed_reasons),
        )
    return out


def _build_reconcile_index(
    pack: Pack,
    witness_receipt: Mapping[str, Any],
    bind_reasons: tuple[str, ...],
) -> tuple[_ReconcileIndex, set[str], set[str]]:
    w_obs = _parse_observed_ids(witness_receipt.get("observed_dispatches", ()))
    p_obs, p_by_cell, p_records = _index_pack_attempts(pack)
    w_by_cell, unk_by_cell, w_records, sends_obs = _index_witness_sends(
        witness_receipt
    )
    extra_bind = (
        (*bind_reasons, "witness_sends_mismatch")
        if w_obs != sends_obs
        else bind_reasons
    )
    idx = _ReconcileIndex(
        tuple(sorted(set(extra_bind))),
        validate_stream_dir_rows(
            witness_receipt.get("stream_directory", ()),
            "witness.stream_directory",
        ),
        validate_stream_dir_rows(
            pack.manifest.get("stream_watermarks", ()),
            "manifest.stream_watermarks",
        ),
        w_by_cell,
        p_by_cell,
        unk_by_cell,
        _index_cell_attestations(witness_receipt.get("cell_attestations", ())),
        _compare_matched_dispatches(w_records, p_records),
    )
    return idx, w_obs, p_obs


def reconcile_pack_with_witness(
    pack: Pack,
    witness_receipt: Row,
    *,
    expected_witness_sha256: str | None = None,
) -> WitnessReconciliation:
    """Reconcile a sealed C5 ``Pack`` against an independent witness proof."""
    if not isinstance(pack, Pack):
        fail("invalid_type", "pack")
    if not isinstance(witness_receipt, Mapping):
        fail("invalid_type", "witness")
    if expected_witness_sha256 is not None:
        require_token(
            expected_witness_sha256, "sha256", "witness.expected_sha256"
        )
    w_ref, w_sha, bind_reasons = _check_pack_binding(
        pack.manifest, witness_receipt, expected_witness_sha256
    )
    idx, w_obs, p_obs = _build_reconcile_index(
        pack, witness_receipt, bind_reasons
    )
    all_cells = sorted(
        {str(sc["cell_id"]) for sc in pack.scenarios}
        | set(idx.att_by_cell)
        | {m[0] for m in idx.w_streams.values()}
        | {m[0] for m in idx.p_streams.values()}
        | set(idx.field_reasons_by_cell)
    )
    cells = {cid: _reconcile_one_cell(cid, idx) for cid in all_cells}
    diffs = (
        tuple(sorted(set(idx.w_streams) - set(idx.p_streams))),
        tuple(sorted(set(idx.p_streams) - set(idx.w_streams))),
        tuple(
            sorted(
                s
                for s in (set(idx.w_streams) & set(idx.p_streams))
                if idx.w_streams[s] != idx.p_streams[s]
            )
        ),
        tuple(sorted(w_obs - p_obs)),
        tuple(sorted(p_obs - w_obs)),
        tuple(sorted(d for ds in idx.unk_by_cell.values() for d in ds)),
    )
    reasons = _collect_batch_reasons(idx.binding_reasons, diffs, cells)
    verified = not reasons and all(cv.verified for cv in cells.values())
    return WitnessReconciliation(
        witness_ref=w_ref,
        witness_manifest_sha256=w_sha,
        missing_streams=diffs[0],
        extra_streams=diffs[1],
        watermark_mismatches=diffs[2],
        missing_dispatches=diffs[3],
        unexpected_dispatches=diffs[4],
        unknown_dispatches=diffs[5],
        budget="verified" if verified else "unverified",
        verified=verified,
        reasons=reasons,
        cells=MappingProxyType(cells),
    )


def _validate_ledger_db_path(db_path: str | Path) -> Path:
    if isinstance(db_path, str):
        if not db_path.strip() or "\x00" in db_path:
            fail("invalid_path", "call_ledger.db_path")
        raw_path = Path(db_path)
    elif isinstance(db_path, Path):
        if "\x00" in str(db_path):
            fail("invalid_path", "call_ledger.db_path")
        raw_path = db_path
    else:
        fail("invalid_type", "call_ledger.db_path")
    safe_path = validate_local_root(
        raw_path,
        err_path="call_ledger.db_path",
        reject_existing_prod_dbs=False,
    )
    if safe_path.name in PRODUCTION_DB_FILENAMES:
        fail("production_path_forbidden", "call_ledger.db_path")
    try:
        st = os.lstat(safe_path)
    except FileNotFoundError:
        fail("missing_call_ledger", "call_ledger.db_path")
    except OSError:
        fail("call_ledger_read_failed", "call_ledger.db_path")
    if stat.S_ISLNK(st.st_mode):
        fail("symlink_forbidden", "call_ledger.db_path")
    if not stat.S_ISREG(st.st_mode):
        fail("invalid_path", "call_ledger.db_path")
    return safe_path


def _query_call_ledger_readonly(
    safe_path: Path, run_id: str | None, limit: int
) -> tuple[tuple[CallLedgerEntry, ...], bool]:
    """Query ``call_ledger_entries`` read-only without WAL side effects."""
    wal_sibling = safe_path.with_name(f"{safe_path.name}-wal")
    try:
        os.lstat(wal_sibling)
        has_wal = True
    except FileNotFoundError:
        has_wal = False
    except OSError:
        has_wal = True
    uri = (
        f"file:{quote(str(safe_path))}?mode=ro"
        if has_wal
        else f"file:{quote(str(safe_path))}?mode=ro&immutable=1"
    )
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        table = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='call_ledger_entries'"
        ).fetchone()
        if table is None:
            fail("call_ledger_read_failed", "call_ledger.db_path")
        if run_id is not None:
            rows = conn.execute(
                f"{_LEDGER_SELECT} WHERE run_id = ? ORDER BY id ASC LIMIT ?",
                (run_id, limit + 1),
            ).fetchall()
        else:
            rows = conn.execute(
                f"{_LEDGER_SELECT} ORDER BY id ASC LIMIT ?",
                (limit + 1,),
            ).fetchall()
    except (sqlite3.Error, OSError):
        fail("call_ledger_read_failed", "call_ledger.db_path")
    finally:
        if conn is not None:
            conn.close()
    truncated = len(rows) > limit
    bounded = rows[:limit]
    return tuple(CallLedgerEntry(*row) for row in bounded), truncated


def _load_ledger_rows(
    db_path: str | Path | None,
    entries: Sequence[CallLedgerEntry] | None,
    run_id: str | None,
    limit: int,
) -> tuple[tuple[CallLedgerEntry, ...], bool]:
    if entries is not None:
        if not is_sequence(entries):
            fail("invalid_type", "call_ledger.entries")
        parsed: list[CallLedgerEntry] = []
        for idx, item in enumerate(entries):
            if not isinstance(item, CallLedgerEntry):
                fail("invalid_type", f"call_ledger.entries[{idx}]")
            parsed.append(item)
        return tuple(parsed), False
    if db_path is None:
        return (), False
    if run_id is not None:
        require_token(run_id, "id", "call_ledger.run_id")
    safe_path = _validate_ledger_db_path(db_path)
    return _query_call_ledger_readonly(safe_path, run_id, limit)


def _parse_ledger_send_row(
    row: Any, row_path: str
) -> tuple[str, str, tuple[str, int], str]:
    if not isinstance(row, Mapping):
        fail("invalid_type", row_path)
    conf = row.get("dispatch_confirmation")
    if not isinstance(conf, str) or conf not in DISPATCH_CONFIRMATIONS:
        fail("invalid_value", f"{row_path}.dispatch_confirmation")
    did = require_token(
        row.get("dispatch_id"), "id", f"{row_path}.dispatch_id"
    )
    cid = require_token(row.get("call_id"), "id", f"{row_path}.call_id")
    att_no = require_int(
        row.get("attempt_no"), f"{row_path}.attempt_no", minimum=1
    )
    outcome = row.get("outcome")
    if not isinstance(outcome, str) or outcome not in DISPATCH_OUTCOMES:
        fail("invalid_value", f"{row_path}.outcome")
    return conf, did, (cid, att_no), outcome


def _match_sends_to_ledger(
    sends_raw: Sequence[Any],
    by_key: Mapping[tuple[str, int], list[CallLedgerEntry]],
) -> tuple[int, list[str], list[str], list[str], set[tuple[str, int]]]:
    matched: list[str] = []
    missing: list[str] = []
    mismatches: list[str] = []
    seen: set[tuple[str, int]] = set()
    observed = 0
    for idx, row in enumerate(sends_raw):
        conf, did, key, outcome = _parse_ledger_send_row(
            row, f"witness.sends[{idx}]"
        )
        if conf == "proved_unsent":
            continue
        observed += 1
        hits = by_key.get(key)
        if not hits:
            missing.append(did)
            continue
        seen.add(key)
        matched.append(did)
        if all(hit.outcome != outcome for hit in hits):
            mismatches.append(did)
    return observed, matched, missing, mismatches, seen


def correlate_call_ledger(
    witness_receipt: Row,
    *,
    db_path: str | Path | None = None,
    entries: Sequence[CallLedgerEntry] | None = None,
    run_id: str | None = None,
    limit: int = 10_000,
) -> Row:
    """Read-only correlation against best-effort ``runtime.call_ledger``.

    Best-effort call ledger rows are strictly diagnostic and never
    authoritative: gaps or mismatches never overwrite or certify witness state.
    """
    if not isinstance(witness_receipt, Mapping):
        fail("invalid_type", "witness")
    w_ref = require_token(
        witness_receipt.get("witness_ref"), "id", "witness.witness_ref"
    )
    sends_raw = witness_receipt.get("sends", ())
    if not is_sequence(sends_raw):
        fail("invalid_type", "witness.sends")
    ledger_rows, truncated = _load_ledger_rows(
        db_path,
        entries,
        run_id,
        require_int(limit, "call_ledger.limit", minimum=1),
    )
    by_key: dict[tuple[str, int], list[CallLedgerEntry]] = {}
    for entry in ledger_rows:
        by_key.setdefault((entry.call_id, entry.attempt), []).append(entry)
    stats = _match_sends_to_ledger(sends_raw, by_key)
    return freeze_row(
        {
            "authoritative": False,
            "can_attest_completeness": False,
            "witness_ref": w_ref,
            "witness_dispatch_count": stats[0],
            "ledger_entry_count": len(ledger_rows),
            "truncated": truncated,
            "matched_dispatches": tuple(sorted(stats[1])),
            "missing_from_ledger": tuple(sorted(stats[2])),
            "ledger_only_calls": tuple(
                sorted(
                    {
                        entry.call_id
                        for entry in ledger_rows
                        if (entry.call_id, entry.attempt) not in stats[4]
                    }
                )
            ),
            "outcome_mismatches": tuple(sorted(stats[3])),
        }
    )

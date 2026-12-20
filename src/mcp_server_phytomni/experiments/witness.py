# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Independent C5 sending-boundary witness custodian and reconciliation.

Maintains an independent outbound dispatch witness completely separate from
C5 batch sealing (``export.py``). Enforces frozen metering boundaries, tool
categories, stream pre-registration, per-cell zero-call attestations, and
exclusive non-symlink delivery directly to Manuscript; exporters hold only
a read-only ``(witness_ref, witness_manifest_sha256)`` reference.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple, Protocol, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    Rows,
    freeze_row,
)

from ._witness_io import load_witness_directory, write_witness_directory
from ._witness_ops import (
    CALL_CATEGORIES,
    DISPATCH_CONFIRMATIONS,
    DISPATCH_OUTCOMES,
    EXECUTOR_REPOS,
    METERING_BOUNDARIES,
    NON_TOOL_CATEGORIES,
    SETTLEMENT_STATES,
    TOOL_CATEGORIES,
    WITNESS_FILENAMES,
    ZERO_CALL_CLOSE_CONDITIONS,
    ParsedStream,
    derive_cell_attestation,
    parse_cutoff,
    parse_direct_dispatch,
    parse_send_intent,
    parse_send_outcome,
    parse_stream_key,
    thaw_rows,
)
from ._witness_reconcile import (
    CellVerification,
    WitnessReconciliation,
    correlate_call_ledger,
    reconcile_pack_with_witness,
)
from .materials import MountChecker
from .recording import (
    encode_canonical_json,
    fail,
    is_collection,
    is_sequence,
    opt_token,
    require_token,
    validate_option_keys,
    word_set,
)

__all__ = [
    "CALL_CATEGORIES",
    "DISPATCH_CONFIRMATIONS",
    "DISPATCH_OUTCOMES",
    "METERING_BOUNDARIES",
    "NON_TOOL_CATEGORIES",
    "SETTLEMENT_STATES",
    "TOOL_CATEGORIES",
    "WITNESS_FILENAMES",
    "ZERO_CALL_CLOSE_CONDITIONS",
    "CellVerification",
    "InMemoryWitnessCustodian",
    "WitnessCustodian",
    "WitnessObserver",
    "WitnessOptions",
    "WitnessReconciliation",
    "correlate_call_ledger",
    "extract_exporter_reference",
    "load_witness_directory",
    "reconcile_pack_with_witness",
]

_WITNESS_OPT_KEYS: Final[frozenset[str]] = word_set(
    "executor_repo custodian_id custodian_kind initial_streams "
    "assigned_cell_ids witness_dir mount_checker"
)
_FINALIZED_STATES: Final[frozenset[str]] = word_set(
    "settled_consumed settled_released"
)
_OUTCOME_MUTABLE_FIELDS: Final[tuple[str, ...]] = (
    "dispatch_confirmation",
    "outcome",
    "settlement_state",
    "error_code",
    "response_digest",
    "usage",
    "call_ledger_ref",
    "settled_ts",
)
_VERIFY_STREAM_REQ: Final[frozenset[str]] = word_set(
    "experiment_id batch_id cell_id producer_id stream_id metering_boundary"
)


class WitnessOptions(TypedDict, total=False):
    """Optional configuration accepted by ``WitnessCustodian``."""

    executor_repo: str
    custodian_id: str
    custodian_kind: str
    initial_streams: Sequence[Row]
    assigned_cell_ids: Collection[str]
    witness_dir: Path | None
    mount_checker: MountChecker | None


class WitnessObserver(Protocol):
    """Two-phase sending-boundary observer protocol consumed by dispatch."""

    def verify_stream_registered(self, key: Row) -> Row:
        """Verify stream pre-registration and boundary binding prior to use."""
        ...

    def record_send_intent(self, intent: Row) -> Row:
        """Bind permit, generation, and unique attempt prior to wire send."""
        ...

    def record_send_outcome(self, outcome: Row) -> Row:
        """Record post-send outcome (failed, unknown, or settled)."""
        ...

    def mark_observer_fault(self, cell_id: str | None = None) -> None:
        """Mark an observer fault so affected cells can never verify."""
        ...


class _WitnessConfig(NamedTuple):
    """Immutable identity and static rules bound to one witness custodian."""

    experiment_id: str
    batch_id: str
    witness_ref: str
    executor_repo: str
    custodian_id: str
    custodian_kind: str
    assigned_cell_ids: frozenset[str]
    witness_dir: Path | None
    mount_checker: MountChecker | None


@dataclass(slots=True)
class _StreamEntry:
    """Mutable stream watermark entry owned by one cell and boundary."""

    meta: ParsedStream
    last_seq: int
    initial: bool


@dataclass(slots=True)
class _CustodyRecords:
    """Lock-protected stream and dispatch records."""

    streams: dict[str, _StreamEntry] = field(default_factory=dict)
    initial_streams: list[Row] = field(default_factory=list)
    dispatch_order: list[str] = field(default_factory=list)
    dispatches: dict[str, dict[str, Any]] = field(default_factory=dict)
    attempt_keys: dict[tuple[str, str, int], str] = field(default_factory=dict)


@dataclass(slots=True)
class _ClosureState:
    """Lock-protected fault flags and immutable closure outputs."""

    faulted_cells: set[str] = field(default_factory=set)
    partition_faulted: bool = False
    closed: bool = False
    receipt: Row | None = None
    exporter_ref: Row | None = None


class _ClosureInputs(NamedTuple):
    """Prepared closure tables passed to canonical artifact encoding."""

    cutoff_ts: str
    observation_id: str | None
    stream_details: list[Row]
    stream_directory: list[dict[str, Any]]
    ordered_sends: list[dict[str, Any]]
    cell_attestations: list[dict[str, Any]]
    pending_seqs: dict[str, int]
    pending_record_seqs: dict[str, int]


def extract_exporter_reference(receipt: Row) -> Row:
    """Strip a boundary receipt down to the read-only 2-key exporter ref.

    Exporters receive only ``witness_ref`` and ``witness_manifest_sha256`` and
    never hold custodian handles or witness-issuing capability.
    """
    if not isinstance(receipt, Mapping):
        fail("invalid_type", "receipt")
    w_ref = require_token(
        receipt.get("witness_ref"), "id", "receipt.witness_ref"
    )
    w_sha = require_token(
        receipt.get("witness_manifest_sha256"),
        "sha256",
        "receipt.witness_manifest_sha256",
    )
    return freeze_row(
        {
            "witness_ref": w_ref,
            "witness_manifest_sha256": w_sha,
        }
    )


def _parse_assigned_cells(raw: Any) -> frozenset[str]:
    if not is_collection(raw):
        fail("invalid_type", "witness.assigned_cell_ids")
    out: set[str] = set()
    for idx, cid in enumerate(raw):
        token = require_token(cid, "id", f"witness.assigned_cell_ids[{idx}]")
        if token in out:
            fail("duplicate_key", f"witness.assigned_cell_ids[{idx}]")
        out.add(token)
    return frozenset(out)


def _wrap_mount_checker(raw: Any) -> MountChecker | None:
    if raw is None:
        return None
    if not callable(raw):
        fail("invalid_type", "witness.mount_checker")

    def _check(path: Path) -> str:
        return str(raw(path))

    return _check


def _build_config(
    experiment_id: str,
    batch_id: str,
    witness_ref: str,
    options: Mapping[str, Any],
) -> _WitnessConfig:
    validate_option_keys(
        options,
        required=frozenset(),
        allowed=_WITNESS_OPT_KEYS,
        prefix="witness",
    )
    exec_repo = options.get("executor_repo", "bot")
    if not isinstance(exec_repo, str) or exec_repo not in EXECUTOR_REPOS:
        fail("invalid_executor", "witness.executor_repo")
    w_dir = options.get("witness_dir")
    if w_dir is not None and not isinstance(w_dir, Path):
        fail("invalid_path", "witness.dir")
    return _WitnessConfig(
        experiment_id=require_token(
            experiment_id, "id", "witness.experiment_id"
        ),
        batch_id=require_token(batch_id, "id", "witness.batch_id"),
        witness_ref=require_token(witness_ref, "id", "witness.witness_ref"),
        executor_repo=exec_repo,
        custodian_id=require_token(
            options.get("custodian_id", "witness-custodian-1"),
            "id",
            "witness.custodian_id",
        ),
        custodian_kind=require_token(
            options.get("custodian_kind", "independent_witness_custodian"),
            "id",
            "witness.custodian_kind",
        ),
        assigned_cell_ids=_parse_assigned_cells(
            options.get("assigned_cell_ids", ())
        ),
        witness_dir=w_dir,
        mount_checker=_wrap_mount_checker(options.get("mount_checker")),
    )


def _stream_detail_row(
    entry: _StreamEntry, *, seq_override: int | None = None
) -> Row:
    meta = entry.meta
    return freeze_row(
        {
            "experiment_id": meta.experiment_id,
            "batch_id": meta.batch_id,
            "cell_id": meta.cell_id,
            "producer_id": meta.producer_id,
            "stream_id": meta.stream_id,
            "metering_boundary": meta.metering_boundary,
            "last_seq": (
                entry.last_seq if seq_override is None else seq_override
            ),
            "initial": entry.initial,
        }
    )


def _encode_closure_artifacts(
    cfg: _WitnessConfig,
    initial_streams: Sequence[Row],
    data: _ClosureInputs,
) -> tuple[Row, dict[str, bytes]]:
    observed_dispatches = sorted(
        str(r["dispatch_id"])
        for r in data.ordered_sends
        if r["dispatch_confirmation"] != "proved_unsent"
    )
    zero_call_cells = [
        str(att["cell_id"])
        for att in data.cell_attestations
        if att["zero_call"] and att["verified"]
    ]
    streams_bytes = (
        encode_canonical_json(data.stream_directory, "witness.streams") + b"\n"
    )
    sends_bytes = b"".join(
        encode_canonical_json(row, "witness.sends") + b"\n"
        for row in data.ordered_sends
    )
    witness_manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": cfg.experiment_id,
        "batch_id": cfg.batch_id,
        "witness_ref": cfg.witness_ref,
        "observed_dispatches": observed_dispatches,
        "stream_directory": data.stream_directory,
    }
    witness_bytes = (
        encode_canonical_json(witness_manifest, "witness.manifest") + b"\n"
    )
    w_sha = hashlib.sha256(witness_bytes).hexdigest()
    attestations_doc = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": cfg.experiment_id,
        "batch_id": cfg.batch_id,
        "observation_id": data.observation_id,
        "executor_repo": cfg.executor_repo,
        "custodian_id": cfg.custodian_id,
        "custodian_kind": cfg.custodian_kind,
        "witness_ref": cfg.witness_ref,
        "cutoff_ts": data.cutoff_ts,
        "witness_manifest_sha256": w_sha,
        "streams_sha256": hashlib.sha256(streams_bytes).hexdigest(),
        "sends_sha256": hashlib.sha256(sends_bytes).hexdigest(),
        "metering_boundaries": sorted(METERING_BOUNDARIES),
        "tool_categories": sorted(TOOL_CATEGORIES),
        "zero_call_close_conditions": list(ZERO_CALL_CLOSE_CONDITIONS),
        "initial_streams": thaw_rows(tuple(initial_streams)),
        "stream_details": thaw_rows(tuple(data.stream_details)),
        "zero_call_cells": zero_call_cells,
        "cell_attestations": data.cell_attestations,
    }
    att_bytes = (
        encode_canonical_json(attestations_doc, "witness.attestations") + b"\n"
    )
    receipt = freeze_row(
        {
            **attestations_doc,
            "attestations_sha256": hashlib.sha256(att_bytes).hexdigest(),
            "stream_directory": data.stream_directory,
            "observed_dispatches": observed_dispatches,
            "sends": data.ordered_sends,
            "witness_manifest": witness_manifest,
            "exporter_reference": {
                "witness_ref": cfg.witness_ref,
                "witness_manifest_sha256": w_sha,
            },
        }
    )
    payloads = {
        "streams.json": streams_bytes,
        "sends.jsonl": sends_bytes,
        "witness.json": witness_bytes,
        "attestations.json": att_bytes,
    }
    return receipt, payloads


class WitnessCustodian:
    """Thread-safe independent sending-boundary witness custodian."""

    def __init__(
        self,
        *,
        experiment_id: str,
        batch_id: str,
        witness_ref: str,
        **options: Unpack[WitnessOptions],
    ) -> None:
        self._lock = threading.RLock()
        self._cfg = _build_config(
            experiment_id, batch_id, witness_ref, options
        )
        self._records = _CustodyRecords()
        self._closure = _ClosureState()
        raw_initial = options.get("initial_streams", ())
        if not is_sequence(raw_initial):
            fail("invalid_type", "witness.initial_streams")
        seen_initial: set[str] = set()
        for idx, item in enumerate(raw_initial):
            parsed = parse_stream_key(
                item, (self._cfg.experiment_id, self._cfg.batch_id)
            )
            if parsed.stream_id in seen_initial:
                fail("duplicate_key", f"witness.initial_streams[{idx}]")
            seen_initial.add(parsed.stream_id)
            entry = self._register_stream_locked(parsed, initial=True)
            self._records.initial_streams.append(_stream_detail_row(entry))

    @property
    def witness_ref(self) -> str:
        """Return the opaque reference identifier for this witness."""
        return self._cfg.witness_ref

    @property
    def custodian_id(self) -> str:
        """Return the custodian responsibility identifier."""
        return self._cfg.custodian_id

    @property
    def is_closed(self) -> bool:
        """Return True once ``close_boundary`` has permanently sealed state."""
        with self._lock:
            return self._closure.closed

    @property
    def dispatches(self) -> tuple[str, ...]:
        """Return observed non-unsent dispatch IDs in recording order."""
        with self._lock:
            return tuple(
                did
                for did in self._records.dispatch_order
                if self._records.dispatches[did]["dispatch_confirmation"]
                != "proved_unsent"
            )

    @property
    def dispatch_records(self) -> Rows:
        """Return immutable snapshots of all boundary send records."""
        with self._lock:
            return tuple(
                freeze_row(self._records.dispatches[did])
                for did in self._records.dispatch_order
            )

    @property
    def initial_streams(self) -> Rows:
        """Return frozen initial streams registered at custodian creation."""
        with self._lock:
            return tuple(self._records.initial_streams)

    @property
    def streams(self) -> Rows:
        """Return sorted v1-wire stream directory entries."""
        with self._lock:
            return tuple(
                freeze_row(
                    {
                        "cell_id": entry.meta.cell_id,
                        "producer_id": entry.meta.producer_id,
                        "stream_id": entry.meta.stream_id,
                        "last_seq": entry.last_seq,
                    }
                )
                for entry in self._sorted_stream_entries()
            )

    @property
    def stream_details(self) -> Rows:
        """Return sorted detailed stream entries including boundaries."""
        with self._lock:
            return tuple(
                _stream_detail_row(entry)
                for entry in self._sorted_stream_entries()
            )

    def _sorted_stream_entries(self) -> list[_StreamEntry]:
        return sorted(
            self._records.streams.values(),
            key=lambda e: (
                e.meta.cell_id,
                e.meta.producer_id,
                e.meta.stream_id,
            ),
        )

    def _require_open_locked(self) -> None:
        if self._closure.closed:
            fail("witness_closed", "witness.state")

    def _register_stream_locked(
        self, parsed: ParsedStream, *, initial: bool
    ) -> _StreamEntry:
        self._require_open_locked()
        if (
            self._cfg.assigned_cell_ids
            and parsed.cell_id not in self._cfg.assigned_cell_ids
        ):
            fail("foreign_cell", "stream.cell_id")
        existing = self._records.streams.get(parsed.stream_id)
        if existing is not None:
            if existing.meta.cell_id != parsed.cell_id:
                fail("cross_cell_stream", "stream.stream_id")
            if existing.meta.producer_id != parsed.producer_id:
                fail("duplicate_stream_conflict", "stream.producer_id")
            if existing.meta.metering_boundary != parsed.metering_boundary:
                fail("duplicate_stream_conflict", "stream.metering_boundary")
            if parsed.last_seq < existing.last_seq:
                fail("watermark_regression", "stream.last_seq")
            existing.last_seq = parsed.last_seq
            return existing
        entry = _StreamEntry(
            meta=parsed, last_seq=parsed.last_seq, initial=initial
        )
        self._records.streams[parsed.stream_id] = entry
        return entry

    def register_stream(self, stream: Row) -> None:
        """Register one cell-scoped stream prior to any dispatch on it."""
        parsed = parse_stream_key(
            stream, (self._cfg.experiment_id, self._cfg.batch_id)
        )
        with self._lock:
            self._register_stream_locked(parsed, initial=False)

    def _check_stream_bound_locked(
        self,
        binding: tuple[str, str, str, str],
        err_path: str,
    ) -> _StreamEntry:
        cell_id, producer_id, stream_id, metering_boundary = binding
        entry = self._records.streams.get(stream_id)
        if entry is None:
            fail("unregistered_stream", err_path)
        if entry.meta.cell_id != cell_id:
            fail("cross_cell_stream", err_path)
        if (
            entry.meta.producer_id != producer_id
            or entry.meta.metering_boundary != metering_boundary
        ):
            fail("stream_binding_mismatch", err_path)
        return entry

    def verify_stream_registered(self, key: Row) -> Row:
        """Verify stream pre-registration and boundary binding prior to use."""
        if not isinstance(key, Mapping):
            fail("invalid_type", "attempt")
        validate_option_keys(
            key,
            required=_VERIFY_STREAM_REQ,
            allowed=_VERIFY_STREAM_REQ,
            prefix="attempt",
        )
        exp_id = require_token(
            key["experiment_id"], "id", "attempt.experiment_id"
        )
        batch_id = require_token(key["batch_id"], "id", "attempt.batch_id")
        if exp_id != self._cfg.experiment_id:
            fail("parent_mismatch", "attempt.experiment_id")
        if batch_id != self._cfg.batch_id:
            fail("parent_mismatch", "attempt.batch_id")
        boundary = key["metering_boundary"]
        if (
            not isinstance(boundary, str)
            or boundary not in METERING_BOUNDARIES
        ):
            fail("invalid_metering_boundary", "attempt.metering_boundary")
        binding = (
            require_token(key["cell_id"], "id", "attempt.cell_id"),
            require_token(key["producer_id"], "id", "attempt.producer_id"),
            require_token(key["stream_id"], "id", "attempt.stream_id"),
            boundary,
        )
        with self._lock:
            self._require_open_locked()
            entry = self._check_stream_bound_locked(
                binding, "attempt.stream_id"
            )
            return _stream_detail_row(entry)

    def _insert_dispatch_locked(self, record: dict[str, Any]) -> Row:
        self._require_open_locked()
        binding = (
            str(record["cell_id"]),
            str(record["producer_id"]),
            str(record["stream_id"]),
            str(record["metering_boundary"]),
        )
        entry = self._check_stream_bound_locked(binding, "dispatch.stream_id")
        did = str(record["dispatch_id"])
        if did in self._records.dispatches:
            fail("duplicate_dispatch_id", "dispatch.dispatch_id")
        att_key = (
            str(record["cell_id"]),
            str(record["call_id"]),
            int(record["attempt_no"]),
        )
        if att_key in self._records.attempt_keys:
            fail("duplicate_attempt", "dispatch.attempt_no")
        conf = str(record["dispatch_confirmation"])
        if conf in ("proved_unsent", "reserved_unconfirmed"):
            assigned_seq = 0
        else:
            entry.last_seq += 1
            assigned_seq = entry.last_seq
        stored = {
            "schema_version": SCHEMA_VERSION,
            "executor_repo": self._cfg.executor_repo,
            "seq": assigned_seq,
            **record,
        }
        self._records.dispatches[did] = stored
        self._records.dispatch_order.append(did)
        self._records.attempt_keys[att_key] = did
        return freeze_row(stored)

    def record_send_intent(self, intent: Row) -> Row:
        """Bind permit, generation, and unique attempt prior to wire send."""
        parsed = parse_send_intent(
            intent, (self._cfg.experiment_id, self._cfg.batch_id)
        )
        with self._lock:
            return self._insert_dispatch_locked(parsed)

    def record_send_outcome(self, outcome: Row) -> Row:
        """Record post-send result, failure, unknown, or settlement state."""
        parsed = parse_send_outcome(
            outcome, (self._cfg.experiment_id, self._cfg.batch_id)
        )
        with self._lock:
            self._require_open_locked()
            did = str(parsed["dispatch_id"])
            existing = self._records.dispatches.get(did)
            if existing is None:
                fail("unknown_dispatch_id", "outcome.dispatch_id")
            if str(existing["settlement_state"]) in _FINALIZED_STATES:
                for field_name in _OUTCOME_MUTABLE_FIELDS:
                    if existing[field_name] != parsed[field_name]:
                        fail("settlement_conflict", f"outcome.{field_name}")
                return freeze_row(existing)
            prev_conf = str(existing["dispatch_confirmation"])
            next_conf = str(parsed["dispatch_confirmation"])
            if prev_conf in ("confirmed_sent", "proved_unsent") and (
                prev_conf != next_conf
            ):
                fail("settlement_conflict", "outcome.dispatch_confirmation")
            if next_conf != "proved_unsent" and int(existing["seq"]) == 0:
                entry = self._records.streams[str(existing["stream_id"])]
                entry.last_seq += 1
                existing["seq"] = entry.last_seq
            for field_name in _OUTCOME_MUTABLE_FIELDS:
                existing[field_name] = parsed[field_name]
            return freeze_row(existing)

    def record_dispatch(self, dispatch: Row) -> None:
        """Record one complete, failed, or unknown outbound send attempt."""
        parsed = parse_direct_dispatch(
            dispatch, (self._cfg.experiment_id, self._cfg.batch_id)
        )
        with self._lock:
            self._insert_dispatch_locked(parsed)

    def mark_observer_fault(self, cell_id: str | None = None) -> None:
        """Record an observer fault so affected cells cannot certify."""
        cid = opt_token(cell_id, "id", "witness.cell_id")
        with self._lock:
            if cid is None:
                self._closure.partition_faulted = True
            else:
                self._closure.faulted_cells.add(cid)

    def exporter_reference(self) -> Row:
        """Return the read-only 2-key exporter reference after close."""
        with self._lock:
            if not self._closure.closed or self._closure.exporter_ref is None:
                fail("witness_not_closed", "witness.state")
            return self._closure.exporter_ref

    def _allocate_closure_seqs_locked(
        self,
    ) -> tuple[dict[str, int], dict[str, int], list[dict[str, Any]]]:
        local_seqs = {
            sid: entry.last_seq for sid, entry in self._records.streams.items()
        }
        rec_seqs: dict[str, int] = {}
        copied_sends: list[dict[str, Any]] = []
        for did in self._records.dispatch_order:
            rec = dict(self._records.dispatches[did])
            if (
                int(rec["seq"]) == 0
                and rec["dispatch_confirmation"] != "proved_unsent"
            ):
                sid = str(rec["stream_id"])
                local_seqs[sid] += 1
                rec["seq"] = local_seqs[sid]
                rec_seqs[did] = local_seqs[sid]
            copied_sends.append(rec)
        return local_seqs, rec_seqs, copied_sends

    def _prepare_closure_inputs_locked(
        self,
        cutoff_ts: str,
        observation_id: str | None,
        cutoff_cells: tuple[str, ...] | None,
    ) -> _ClosureInputs:
        if (
            cutoff_cells is not None
            and self._cfg.assigned_cell_ids
            and set(cutoff_cells) != set(self._cfg.assigned_cell_ids)
        ):
            fail("assigned_cell_mismatch", "cutoff.assigned_cell_ids")
        local_seqs, rec_seqs, copied_sends = (
            self._allocate_closure_seqs_locked()
        )
        stream_entries = self._sorted_stream_entries()
        ordered_sends = sorted(
            copied_sends,
            key=lambda r: (
                str(r["cell_id"]),
                str(r["call_id"]),
                int(r["attempt_no"]),
                str(r["dispatch_id"]),
            ),
        )
        streams_by_cell: dict[str, list[str]] = {}
        for entry in stream_entries:
            streams_by_cell.setdefault(entry.meta.cell_id, []).append(
                entry.meta.stream_id
            )
        sends_by_cell: dict[str, list[dict[str, Any]]] = {}
        for rec in ordered_sends:
            sends_by_cell.setdefault(str(rec["cell_id"]), []).append(rec)
        all_cells = sorted(
            set(self._cfg.assigned_cell_ids)
            | set(cutoff_cells or ())
            | set(streams_by_cell)
            | set(sends_by_cell)
        )
        return _ClosureInputs(
            cutoff_ts=cutoff_ts,
            observation_id=observation_id,
            stream_details=[
                _stream_detail_row(
                    e, seq_override=local_seqs[e.meta.stream_id]
                )
                for e in stream_entries
            ],
            stream_directory=[
                {
                    "cell_id": e.meta.cell_id,
                    "last_seq": local_seqs[e.meta.stream_id],
                    "producer_id": e.meta.producer_id,
                    "stream_id": e.meta.stream_id,
                }
                for e in stream_entries
            ],
            ordered_sends=ordered_sends,
            cell_attestations=[
                derive_cell_attestation(
                    cid,
                    streams_by_cell.get(cid, ()),
                    sends_by_cell.get(cid, ()),
                    observer_fault=(
                        self._closure.partition_faulted
                        or cid in self._closure.faulted_cells
                    ),
                )
                for cid in all_cells
            ],
            pending_seqs=local_seqs,
            pending_record_seqs=rec_seqs,
        )

    def close_boundary(self, cutoff: Row, *, dest: Path | None = None) -> Row:
        """Close the sending boundary, persist outside delivery, return proof.

        Generates canonical ``streams.json``, ``sends.jsonl``, v1-compatible
        ``witness.json``, and ``attestations.json`` with per-cell zero-call
        proofs. Permanently seals this custodian against further mutations.
        """
        parsed = parse_cutoff(
            cutoff, (self._cfg.experiment_id, self._cfg.batch_id)
        )
        if dest is not None and not isinstance(dest, Path):
            fail("invalid_path", "witness.dir")
        with self._lock:
            if self._closure.closed:
                fail("witness_already_closed", "witness.state")
            inputs = self._prepare_closure_inputs_locked(
                parsed.cutoff_ts,
                parsed.observation_id,
                parsed.assigned_cell_ids,
            )
            receipt, payloads = _encode_closure_artifacts(
                self._cfg, self._records.initial_streams, inputs
            )
            target_dir = dest if dest is not None else self._cfg.witness_dir
            if target_dir is not None:
                write_witness_directory(
                    target_dir,
                    payloads,
                    mount_checker=self._cfg.mount_checker,
                )
            for sid, seq_val in inputs.pending_seqs.items():
                self._records.streams[sid].last_seq = seq_val
            for did, rec_seq in inputs.pending_record_seqs.items():
                self._records.dispatches[did]["seq"] = rec_seq
            self._closure.closed = True
            self._closure.receipt = receipt
            self._closure.exporter_ref = extract_exporter_reference(receipt)
            return receipt


class InMemoryWitnessCustodian(WitnessCustodian):
    """Independent in-memory transport witness recorder for offline tests."""

    def __init__(
        self,
        *,
        experiment_id: str,
        batch_id: str,
        witness_ref: str,
        **options: Unpack[WitnessOptions],
    ) -> None:
        merged: WitnessOptions = {
            "custodian_kind": "in_memory_transport_witness",
            **options,
        }
        super().__init__(
            experiment_id=experiment_id,
            batch_id=batch_id,
            witness_ref=witness_ref,
            **merged,
        )

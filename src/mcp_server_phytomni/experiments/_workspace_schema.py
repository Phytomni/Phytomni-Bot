# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, Spec §4 composite keys, and field specs for C5 workspaces."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, NamedTuple

from .recording import (
    TABLE_KINDS,
    fail,
    opt_token,
    require_int,
    require_token,
    word_set,
)

__all__ = [
    "COUNTABLE_TABLES",
    "FIELD_EXTRACTORS",
    "KeyConflictError",
    "RowWriteCtx",
    "SCHEMA_DDL",
    "TABLE_ORDER",
    "TABLE_SPECS",
    "TableSpec",
]

TABLE_ORDER: Final[dict[str, int]] = {k: i for i, k in enumerate(TABLE_KINDS)}
COUNTABLE_TABLES: Final[frozenset[str]] = frozenset(TABLE_KINDS) | word_set(
    "planned_assignments material_refs checkpoints stream_watermarks "
    "conflict_quarantine budget_policies budget_permits usage_ledger "
    "cell_halts"
)
_P_TAIL = "payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL"
_U_KEY = "cell_id, run_id, stage_id, work_unit_id"


class TableSpec(NamedTuple):
    """Schema columns, primary key, secondary unique keys, and field kinds."""

    columns: tuple[str, ...]
    key_cols: tuple[str, ...]
    unique_keys: tuple[tuple[str, ...], ...]
    fields: tuple[tuple[str, str], ...]


class KeyConflictError(Exception):
    """Internal signal carrying sanitized metadata for conflict quarantine."""

    def __init__(
        self, table: str, key_digest: str, existing: str, incoming: str
    ) -> None:
        super().__init__(table)
        self.table_name = table
        self.key_digest = key_digest
        self.existing_sha256 = existing
        self.incoming_sha256 = incoming


@dataclass(frozen=True, slots=True)
class RowWriteCtx:
    """Immutable workspace domain context enforced during row writes."""

    experiment_id: str
    scope_mode: str
    allowed_stages: frozenset[str]


def _nn(names: str) -> str:
    """Format whitespace-separated NOT NULL TEXT column definitions."""
    return ", ".join(f"{c} TEXT NOT NULL" for c in names.split())


def _opt(names: str) -> str:
    """Format whitespace-separated nullable TEXT column definitions."""
    return ", ".join(f"{c} TEXT" for c in names.split())


def _build_schema_ddl() -> tuple[str, ...]:
    """Build all C5 SQLite table and unique-index DDL statements."""

    def fk(cols: str, ref: str) -> str:
        return (
            f"FOREIGN KEY (experiment_id, {cols}) "
            f"REFERENCES {ref}(experiment_id, {cols})"
        )

    def tbl(name: str, body: str, pk: str, extra: str = "") -> str:
        tail = f"PRIMARY KEY (experiment_id, {pk})" + (
            f", {extra}" if extra else ""
        )
        return (
            f"CREATE TABLE IF NOT EXISTS {name} "
            f"(experiment_id TEXT NOT NULL, {body}, {_P_TAIL}, {tail})"
        )

    def chk(col: str, lo: int) -> str:
        return f"{col} INTEGER NOT NULL CHECK ({col}>={lo})"

    def uq(cols: str) -> str:
        return f"UNIQUE (experiment_id, {cols})"

    return (
        f"CREATE TABLE IF NOT EXISTS workspace_meta ("
        f"meta_key TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, "
        f"{_nn('format_version experiment_id plan_digest scope_mode')}, "
        f"{_nn('allowed_stages_json plan_json plan_canonical_sha256')}, "
        f"{_nn('created_at')}, {_opt('projection_digest batch_id')}, "
        f"intake_halted INTEGER NOT NULL DEFAULT 0, halt_reason TEXT)",
        tbl(
            "planned_assignments",
            _nn("cell_id scenario_id replicate_id arm_id executor_repo")
            + ", batch_id TEXT NOT NULL",
            "cell_id",
            uq("scenario_id, replicate_id, arm_id"),
        ),
        tbl("scenarios", _nn("cell_id"), "cell_id"),
        tbl(
            "turns",
            f"{_nn('cell_id turn_id')}, {chk('turn_seq', 1)}",
            "cell_id, turn_id",
            f"{uq('cell_id, turn_seq')}, {fk('cell_id', 'scenarios')}",
        ),
        tbl(
            "runs",
            f"{_nn('cell_id turn_id run_id')}, "
            f"{chk('business_attempt_no', 1)}",
            "cell_id, run_id",
            f"{uq('cell_id, turn_id, business_attempt_no')}, "
            f"{fk('cell_id, turn_id', 'turns')}",
        ),
        tbl(
            "stages",
            f"{_nn('cell_id run_id stage_id stage_key')}, "
            f"{chk('stage_entry_seq', 1)}",
            "cell_id, run_id, stage_id",
            f"{uq('cell_id, run_id, stage_key, stage_entry_seq')}, "
            f"{fk('cell_id, run_id', 'runs')}",
        ),
        tbl(
            "work_units",
            f"{_nn('cell_id run_id stage_id work_unit_id stage_key')}, "
            f"{_nn('scope_mode')}, {chk('unit_index', 0)}, "
            f"{_opt('material_ref material_sha256 checkpoint_id')}",
            _U_KEY,
            f"{uq('cell_id, run_id, work_unit_id')}, "
            f"{uq('cell_id, run_id, stage_id, unit_index')}",
        ),
        "CREATE INDEX IF NOT EXISTS idx_work_units_exp_unit "
        "ON work_units(experiment_id, work_unit_id)",
        tbl(
            "attempts",
            f"{_nn('cell_id run_id stage_id work_unit_id call_id')}, "
            f"{_nn('dispatch_id')}, {chk('attempt_no', 1)}",
            f"{_U_KEY}, call_id, attempt_no",
            f"{uq('dispatch_id')}, {fk(_U_KEY, 'work_units')}",
        ),
        f"CREATE TABLE IF NOT EXISTS stream_watermarks ("
        f"{_nn('experiment_id producer_id stream_id cell_id')}, "
        f"{chk('last_seq', 0)}, "
        f"PRIMARY KEY (experiment_id, producer_id, stream_id), "
        f"UNIQUE (experiment_id, stream_id))",
        tbl(
            "events",
            f"{_nn('cell_id producer_id event_id stream_id')}, "
            f"{chk('seq', 1)}",
            "producer_id, event_id",
            f"{uq('stream_id, seq')}, "
            f"{fk('producer_id, stream_id', 'stream_watermarks')}",
        ),
        "CREATE INDEX IF NOT EXISTS idx_events_cell_stream "
        "ON events(experiment_id, cell_id, producer_id, stream_id, seq)",
        tbl(
            "material_refs",
            f"{_nn('material_ref sha256 owner_id purpose scope_mode')}, "
            f"{_nn('stage_key valid_from_ts expires_at')}, "
            f"{chk('size_bytes', 0)}",
            "material_ref",
        ),
        tbl(
            "checkpoints",
            f"{_nn('checkpoint_id cell_id run_id stage_id work_unit_id')}, "
            f"{_nn('stage_key')}, {_opt('material_ref material_sha256')}, "
            "stream_id TEXT, stream_watermark INTEGER NOT NULL DEFAULT 0",
            "checkpoint_id",
            f"{uq(_U_KEY)}, {fk(_U_KEY, 'work_units')}, "
            f"{fk('material_ref', 'material_refs')}",
        ),
        f"CREATE TABLE IF NOT EXISTS conflict_quarantine ("
        f"conflict_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        f"{_nn('experiment_id table_name key_digest existing_sha256')}, "
        f"{_nn('incoming_sha256 reason_code detected_at')})",
        tbl(
            "budget_policies",
            f"{_nn('cell_id')}, {chk('turn_tool_cap', 0)}, "
            f"{chk('scenario_tool_cap', 0)}, {chk('max_turns', 1)}, "
            "deadline_ts TEXT",
            "cell_id",
        ),
        tbl(
            "budget_permits",
            f"{_nn('cell_id turn_id')}, {chk('turn_seq', 1)}, "
            f"{_nn('call_id')}, {chk('attempt_no', 1)}, "
            f"{_nn('dispatch_id permit_id')}, parent_call_id TEXT, "
            f"{_nn('call_category')}, "
            "counts_against_tool_budget INTEGER NOT NULL "
            "CHECK (counts_against_tool_budget IN (0, 1)), "
            f"{chk('generation', 1)}, {chk('halt_version', 0)}, "
            f"{_nn('holder_ref process_identity')}, "
            "state TEXT NOT NULL CHECK (state IN ("
            "'reserved','consumed','settled_consumed','settled_released',"
            "'pending_unknown','revoked','expired')), "
            "deadline_ts TEXT, "
            f"{_nn('request_digest reserved_ts')}, "
            f"{_opt('consumed_ts settled_ts settlement_reason')}, "
            "overrun_violation INTEGER NOT NULL DEFAULT 0 "
            "CHECK (overrun_violation IN (0, 1))",
            "cell_id, call_id, attempt_no",
            f"{uq('dispatch_id')}, {uq('permit_id')}",
        ),
        "CREATE INDEX IF NOT EXISTS idx_budget_permits_cell_turn "
        "ON budget_permits(experiment_id, cell_id, turn_id, state)",
        "CREATE INDEX IF NOT EXISTS idx_budget_permits_gen "
        "ON budget_permits(experiment_id, generation, state)",
        tbl(
            "usage_ledger",
            f"{_nn('cell_id turn_id dispatch_id call_category')}, "
            "model TEXT, "
            "prompt_tokens INTEGER CHECK ("
            "prompt_tokens IS NULL OR prompt_tokens>=0), "
            "completion_tokens INTEGER CHECK ("
            "completion_tokens IS NULL OR completion_tokens>=0), "
            "total_tokens INTEGER CHECK ("
            "total_tokens IS NULL OR total_tokens>=0), "
            "elapsed_ms INTEGER CHECK ("
            "elapsed_ms IS NULL OR elapsed_ms>=0), "
            "cost_usd REAL CHECK (cost_usd IS NULL OR cost_usd>=0.0), "
            "is_lower_bound INTEGER NOT NULL "
            "CHECK (is_lower_bound IN (0, 1)), "
            f"{_nn('unknown_fields_json recorded_ts')}",
            "dispatch_id",
        ),
        "CREATE INDEX IF NOT EXISTS idx_usage_ledger_cell "
        "ON usage_ledger(experiment_id, cell_id, recorded_ts)",
        f"CREATE TABLE IF NOT EXISTS cell_halts ("
        f"{_nn('experiment_id cell_id')}, "
        "halted INTEGER NOT NULL CHECK (halted IN (0, 1)), "
        f"{_nn('reason_code')}, dispatch_id TEXT, {_nn('updated_ts')}, "
        "PRIMARY KEY (experiment_id, cell_id))",
    )


def _table_spec(
    spec_text: str, keys: str, unique_specs: tuple[str, ...] = ()
) -> TableSpec:
    """Parse ``col:kind`` pairs into a ``TableSpec`` with secondary keys."""
    pairs = tuple(
        (p.split(":")[0], p.split(":")[1]) for p in spec_text.split()
    )
    cols = (
        "experiment_id",
        *(c for c, _ in pairs),
        "payload_json",
        "payload_sha256",
    )
    uniques = tuple(("experiment_id", *u.split()) for u in unique_specs)
    return TableSpec(cols, ("experiment_id", *keys.split()), uniques, pairs)


def _check_scope_field(rec: Mapping[str, Any], col: str, path: str) -> str:
    """Strictly validate a workspace row ``scope_mode`` without coercion."""
    mode = rec.get(col)
    if not isinstance(mode, str) or mode not in ("formal", "exploratory"):
        fail("invalid_scope_mode", path)
    return mode


def _extract_unit_alias(
    rec: Mapping[str, Any],
    primary: str,
    alias: str,
    kind: str,
    path: str,
) -> str | None:
    """Extract an optional aliased field without silently coalescing blanks."""
    v1 = opt_token(rec.get(primary), kind, path)
    v2 = opt_token(rec.get(alias), kind, path)
    if v1 is not None and v2 is not None and v1 != v2:
        fail("invalid_value", path)
    return v1 if v1 is not None else v2


SCHEMA_DDL: Final[tuple[str, ...]] = _build_schema_ddl()
TABLE_SPECS: Final[dict[str, TableSpec]] = {
    "scenarios": _table_spec("cell_id:id", "cell_id"),
    "turns": _table_spec(
        "cell_id:id turn_id:id turn_seq:pos",
        "cell_id turn_id",
        ("cell_id turn_seq",),
    ),
    "runs": _table_spec(
        "cell_id:id turn_id:id run_id:id business_attempt_no:pos",
        "cell_id run_id",
        ("cell_id turn_id business_attempt_no",),
    ),
    "stages": _table_spec(
        "cell_id:id run_id:id stage_id:id stage_key:id stage_entry_seq:pos",
        "cell_id run_id stage_id",
        ("cell_id run_id stage_key stage_entry_seq",),
    ),
    "work_units": _table_spec(
        "cell_id:id run_id:id stage_id:id work_unit_id:id unit_index:nn "
        "stage_key:id scope_mode:scope material_ref:opt_id "
        "material_sha256:unit_sha checkpoint_id:unit_ckpt",
        "cell_id run_id stage_id work_unit_id",
        ("cell_id run_id work_unit_id", "cell_id run_id stage_id unit_index"),
    ),
    "attempts": _table_spec(
        "cell_id:id run_id:id stage_id:id work_unit_id:id call_id:id "
        "attempt_no:pos dispatch_id:id",
        "cell_id run_id stage_id work_unit_id call_id attempt_no",
        ("dispatch_id",),
    ),
    "material_refs": _table_spec(
        "material_ref:id sha256:sha size_bytes:nn owner_id:id purpose:id "
        "scope_mode:scope stage_key:id valid_from_ts:ts expires_at:ts",
        "material_ref",
    ),
    "checkpoints": _table_spec(
        "checkpoint_id:id cell_id:id run_id:id stage_id:id work_unit_id:id "
        "stage_key:id material_ref:opt_id material_sha256:opt_sha "
        "stream_id:opt_id stream_watermark:nn0",
        "checkpoint_id",
        ("cell_id run_id stage_id work_unit_id",),
    ),
}
FIELD_EXTRACTORS: Final[
    dict[str, Callable[[Mapping[str, Any], str, str], Any]]
] = {
    "id": lambda r, c, p: require_token(r.get(c), "id", p),
    "sha": lambda r, c, p: require_token(r.get(c), "sha256", p),
    "ts": lambda r, c, p: require_token(r.get(c), "ts", p),
    "pos": lambda r, c, p: require_int(r.get(c), p, minimum=1),
    "nn": lambda r, c, p: require_int(r.get(c), p, minimum=0),
    "nn0": lambda r, c, p: require_int(r.get(c, 0), p, minimum=0),
    "opt_id": lambda r, c, p: opt_token(r.get(c), "id", p),
    "opt_sha": lambda r, c, p: opt_token(r.get(c), "sha256", p),
    "scope": _check_scope_field,
    "unit_sha": lambda r, _c, p: _extract_unit_alias(
        r, "material_sha256", "material_digest", "sha256", p
    ),
    "unit_ckpt": lambda r, _c, p: _extract_unit_alias(
        r, "checkpoint_id", "checkpoint_ref", "id", p
    ),
}

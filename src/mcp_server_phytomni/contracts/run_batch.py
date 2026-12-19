# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 batch integrity, parent chain, causal DAG, and canonical byte checks.

Validates a sealed ``Pack`` against its assigned cell set: strict schema
conformance, canonical record ordering, zero duplicate keys, full parent-chain
and foreign-key integrity, single-cell stream ownership with contiguous
watermarks, acyclic substitution/call/causal graphs, run digest consistency,
and canonical manifest file integrity.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from .bot_run_config import (
    ID_PATTERN,
    JSONL_FILENAMES,
    Pack,
    Row,
    Rows,
    RunConfigContractError,
    validate_pack_schema,
)
from .run_digests import (
    _thaw_strict_json,
    assigned_cell_set_digest,
    attempt_sort_key,
    canonical_jsonl_bytes,
    effective_config_digest,
    event_sort_key,
    prompt_templates_digest,
    run_receipt_digest,
    run_sort_key,
    scenario_sort_key,
    stage_sort_key,
    turn_sort_key,
    work_unit_sort_key,
)

__all__ = ["validate_batch"]

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_HIT_EVENT_TYPES: Final[frozenset[str]] = frozenset({"cache_hit", "dedup_hit"})
_STAGE_PARENT_FIELDS: Final[tuple[str, ...]] = (
    "turn_id",
    "turn_seq",
    "business_attempt_no",
)
_UNIT_PARENT_FIELDS: Final[tuple[str, ...]] = (
    *_STAGE_PARENT_FIELDS,
    "stage_order",
    "stage_entry_seq",
)
_ATTEMPT_PARENT_FIELDS: Final[tuple[str, ...]] = (
    *_STAGE_PARENT_FIELDS,
    "stage_id",
    "stage_order",
    "stage_entry_seq",
    "unit_index",
)


@dataclass(frozen=True, slots=True)
class _BatchIndex:
    """Lookup tables across the six entity layers for event subject checks."""

    scenarios: Mapping[str, Row]
    turns: Mapping[tuple[str, str], Row]
    runs: Mapping[tuple[str, str], Row]
    stages: Mapping[tuple[str, str, str], Row]
    work_units: Mapping[tuple[str, str, str], Row]
    attempts_by_dispatch: Mapping[str, Row]


def _pack_tables(pack: Pack) -> tuple[tuple[str, Rows], ...]:
    return (
        ("scenarios", pack.scenarios),
        ("turns", pack.turns),
        ("runs", pack.runs),
        ("stages", pack.stages),
        ("work_units", pack.work_units),
        ("attempts", pack.attempts),
        ("events", pack.events),
    )


def _revalidate_pack(pack: Pack) -> Pack:
    if not isinstance(pack, Pack):
        raise RunConfigContractError("invalid_format", "pack")
    raw_pack: dict[str, Any] = {
        "manifest": _thaw_strict_json(pack.manifest, "manifest"),
    }
    for kind, rows in _pack_tables(pack):
        if not isinstance(rows, Sequence) or isinstance(
            rows, (str, bytes, bytearray)
        ):
            raise RunConfigContractError("invalid_format", kind)
        raw_pack[kind] = [
            _thaw_strict_json(row, f"{kind}[{idx}]")
            for idx, row in enumerate(rows)
        ]
    validated = validate_pack_schema(raw_pack)
    exp_id = validated.manifest["experiment_id"]
    for kind, rows in _pack_tables(validated):
        for idx, row in enumerate(rows):
            if row["experiment_id"] != exp_id:
                raise RunConfigContractError(
                    "parent_mismatch", f"{kind}[{idx}].experiment_id"
                )
    return validated


def _parse_assigned_ids(assigned: Rows) -> set[str]:
    if not isinstance(assigned, Sequence) or isinstance(
        assigned, (str, bytes, bytearray)
    ):
        raise RunConfigContractError("invalid_format", "assigned")
    ids: set[str] = set()
    for idx, entry in enumerate(assigned):
        if not isinstance(entry, Mapping):
            raise RunConfigContractError("invalid_format", f"assigned[{idx}]")
        cid = entry.get("cell_id")
        if not isinstance(cid, str) or not _ID_RE.fullmatch(cid):
            raise RunConfigContractError(
                "invalid_format", f"assigned[{idx}].cell_id"
            )
        if cid in ids:
            raise RunConfigContractError(
                "duplicate_key", f"assigned[{idx}].cell_id"
            )
        ids.add(cid)
    return ids


def _check_table_order(
    kind: str, rows: Rows, key_fn: Callable[[Row], tuple[Any, ...]]
) -> None:
    prev: tuple[Any, ...] | None = None
    for idx, row in enumerate(rows):
        cur = key_fn(row)
        if prev is not None:
            if cur == prev:
                raise RunConfigContractError("duplicate_key", f"{kind}[{idx}]")
            if cur < prev:
                raise RunConfigContractError(
                    "unsorted_records", f"{kind}[{idx}]"
                )
        prev = cur


def _check_unique(
    rows: Rows,
    key_fn: Callable[[Row], Any],
    kind: str,
    suffix: str = "",
) -> None:
    seen: set[Any] = set()
    for idx, row in enumerate(rows):
        key = key_fn(row)
        if key in seen:
            raise RunConfigContractError(
                "duplicate_key", f"{kind}[{idx}]{suffix}"
            )
        seen.add(key)


def _check_orders_and_unique_keys(pack: Pack) -> None:
    sorters: tuple[tuple[str, Rows, Callable[[Row], tuple[Any, ...]]], ...] = (
        ("scenarios", pack.scenarios, scenario_sort_key),
        ("turns", pack.turns, turn_sort_key),
        ("runs", pack.runs, run_sort_key),
        ("stages", pack.stages, stage_sort_key),
        ("work_units", pack.work_units, work_unit_sort_key),
        ("attempts", pack.attempts, attempt_sort_key),
        ("events", pack.events, event_sort_key),
    )
    for kind, rows, key_fn in sorters:
        _check_table_order(kind, rows, key_fn)

    _check_unique(pack.turns, lambda r: (r["cell_id"], r["turn_id"]), "turns")
    _check_unique(pack.turns, lambda r: (r["cell_id"], r["turn_seq"]), "turns")
    _check_unique(pack.runs, lambda r: (r["cell_id"], r["run_id"]), "runs")
    _check_unique(
        pack.runs,
        lambda r: (r["cell_id"], r["turn_id"], r["business_attempt_no"]),
        "runs",
    )
    _check_unique(
        pack.stages,
        lambda r: (r["cell_id"], r["run_id"], r["stage_id"]),
        "stages",
    )
    _check_unique(
        pack.stages,
        lambda r: (
            r["cell_id"],
            r["run_id"],
            r["stage_key"],
            r["stage_entry_seq"],
        ),
        "stages",
    )
    for idx, stage in enumerate(pack.stages):
        expected_ids = stage["expected_unit_ids"]
        if len(set(expected_ids)) != len(expected_ids):
            raise RunConfigContractError(
                "duplicate_key", f"stages[{idx}].expected_unit_ids"
            )
    _check_unique(
        pack.work_units,
        lambda r: (r["cell_id"], r["run_id"], r["work_unit_id"]),
        "work_units",
    )
    _check_unique(
        pack.work_units,
        lambda r: (r["cell_id"], r["run_id"], r["stage_id"], r["unit_index"]),
        "work_units",
        ".unit_index",
    )
    _check_unique(
        pack.attempts,
        lambda r: (
            r["cell_id"],
            r["run_id"],
            r["stage_id"],
            r["work_unit_id"],
            r["call_id"],
            r["attempt_no"],
        ),
        "attempts",
    )
    _check_unique(
        pack.attempts, lambda r: r["dispatch_id"], "attempts", ".dispatch_id"
    )
    _check_unique(
        pack.events,
        lambda r: (r["producer_id"], r["event_id"]),
        "events",
        ".event_id",
    )
    _check_unique(
        pack.events,
        lambda r: (r["cell_id"], r["event_id"]),
        "events",
        ".event_id",
    )
    _check_unique(
        pack.events,
        lambda r: (r["cell_id"], r["producer_id"], r["stream_id"], r["seq"]),
        "events",
    )


def _check_assigned_and_revision(pack: Pack, assigned_ids: set[str]) -> None:
    scenario_ids = {row["cell_id"] for row in pack.scenarios}
    if scenario_ids != assigned_ids:
        raise RunConfigContractError("assigned_cell_mismatch", "scenarios")
    manifest = pack.manifest
    if manifest["assigned_cell_count"] != len(assigned_ids):
        raise RunConfigContractError(
            "assigned_cell_mismatch", "manifest.assigned_cell_count"
        )
    expected_digest = assigned_cell_set_digest(sorted(assigned_ids))
    if manifest["assigned_cell_set_digest"] != expected_digest:
        raise RunConfigContractError(
            "digest_mismatch", "manifest.assigned_cell_set_digest"
        )
    if manifest["batch_revision"] > 1:
        changed = list(manifest["changed_cell_ids"])
        if len(set(changed)) != len(changed):
            raise RunConfigContractError(
                "duplicate_key", "manifest.changed_cell_ids"
            )
        if changed != sorted(changed):
            raise RunConfigContractError(
                "unsorted_records", "manifest.changed_cell_ids"
            )
        for idx, cid in enumerate(changed):
            if cid not in assigned_ids:
                raise RunConfigContractError(
                    "orphan_record", f"manifest.changed_cell_ids[{idx}]"
                )


def _check_contiguous(
    groups: Mapping[Any, list[tuple[int, int]]], kind: str, field: str
) -> None:
    for items in groups.values():
        ordered = sorted(items, key=lambda pair: (pair[0], pair[1]))
        for expected, (actual, row_idx) in enumerate(ordered, start=1):
            if actual != expected:
                raise RunConfigContractError(
                    "sequence_gap", f"{kind}[{row_idx}].{field}"
                )


def _check_parent_fields(
    row: Row,
    parent: Row,
    fields: tuple[str, ...],
    kind: str,
    idx: int,
) -> None:
    for field in fields:
        if row[field] != parent[field]:
            raise RunConfigContractError(
                "parent_mismatch", f"{kind}[{idx}].{field}"
            )


def _detect_graph_cycle(
    graph: Mapping[str, Sequence[str]],
    idx_by_node: Mapping[str, int],
    code: str,
    path_tpl: str,
) -> None:
    state: dict[str, int] = {}
    for start in graph:
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            node, pos = stack[-1]
            neighbors = graph[node]
            if pos >= len(neighbors):
                state[node] = 2
                stack.pop()
                continue
            stack[-1] = (node, pos + 1)
            nxt = neighbors[pos]
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                raise RunConfigContractError(
                    code, path_tpl.format(idx=idx_by_node[node])
                )
            if nxt_state == 0 and nxt in graph:
                state[nxt] = 1
                stack.append((nxt, 0))


def _validate_turns(
    pack: Pack, scenarios: Mapping[str, Row]
) -> dict[tuple[str, str], Row]:
    turns_by_id: dict[tuple[str, str], Row] = {}
    turns_by_seq: dict[tuple[str, int], str] = {}
    seq_groups: dict[str, list[tuple[int, int]]] = {}
    for idx, turn in enumerate(pack.turns):
        cid = turn["cell_id"]
        scenario = scenarios.get(cid)
        if scenario is None:
            raise RunConfigContractError(
                "orphan_record", f"turns[{idx}].cell_id"
            )
        if scenario["progress_state"] == "not_run":
            raise RunConfigContractError(
                "parent_mismatch", f"turns[{idx}].cell_id"
            )
        if turn["entry_mode"] != scenario["entry_mode"]:
            raise RunConfigContractError(
                "parent_mismatch", f"turns[{idx}].entry_mode"
            )
        if turn["turn_budget_cap"] != (
            scenario["budget_policy"]["turn_tool_cap"]
        ):
            raise RunConfigContractError(
                "parent_mismatch", f"turns[{idx}].turn_budget_cap"
            )
        turns_by_id[(cid, turn["turn_id"])] = turn
        turns_by_seq[(cid, turn["turn_seq"])] = turn["turn_id"]
        seq_groups.setdefault(cid, []).append((turn["turn_seq"], idx))

    _check_contiguous(seq_groups, "turns", "turn_seq")
    for idx, turn in enumerate(pack.turns):
        if turn["turn_seq"] > 1:
            expected_prior = turns_by_seq[
                (turn["cell_id"], turn["turn_seq"] - 1)
            ]
            if turn["prior_turn_id"] != expected_prior:
                raise RunConfigContractError(
                    "parent_mismatch", f"turns[{idx}].prior_turn_id"
                )
    return turns_by_id


def _validate_runs(
    pack: Pack,
    scenarios: Mapping[str, Row],
    turns_by_id: Mapping[tuple[str, str], Row],
) -> dict[tuple[str, str], Row]:
    runs_by_id: dict[tuple[str, str], Row] = {}
    runs_by_turn: dict[tuple[str, str, str], Row] = {}
    attempt_groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for idx, run in enumerate(pack.runs):
        cid = run["cell_id"]
        tid = run["turn_id"]
        turn = turns_by_id.get((cid, tid))
        if turn is None:
            raise RunConfigContractError(
                "orphan_record", f"runs[{idx}].turn_id"
            )
        if not turn["dispatched"]:
            raise RunConfigContractError(
                "parent_mismatch", f"runs[{idx}].turn_id"
            )
        if run["turn_seq"] != turn["turn_seq"]:
            raise RunConfigContractError(
                "parent_mismatch", f"runs[{idx}].turn_seq"
            )
        if run["budget_policy"] != scenarios[cid]["budget_policy"]:
            raise RunConfigContractError(
                "parent_mismatch", f"runs[{idx}].budget_policy"
            )
        runs_by_id[(cid, run["run_id"])] = run
        runs_by_turn[(cid, tid, run["run_id"])] = run
        attempt_groups.setdefault((cid, tid), []).append(
            (run["business_attempt_no"], idx)
        )

    _check_contiguous(attempt_groups, "runs", "business_attempt_no")
    for idx, run in enumerate(pack.runs):
        prior_id = run["prior_run_id"]
        if prior_id is not None:
            prior = runs_by_turn.get(
                (run["cell_id"], run["turn_id"], prior_id)
            )
            if prior is None:
                raise RunConfigContractError(
                    "orphan_record", f"runs[{idx}].prior_run_id"
                )
            if prior["business_attempt_no"] >= run["business_attempt_no"]:
                raise RunConfigContractError(
                    "parent_mismatch", f"runs[{idx}].prior_run_id"
                )
    for idx, turn in enumerate(pack.turns):
        delivered = turn["delivered_run_id"]
        if (
            delivered is not None
            and (turn["cell_id"], turn["turn_id"], delivered)
            not in runs_by_turn
        ):
            raise RunConfigContractError(
                "orphan_record", f"turns[{idx}].delivered_run_id"
            )
    return runs_by_id


def _validate_stages(
    pack: Pack, runs_by_id: Mapping[tuple[str, str], Row]
) -> dict[tuple[str, str, str], Row]:
    stages_by_id: dict[tuple[str, str, str], Row] = {}
    order_by_key: dict[tuple[str, str, str], int] = {}
    entry_groups: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for idx, stage in enumerate(pack.stages):
        cid = stage["cell_id"]
        rid = stage["run_id"]
        parent = runs_by_id.get((cid, rid))
        if parent is None:
            raise RunConfigContractError(
                "orphan_record", f"stages[{idx}].run_id"
            )
        _check_parent_fields(
            stage, parent, _STAGE_PARENT_FIELDS, "stages", idx
        )
        skey = (cid, rid, stage["stage_key"])
        prev_order = order_by_key.get(skey)
        if prev_order is not None and prev_order != stage["stage_order"]:
            raise RunConfigContractError(
                "parent_mismatch", f"stages[{idx}].stage_order"
            )
        order_by_key[skey] = stage["stage_order"]
        tpls = stage["prompt_templates"]
        p_digest = stage["prompt_digest"]
        if tpls is not None and (
            (p_digest is None and len(tpls) > 0)
            or (
                p_digest is not None
                and p_digest != prompt_templates_digest(tpls)
            )
        ):
            raise RunConfigContractError(
                "digest_mismatch", f"stages[{idx}].prompt_digest"
            )
        stages_by_id[(cid, rid, stage["stage_id"])] = stage
        entry_groups.setdefault(skey, []).append(
            (stage["stage_entry_seq"], idx)
        )
    _check_contiguous(entry_groups, "stages", "stage_entry_seq")
    return stages_by_id


def _validate_work_units(
    pack: Pack, stages_by_id: Mapping[tuple[str, str, str], Row]
) -> dict[tuple[str, str, str], Row]:
    units_by_id: dict[tuple[str, str, str], Row] = {}
    idx_by_run: dict[tuple[str, str], dict[str, int]] = {}
    sub_graph: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {}
    for idx, unit in enumerate(pack.work_units):
        cid = unit["cell_id"]
        rid = unit["run_id"]
        parent = stages_by_id.get((cid, rid, unit["stage_id"]))
        if parent is None:
            raise RunConfigContractError(
                "orphan_record", f"work_units[{idx}].stage_id"
            )
        _check_parent_fields(
            unit, parent, _UNIT_PARENT_FIELDS, "work_units", idx
        )
        if (
            parent["stage_status"] == "not_reached"
            and unit["unit_status"] != "not_started"
        ):
            raise RunConfigContractError(
                "parent_mismatch", f"work_units[{idx}].unit_status"
            )
        if unit["work_unit_id"] not in parent["expected_unit_ids"]:
            raise RunConfigContractError(
                "orphan_record", f"work_units[{idx}].work_unit_id"
            )
        units_by_id[(cid, rid, unit["work_unit_id"])] = unit
        idx_by_run.setdefault((cid, rid), {})[unit["work_unit_id"]] = idx

    for idx, unit in enumerate(pack.work_units):
        src_id = unit["substitution_source_unit_id"]
        if src_id is None:
            continue
        rkey = (unit["cell_id"], unit["run_id"])
        if (*rkey, src_id) not in units_by_id:
            raise RunConfigContractError(
                "orphan_record",
                f"work_units[{idx}].substitution_source_unit_id",
            )
        sub_graph.setdefault(rkey, {})[unit["work_unit_id"]] = (src_id,)

    for rkey, graph in sub_graph.items():
        _detect_graph_cycle(
            graph,
            idx_by_run[rkey],
            "substitution_cycle",
            "work_units[{idx}].substitution_source_unit_id",
        )
    return units_by_id


def _validate_call_hierarchy(
    pack: Pack,
    call_meta: Mapping[tuple[str, str, str], tuple[str, str, str | None]],
    call_idx: Mapping[tuple[str, str], dict[str, int]],
) -> None:
    call_graph: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {}
    for idx, attempt in enumerate(pack.attempts):
        parent_call = attempt["parent_call_id"]
        if parent_call is None:
            continue
        rkey = (attempt["cell_id"], attempt["run_id"])
        if (*rkey, parent_call) not in call_meta:
            raise RunConfigContractError(
                "orphan_record", f"attempts[{idx}].parent_call_id"
            )
        call_graph.setdefault(rkey, {})[attempt["call_id"]] = (parent_call,)
    for rkey, graph in call_graph.items():
        _detect_graph_cycle(
            graph,
            call_idx[rkey],
            "call_cycle",
            "attempts[{idx}].parent_call_id",
        )


def _record_call_meta(
    attempt: Row,
    idx: int,
    call_meta: dict[tuple[str, str, str], tuple[str, str, str | None]],
) -> None:
    ckey = (attempt["cell_id"], attempt["run_id"], attempt["call_id"])
    meta = (
        attempt["stage_id"],
        attempt["work_unit_id"],
        attempt["parent_call_id"],
    )
    prev_meta = call_meta.get(ckey)
    if prev_meta is not None and prev_meta != meta:
        bad_field = (
            "stage_id"
            if prev_meta[0] != meta[0]
            else (
                "work_unit_id" if prev_meta[1] != meta[1] else "parent_call_id"
            )
        )
        raise RunConfigContractError(
            "parent_mismatch", f"attempts[{idx}].{bad_field}"
        )
    call_meta[ckey] = meta


def _validate_attempts(
    pack: Pack,
    stages_by_id: Mapping[tuple[str, str, str], Row],
    units_by_id: Mapping[tuple[str, str, str], Row],
) -> dict[str, Row]:
    by_dispatch: dict[str, Row] = {}
    call_meta: dict[tuple[str, str, str], tuple[str, str, str | None]] = {}
    call_idx: dict[tuple[str, str], dict[str, int]] = {}
    attempt_groups: dict[
        tuple[str, str, str, str, str], list[tuple[int, int]]
    ] = {}
    for idx, attempt in enumerate(pack.attempts):
        cid, rid = attempt["cell_id"], attempt["run_id"]
        sid, uid = attempt["stage_id"], attempt["work_unit_id"]
        parent = units_by_id.get((cid, rid, uid))
        if parent is None:
            raise RunConfigContractError(
                "orphan_record", f"attempts[{idx}].work_unit_id"
            )
        _check_parent_fields(
            attempt, parent, _ATTEMPT_PARENT_FIELDS, "attempts", idx
        )
        if stages_by_id[(cid, rid, sid)]["stage_status"] == "not_reached":
            raise RunConfigContractError(
                "parent_mismatch", f"attempts[{idx}].stage_id"
            )
        _record_call_meta(attempt, idx, call_meta)
        call_idx.setdefault((cid, rid), {}).setdefault(attempt["call_id"], idx)
        by_dispatch[attempt["dispatch_id"]] = attempt
        gkey = (cid, rid, sid, uid, attempt["call_id"])
        attempt_groups.setdefault(gkey, []).append(
            (attempt["attempt_no"], idx)
        )

    _check_contiguous(attempt_groups, "attempts", "attempt_no")
    _validate_call_hierarchy(pack, call_meta, call_idx)
    return by_dispatch


def _validate_watermarks(
    pack: Pack, assigned_ids: set[str]
) -> tuple[
    dict[tuple[str, str], str], dict[tuple[str, str, str], tuple[int, int]]
]:
    stream_owner: dict[tuple[str, str], str] = {}
    wm_by_key: dict[tuple[str, str, str], tuple[int, int]] = {}
    prev: tuple[str, str, str] | None = None
    for idx, wm in enumerate(pack.manifest["stream_watermarks"]):
        cid = wm["cell_id"]
        pid = wm["producer_id"]
        sid = wm["stream_id"]
        if cid not in assigned_ids:
            raise RunConfigContractError(
                "orphan_record", f"manifest.stream_watermarks[{idx}].cell_id"
            )
        key = (cid, pid, sid)
        if prev is not None:
            if key == prev:
                raise RunConfigContractError(
                    "duplicate_key", f"manifest.stream_watermarks[{idx}]"
                )
            if key < prev:
                raise RunConfigContractError(
                    "unsorted_records", f"manifest.stream_watermarks[{idx}]"
                )
        prev = key
        existing_cell = stream_owner.get((pid, sid))
        if existing_cell is not None and existing_cell != cid:
            raise RunConfigContractError(
                "cross_cell_stream",
                f"manifest.stream_watermarks[{idx}].stream_id",
            )
        stream_owner[(pid, sid)] = cid
        wm_by_key[key] = (idx, wm["last_seq"])
    return stream_owner, wm_by_key


def _check_event_dispatch_ref(
    event: Row, idx: int, index: _BatchIndex
) -> None:
    disp_id = event["dispatch_id"]
    if disp_id is None:
        return
    disp_path = f"events[{idx}].dispatch_id"
    disp_attempt = index.attempts_by_dispatch.get(disp_id)
    if disp_attempt is None:
        raise RunConfigContractError("orphan_record", disp_path)
    if disp_attempt["cell_id"] != event["cell_id"] or (
        event["run_id"] is not None
        and disp_attempt["run_id"] != event["run_id"]
    ):
        raise RunConfigContractError("parent_mismatch", disp_path)


def _validate_event_subject(event: Row, idx: int, index: _BatchIndex) -> None:
    cid, kind = event["cell_id"], event["subject_kind"]
    sub_id, rid = event["subject_id"], event["run_id"]
    path = f"events[{idx}].subject_id"
    if event["event_type"] in _HIT_EVENT_TYPES and kind not in (
        "stage",
        "work_unit",
    ):
        raise RunConfigContractError(
            "parent_mismatch", f"events[{idx}].subject_kind"
        )
    if kind == "turn" and (cid, sub_id) not in index.turns:
        raise RunConfigContractError("orphan_record", path)
    if kind == "run" and (cid, rid) not in index.runs:
        raise RunConfigContractError("orphan_record", path)
    if kind == "stage" and (cid, rid, sub_id) not in index.stages:
        raise RunConfigContractError("orphan_record", path)
    if kind == "work_unit" and (cid, rid, sub_id) not in index.work_units:
        raise RunConfigContractError("orphan_record", path)
    if kind == "attempt":
        attempt = index.attempts_by_dispatch.get(sub_id)
        if attempt is None:
            raise RunConfigContractError("orphan_record", path)
        if attempt["cell_id"] != cid or attempt["run_id"] != rid:
            raise RunConfigContractError("parent_mismatch", path)
        if event["dispatch_id"] is not None and event["dispatch_id"] != sub_id:
            raise RunConfigContractError(
                "parent_mismatch", f"events[{idx}].dispatch_id"
            )
        if (
            event["role_key"] is not None
            and event["role_key"] != attempt["role_key"]
        ):
            raise RunConfigContractError(
                "parent_mismatch", f"events[{idx}].role_key"
            )
    _check_event_dispatch_ref(event, idx, index)


def _check_same_stream_order(
    events: Rows,
    stream_seq: Mapping[tuple[str, str], tuple[str, str, int]],
) -> None:
    for idx, ev in enumerate(events):
        cid = ev["cell_id"]
        ev_stream = (ev["producer_id"], ev["stream_id"])
        for ref in ev["causal_refs"]:
            r_prod, r_stream, r_seq = stream_seq[(cid, ref)]
            if (r_prod, r_stream) == ev_stream and r_seq >= ev["seq"]:
                raise RunConfigContractError(
                    "causal_order_violation", f"events[{idx}].causal_refs"
                )


def _check_causal_dag(events: Rows) -> None:
    idx_by_cell: dict[str, dict[str, int]] = {}
    stream_seq: dict[tuple[str, str], tuple[str, str, int]] = {}
    for idx, ev in enumerate(events):
        cid, eid = ev["cell_id"], ev["event_id"]
        idx_by_cell.setdefault(cid, {})[eid] = idx
        stream_seq[(cid, eid)] = (
            ev["producer_id"],
            ev["stream_id"],
            ev["seq"],
        )

    adj_by_cell: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, ev in enumerate(events):
        cid, eid = ev["cell_id"], ev["event_id"]
        refs = ev["causal_refs"]
        path = f"events[{idx}].causal_refs"
        if len(set(refs)) != len(refs):
            raise RunConfigContractError("duplicate_key", path)
        for ref in refs:
            if ref == eid:
                raise RunConfigContractError("causal_cycle", path)
            if ref not in idx_by_cell[cid]:
                raise RunConfigContractError("orphan_record", path)
        adj_by_cell.setdefault(cid, {})[eid] = refs

    for cid, graph in adj_by_cell.items():
        _detect_graph_cycle(
            graph,
            idx_by_cell[cid],
            "causal_cycle",
            "events[{idx}].causal_refs",
        )
    _check_same_stream_order(events, stream_seq)


def _check_stream_sequences(
    wm_by_key: Mapping[tuple[str, str, str], tuple[int, int]],
    events_by_stream: Mapping[tuple[str, str, str], list[tuple[int, int]]],
) -> None:
    for skey, (wm_idx, last_seq) in wm_by_key.items():
        stream_rows = events_by_stream.get(skey, [])
        wm_path = f"manifest.stream_watermarks[{wm_idx}].last_seq"
        if last_seq == 0:
            if stream_rows:
                raise RunConfigContractError("stream_seq_gap", wm_path)
            continue
        for expected, (ev_idx, seq) in enumerate(stream_rows, start=1):
            if seq != expected:
                raise RunConfigContractError(
                    "stream_seq_gap", f"events[{ev_idx}].seq"
                )
        if len(stream_rows) != last_seq:
            raise RunConfigContractError("stream_seq_gap", wm_path)


def _validate_events(
    pack: Pack, assigned_ids: set[str], index: _BatchIndex
) -> None:
    stream_owner, wm_by_key = _validate_watermarks(pack, assigned_ids)
    events_by_stream: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for idx, ev in enumerate(pack.events):
        cid = ev["cell_id"]
        if cid not in index.scenarios:
            raise RunConfigContractError(
                "orphan_record", f"events[{idx}].cell_id"
            )
        _validate_event_subject(ev, idx, index)
        stream_pair = (ev["producer_id"], ev["stream_id"])
        owner = stream_owner.get(stream_pair)
        if owner is not None and owner != cid:
            raise RunConfigContractError(
                "cross_cell_stream", f"events[{idx}].stream_id"
            )
        stream_owner[stream_pair] = cid
        skey = (cid, ev["producer_id"], ev["stream_id"])
        if skey not in wm_by_key:
            raise RunConfigContractError(
                "unregistered_stream", f"events[{idx}].stream_id"
            )
        events_by_stream.setdefault(skey, []).append((idx, ev["seq"]))

    _check_stream_sequences(wm_by_key, events_by_stream)
    _check_causal_dag(pack.events)


def _validate_run_digests(pack: Pack) -> None:
    children_by_run: dict[tuple[str, str], list[Row]] = {}
    for rows in (pack.stages, pack.work_units, pack.attempts):
        for row in rows:
            children_by_run.setdefault(
                (row["cell_id"], row["run_id"]), []
            ).append(row)
    for ev in pack.events:
        if ev["run_id"] is not None:
            children_by_run.setdefault(
                (ev["cell_id"], ev["run_id"]), []
            ).append(ev)

    for idx, run in enumerate(pack.runs):
        children = tuple(
            children_by_run.get((run["cell_id"], run["run_id"]), ())
        )
        if effective_config_digest(run, children) != (
            run["effective_config_digest"]
        ):
            raise RunConfigContractError(
                "digest_mismatch", f"runs[{idx}].effective_config_digest"
            )
        if run_receipt_digest(run, children) != run["run_receipt_digest"]:
            raise RunConfigContractError(
                "digest_mismatch", f"runs[{idx}].run_receipt_digest"
            )


def _verify_file_bytes(entry: Row, canon: bytes, raw: Any, idx: int) -> None:
    if raw is None:
        if entry["byte_length"] != len(canon):
            raise RunConfigContractError(
                "file_integrity_mismatch",
                f"manifest.files[{idx}].byte_length",
            )
        if hashlib.sha256(canon).hexdigest() != entry["sha256"]:
            raise RunConfigContractError(
                "digest_mismatch", f"manifest.files[{idx}].sha256"
            )
        return
    if not isinstance(raw, bytes):
        raise RunConfigContractError("invalid_format", f"raw_files[{idx}]")
    if len(raw) != entry["byte_length"]:
        raise RunConfigContractError(
            "file_integrity_mismatch", f"manifest.files[{idx}].byte_length"
        )
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise RunConfigContractError(
            "digest_mismatch", f"manifest.files[{idx}].sha256"
        )
    if raw != canon:
        raise RunConfigContractError(
            "non_canonical_bytes", f"manifest.files[{idx}]"
        )


def _validate_manifest_files(
    pack: Pack, raw_files: Mapping[str, bytes] | None
) -> None:
    tables_by_file: dict[str, Rows] = {
        "scenarios.jsonl": pack.scenarios,
        "turns.jsonl": pack.turns,
        "runs.jsonl": pack.runs,
        "stages.jsonl": pack.stages,
        "work_units.jsonl": pack.work_units,
        "attempts.jsonl": pack.attempts,
        "events.jsonl": pack.events,
    }
    if raw_files is not None:
        if not isinstance(raw_files, Mapping):
            raise RunConfigContractError("invalid_format", "raw_files")
        if set(raw_files.keys()) != set(JSONL_FILENAMES):
            raise RunConfigContractError(
                "file_integrity_mismatch", "raw_files"
            )

    for idx, expected_name in enumerate(JSONL_FILENAMES):
        entry = pack.manifest["files"][idx]
        if entry["path"] != expected_name:
            raise RunConfigContractError(
                "unsorted_records", f"manifest.files[{idx}].path"
            )
        rows = tables_by_file[expected_name]
        if entry["row_count"] != len(rows):
            raise RunConfigContractError(
                "file_integrity_mismatch", f"manifest.files[{idx}].row_count"
            )
        raw = None if raw_files is None else raw_files[expected_name]
        _verify_file_bytes(entry, canonical_jsonl_bytes(rows), raw, idx)


def validate_batch(
    pack: Pack,
    assigned: Rows,
    *,
    raw_files: Mapping[str, bytes] | None = None,
) -> None:
    """Validate a sealed C5 batch pack against its assigned cell set."""
    validated = _revalidate_pack(pack)
    assigned_ids = _parse_assigned_ids(assigned)
    _check_orders_and_unique_keys(validated)
    _check_assigned_and_revision(validated, assigned_ids)

    scenarios = {row["cell_id"]: row for row in validated.scenarios}
    turns = _validate_turns(validated, scenarios)
    runs = _validate_runs(validated, scenarios, turns)
    stages = _validate_stages(validated, runs)
    work_units = _validate_work_units(validated, stages)
    attempts = _validate_attempts(validated, stages, work_units)
    index = _BatchIndex(
        scenarios=scenarios,
        turns=turns,
        runs=runs,
        stages=stages,
        work_units=work_units,
        attempts_by_dispatch=attempts,
    )
    _validate_events(validated, assigned_ids, index)
    _validate_run_digests(validated)
    _validate_manifest_files(validated, raw_files)

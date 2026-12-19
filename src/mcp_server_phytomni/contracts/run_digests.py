# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 run digests, canonical sort keys, and canonical JSONL serialization.

Implements the §8.4 digest boundaries (``input_digest``,
``effective_config_digest``, ``run_receipt_digest``, and auxiliary digests)
together with the §8.2 total ordering over all seven C5 JSONL tables.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel, ValidationError

from .bot_run_config import (
    ID_PATTERN,
    JSONL_FILENAMES,
    SHA256_PATTERN,
    AttemptRecordV1,
    EventRecordV1,
    GenerationParamsV1,
    Pack,
    Row,
    Rows,
    RunConfigContractError,
    RunRecordV1,
    StageRecordV1,
    WorkUnitRecordV1,
    freeze_row,
)
from .canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
)

__all__ = [
    "assigned_cell_set_digest",
    "attempt_sort_key",
    "canonical_jsonl_bytes",
    "context_digest",
    "effective_config_digest",
    "event_sort_key",
    "input_digest",
    "prompt_templates_digest",
    "run_receipt_digest",
    "run_sort_key",
    "scenario_sort_key",
    "sort_pack",
    "stage_section_digest",
    "stage_sort_key",
    "turn_sort_key",
    "work_unit_sort_key",
]

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)
_SAFE_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_PLACEHOLDER_SHA: Final[str] = "0" * 64

_INPUT_KEYS: Final[frozenset[str]] = frozenset(
    {"question", "materials", "evidence_snapshot", "context_digest"}
)
_TEMPLATE_KEYS: Final[frozenset[str]] = frozenset({"template_id", "sha256"})
_BUDGET_KEYS: Final[tuple[str, ...]] = (
    "turn_tool_cap",
    "scenario_tool_cap",
    "max_turns",
    "unit",
)
_RETRY_KEYS: Final[tuple[str, ...]] = ("max_attempts", "backoff")
_RERANK_KEYS: Final[tuple[str, ...]] = (
    "applicable",
    "policy",
    "raw_status",
    "effective",
    "degraded_reason",
)
_GEN_PARAM_KEYS: Final[tuple[str, ...]] = tuple(
    GenerationParamsV1.model_fields
)
_STAGE_REACHABILITY: Final[dict[str, str]] = {
    "not_reached": "not_reached",
    "skipped": "skipped",
    "unknown": "unknown",
    "in_progress": "reached",
    "paused": "reached",
    "succeeded": "reached",
    "failed": "reached",
    "cancelled": "reached",
    "timed_out": "reached",
}
_HIT_EVENT_TYPES: Final[frozenset[str]] = frozenset({"cache_hit", "dedup_hit"})
_CHILD_MODELS: Final[dict[str, type[BaseModel]]] = {
    "stages": StageRecordV1,
    "work_units": WorkUnitRecordV1,
    "attempts": AttemptRecordV1,
    "events": EventRecordV1,
}
_RUN_PARENT_FIELDS: Final[tuple[str, ...]] = (
    "turn_id",
    "turn_seq",
    "business_attempt_no",
)
_FILE_ORDER: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(JSONL_FILENAMES)
}

_SCENARIO_KEY_FIELDS: Final[tuple[str, ...]] = ("cell_id",)
_TURN_KEY_FIELDS: Final[tuple[str, ...]] = ("cell_id", "turn_seq", "turn_id")
_RUN_KEY_FIELDS: Final[tuple[str, ...]] = (
    "cell_id",
    "turn_seq",
    "turn_id",
    "business_attempt_no",
    "run_id",
)
_STAGE_KEY_FIELDS: Final[tuple[str, ...]] = (
    *_RUN_KEY_FIELDS,
    "stage_order",
    "stage_entry_seq",
    "stage_id",
)
_WORK_UNIT_KEY_FIELDS: Final[tuple[str, ...]] = (
    *_STAGE_KEY_FIELDS,
    "unit_index",
    "work_unit_id",
)
_ATTEMPT_KEY_FIELDS: Final[tuple[str, ...]] = (
    *_WORK_UNIT_KEY_FIELDS,
    "call_id",
    "attempt_no",
    "dispatch_id",
)
_EVENT_KEY_FIELDS: Final[tuple[str, ...]] = (
    "cell_id",
    "producer_id",
    "stream_id",
    "seq",
    "event_id",
)


@dataclass(frozen=True, slots=True)
class _PartitionedChildren:
    """Validated run-owned child records partitioned into four tables."""

    stages: list[tuple[int, dict[str, Any]]]
    work_units: list[tuple[int, dict[str, Any]]]
    attempts: list[tuple[int, dict[str, Any]]]
    events: list[tuple[int, dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class _StageIndex:
    """Indexed stage groups and work-unit ownership for one run."""

    groups: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]]
    stage_by_id: dict[str, dict[str, Any]]
    stage_to_group: dict[str, tuple[int, str]]
    unit_to_stage: dict[str, str]


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _safe_key_token(key: object) -> str:
    text = str(key)
    return text if _SAFE_KEY_RE.fullmatch(text) else "<key>"


def _format_error_path(prefix: str, loc: Sequence[int | str]) -> str:
    parts: list[str] = [prefix]
    for item in loc:
        if isinstance(item, int):
            parts[-1] = f"{parts[-1]}[{item}]"
        else:
            parts.append(_safe_key_token(item))
    return ".".join(parts)


def _safe_canonical_json_bytes(value: object, path: str) -> bytes:
    try:
        return canonical_json_bytes(value)
    except (CanonicalJsonError, TypeError):
        raise RunConfigContractError("invalid_format", path) from None


def _safe_canonical_sha256(value: object, path: str) -> str:
    try:
        return canonical_sha256(value)
    except (CanonicalJsonError, TypeError):
        raise RunConfigContractError("invalid_format", path) from None


def _safe_sort[T](
    items: Sequence[T], key_fn: Callable[[T], Any], path: str
) -> list[T]:
    try:
        return sorted(items, key=key_fn)
    except TypeError:
        raise RunConfigContractError("invalid_format", path) from None


def _require_id(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise RunConfigContractError("invalid_format", path)
    return value


def _require_sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise RunConfigContractError("invalid_format", path)
    return value


def _require_non_empty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise RunConfigContractError("invalid_format", path)
    return value


def _thaw_strict_json(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RunConfigContractError("invalid_format", path)
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise RunConfigContractError("invalid_format", path)
            out[key] = _thaw_strict_json(item, path)
        return out
    if isinstance(value, (list, tuple)):
        return [_thaw_strict_json(item, path) for item in value]
    raise RunConfigContractError("invalid_format", path)


def _project_mapping(
    value: Any, keys: tuple[str, ...], path: str
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value.keys()) != set(keys):
        raise RunConfigContractError("invalid_format", path)
    return {key: _thaw_strict_json(value[key], path) for key in keys}


def _dedup_sort_variants(
    variants: Sequence[dict[str, Any]], path: str
) -> list[dict[str, Any]]:
    by_bytes: dict[bytes, dict[str, Any]] = {}
    for variant in variants:
        raw = _safe_canonical_json_bytes(variant, path)
        by_bytes[raw] = variant
    return [by_bytes[key] for key in sorted(by_bytes)]


def _extract_sort_key(
    row: Row, fields: tuple[str, ...], kind: str
) -> tuple[Any, ...]:
    if not isinstance(row, Mapping):
        raise RunConfigContractError("invalid_format", kind)
    values: list[Any] = []
    for field in fields:
        if field not in row:
            raise RunConfigContractError("invalid_format", f"{kind}.{field}")
        values.append(row[field])
    return tuple(values)


def scenario_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for a scenario row."""
    return _extract_sort_key(row, _SCENARIO_KEY_FIELDS, "scenarios")


def turn_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for a turn row."""
    return _extract_sort_key(row, _TURN_KEY_FIELDS, "turns")


def run_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for a run row."""
    return _extract_sort_key(row, _RUN_KEY_FIELDS, "runs")


def stage_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for a stage row."""
    return _extract_sort_key(row, _STAGE_KEY_FIELDS, "stages")


def work_unit_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for a work-unit row."""
    return _extract_sort_key(row, _WORK_UNIT_KEY_FIELDS, "work_units")


def attempt_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for an attempt row."""
    return _extract_sort_key(row, _ATTEMPT_KEY_FIELDS, "attempts")


def event_sort_key(row: Row) -> tuple[Any, ...]:
    """Return the §8.2 canonical sort key for an event row."""
    return _extract_sort_key(row, _EVENT_KEY_FIELDS, "events")


def canonical_jsonl_bytes(rows: Rows) -> bytes:
    """Serialize ``rows`` as canonical LF-terminated UTF-8 JSONL bytes."""
    if not _is_sequence(rows):
        raise RunConfigContractError("invalid_format", "rows")
    if not rows:
        return b""
    chunks: list[bytes] = []
    for idx, row in enumerate(rows):
        path = f"rows[{idx}]"
        if not isinstance(row, Mapping):
            raise RunConfigContractError("invalid_format", path)
        thawed = _thaw_strict_json(row, path)
        chunks.append(_safe_canonical_json_bytes(thawed, path) + b"\n")
    return b"".join(chunks)


def _file_sort_key(entry: Any) -> tuple[int, str]:
    path_val = _extract_sort_key(entry, ("path",), "manifest.files")[0]
    if not isinstance(path_val, str):
        raise RunConfigContractError("invalid_format", "manifest.files.path")
    return (_FILE_ORDER.get(path_val, len(_FILE_ORDER)), path_val)


def _canonicalize_manifest(manifest: Row) -> Row:
    if not isinstance(manifest, Mapping):
        raise RunConfigContractError("invalid_format", "manifest")
    copy_manifest = _thaw_strict_json(manifest, "manifest")
    watermarks = copy_manifest.get("stream_watermarks")
    if isinstance(watermarks, list):
        copy_manifest["stream_watermarks"] = _safe_sort(
            watermarks,
            lambda item: _extract_sort_key(
                item,
                ("cell_id", "producer_id", "stream_id"),
                "manifest.stream_watermarks",
            ),
            "manifest.stream_watermarks",
        )
    changed = copy_manifest.get("changed_cell_ids")
    if isinstance(changed, list):
        copy_manifest["changed_cell_ids"] = _safe_sort(
            changed, lambda item: item, "manifest.changed_cell_ids"
        )
    files = copy_manifest.get("files")
    if isinstance(files, list):
        copy_manifest["files"] = _safe_sort(
            files, _file_sort_key, "manifest.files"
        )
    return freeze_row(copy_manifest)


def sort_pack(pack: Pack) -> Pack:
    """Return a copy of ``pack`` with all seven tables in canonical order."""
    if not isinstance(pack, Pack):
        raise RunConfigContractError("invalid_format", "pack")
    return Pack(
        manifest=_canonicalize_manifest(pack.manifest),
        scenarios=tuple(
            _safe_sort(pack.scenarios, scenario_sort_key, "scenarios")
        ),
        turns=tuple(_safe_sort(pack.turns, turn_sort_key, "turns")),
        runs=tuple(_safe_sort(pack.runs, run_sort_key, "runs")),
        stages=tuple(_safe_sort(pack.stages, stage_sort_key, "stages")),
        work_units=tuple(
            _safe_sort(pack.work_units, work_unit_sort_key, "work_units")
        ),
        attempts=tuple(
            _safe_sort(pack.attempts, attempt_sort_key, "attempts")
        ),
        events=tuple(_safe_sort(pack.events, event_sort_key, "events")),
    )


def context_digest(items: Sequence[Any]) -> str:
    """Compute the canonical SHA-256 digest of an ordered context list."""
    if not _is_sequence(items):
        raise RunConfigContractError("invalid_format", "context")
    thawed = _thaw_strict_json(list(items), "context")
    return _safe_canonical_sha256(thawed, "context")


def input_digest(visible: Row) -> str:
    """Compute the §8.4 ``input_digest`` over the closed 4-key visible view."""
    if not isinstance(visible, Mapping):
        raise RunConfigContractError("invalid_format", "input")
    thawed = _thaw_strict_json(visible, "input")
    keys = set(thawed.keys())
    missing = sorted(_INPUT_KEYS - keys)
    if missing:
        raise RunConfigContractError("invalid_format", f"input.{missing[0]}")
    extra = sorted(keys - _INPUT_KEYS)
    if extra:
        token = _safe_key_token(extra[0])
        raise RunConfigContractError("invalid_format", f"input.{token}")

    question = _require_non_empty_str(thawed["question"], "input.question")
    raw_materials = thawed["materials"]
    if not _is_sequence(raw_materials):
        raise RunConfigContractError("invalid_format", "input.materials")
    materials = [
        _require_sha256(item, f"input.materials[{idx}]")
        for idx, item in enumerate(raw_materials)
    ]
    snapshot = thawed["evidence_snapshot"]
    if snapshot is not None:
        snapshot = _require_sha256(snapshot, "input.evidence_snapshot")
    ctx = _require_sha256(thawed["context_digest"], "input.context_digest")
    return _safe_canonical_sha256(
        {
            "question": question,
            "materials": materials,
            "evidence_snapshot": snapshot,
            "context_digest": ctx,
        },
        "input",
    )


def stage_section_digest(
    boundary: str, ordered_input_digests: Sequence[str]
) -> str:
    """Compute the §8.4 stage section digest preserving boundary and order."""
    clean_boundary = _require_non_empty_str(boundary, "stage_section.boundary")
    if not _is_sequence(ordered_input_digests):
        raise RunConfigContractError(
            "invalid_format", "stage_section.ordered_input_digests"
        )
    digests = [
        _require_sha256(item, f"stage_section.ordered_input_digests[{idx}]")
        for idx, item in enumerate(ordered_input_digests)
    ]
    return _safe_canonical_sha256(
        {"boundary": clean_boundary, "ordered_input_digests": digests},
        "stage_section",
    )


def prompt_templates_digest(templates: Sequence[Mapping[str, Any]]) -> str:
    """Compute the ordered SHA-256 digest of workflow prompt template refs."""
    if not _is_sequence(templates):
        raise RunConfigContractError("invalid_format", "prompt_templates")
    ordered: list[dict[str, str]] = []
    for idx, entry in enumerate(templates):
        path = f"prompt_templates[{idx}]"
        if not isinstance(entry, Mapping):
            raise RunConfigContractError("invalid_format", path)
        thawed = _thaw_strict_json(entry, path)
        if set(thawed.keys()) != _TEMPLATE_KEYS:
            raise RunConfigContractError("invalid_format", path)
        ordered.append(
            {
                "template_id": _require_id(
                    thawed["template_id"], f"{path}.template_id"
                ),
                "sha256": _require_sha256(thawed["sha256"], f"{path}.sha256"),
            }
        )
    return _safe_canonical_sha256(ordered, "prompt_templates")


def assigned_cell_set_digest(cell_ids: Sequence[str]) -> str:
    """Compute the canonical digest over a unique sorted assigned cell set."""
    if not _is_sequence(cell_ids):
        raise RunConfigContractError("invalid_format", "assigned_cell_ids")
    seen: set[str] = set()
    validated: list[str] = []
    for idx, cid in enumerate(cell_ids):
        clean_id = _require_id(cid, f"assigned_cell_ids[{idx}]")
        if clean_id in seen:
            raise RunConfigContractError(
                "duplicate_key", f"assigned_cell_ids[{idx}]"
            )
        seen.add(clean_id)
        validated.append(clean_id)
    return _safe_canonical_sha256(sorted(validated), "assigned_cell_ids")


def _validate_model(
    model_cls: type[BaseModel], data: dict[str, Any], prefix: str
) -> dict[str, Any]:
    try:
        model = model_cls.model_validate(data)
    except ValidationError as exc:
        err_loc = exc.errors()[0]["loc"]
        path = _format_error_path(prefix, err_loc)
        raise RunConfigContractError("invalid_format", path) from None
    return model.model_dump(mode="python")


def _validate_run(
    run: Row, *, optional_digests: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(run, Mapping):
        raise RunConfigContractError("invalid_format", "run")
    thawed = _thaw_strict_json(run, "run")
    for key in optional_digests:
        if key not in thawed:
            thawed[key] = _PLACEHOLDER_SHA
    return _validate_model(RunRecordV1, thawed, "run")


def _classify_child(child: Any, idx: int) -> str:
    if not isinstance(child, Mapping):
        raise RunConfigContractError("invalid_format", f"children[{idx}]")
    flags = (
        ("stages", "stage_key" in child),
        ("work_units", "unit_index" in child and "attempt_no" not in child),
        ("attempts", "attempt_no" in child and "dispatch_id" in child),
        ("events", "event_id" in child and "seq" in child),
    )
    matched = [name for name, present in flags if present]
    if len(matched) != 1:
        raise RunConfigContractError("invalid_format", f"children[{idx}]")
    return matched[0]


def _check_child_ownership(
    run: Mapping[str, Any],
    child: Mapping[str, Any],
    kind: str,
    path: str,
) -> None:
    for field in ("experiment_id", "cell_id", "run_id"):
        if child[field] != run[field]:
            raise RunConfigContractError("parent_mismatch", f"{path}.{field}")
    if kind == "events":
        if child["subject_kind"] in ("scenario", "turn"):
            raise RunConfigContractError(
                "parent_mismatch", f"{path}.subject_kind"
            )
        return
    for field in _RUN_PARENT_FIELDS:
        if child[field] != run[field]:
            raise RunConfigContractError("parent_mismatch", f"{path}.{field}")


def _partition_children(
    run: Mapping[str, Any], children: Rows
) -> _PartitionedChildren:
    if not _is_sequence(children):
        raise RunConfigContractError("invalid_format", "children")
    buckets: dict[str, list[tuple[int, dict[str, Any]]]] = {
        "stages": [],
        "work_units": [],
        "attempts": [],
        "events": [],
    }
    for idx, raw_child in enumerate(children):
        path = f"children[{idx}]"
        thawed = _thaw_strict_json(raw_child, path)
        kind = _classify_child(thawed, idx)
        validated = _validate_model(_CHILD_MODELS[kind], thawed, path)
        _check_child_ownership(run, validated, kind, path)
        buckets[kind].append((idx, validated))
    return _PartitionedChildren(
        stages=buckets["stages"],
        work_units=buckets["work_units"],
        attempts=buckets["attempts"],
        events=buckets["events"],
    )


def _project_stage_policy(
    stage: Mapping[str, Any], idx: int
) -> dict[str, Any]:
    path = f"children[{idx}]"
    perms = stage["tool_permissions"]
    retry = stage["retry_policy"]
    return {
        "evidence_access_digest": stage["evidence_access_digest"],
        "prompt_digest": stage["prompt_digest"],
        "tool_permissions": None if perms is None else sorted(set(perms)),
        "network_access": stage["network_access"],
        "network_allowlist_digest": stage["network_allowlist_digest"],
        "retry_policy": (
            None
            if retry is None
            else _project_mapping(retry, _RETRY_KEYS, f"{path}.retry_policy")
        ),
        "cache_policy": stage["cache_policy"],
        "dedup_policy": stage["dedup_policy"],
        "retrieval_policy": stage["retrieval_policy"],
        "internal_rerank_policy": stage["internal_rerank_policy"],
        "external_rerank_policy": stage["external_rerank_policy"],
        "non_target_service_config_digest": stage[
            "non_target_service_config_digest"
        ],
    }


def _project_attempt_variant(
    attempt: Mapping[str, Any], idx: int
) -> dict[str, Any]:
    path = f"children[{idx}]"
    gen = attempt["generation_params"]
    projected_gen: dict[str, Any] | None = None
    if gen is not None:
        projected_gen = _project_mapping(
            gen, _GEN_PARAM_KEYS, f"{path}.generation_params"
        )
        projected_gen["missing_evidence_reasons"] = sorted(
            set(projected_gen["missing_evidence_reasons"])
        )
    return {
        "call_category": attempt["call_category"],
        "bound_model": attempt["bound_model"],
        "deployment_verified_version": attempt["deployment_verified_version"],
        "retrieval_mode": attempt["retrieval_mode"],
        "retrieval_scope_digest": attempt["retrieval_scope_digest"],
        "internal_rerank": _project_mapping(
            attempt["internal_rerank"], _RERANK_KEYS, f"{path}.internal_rerank"
        ),
        "external_rerank": _project_mapping(
            attempt["external_rerank"], _RERANK_KEYS, f"{path}.external_rerank"
        ),
        "service_version": attempt["service_version"],
        "data_snapshot_version": attempt["data_snapshot_version"],
        "generation_params": projected_gen,
        "policy_deviation_codes": sorted(
            set(attempt["policy_deviation_codes"])
        ),
    }


def _index_units_for_stages(
    work_units: Sequence[tuple[int, dict[str, Any]]],
    stage_by_id: Mapping[str, dict[str, Any]],
) -> dict[str, str]:
    unit_to_stage: dict[str, str] = {}
    for idx, unit in work_units:
        path = f"children[{idx}]"
        stage_id = unit["stage_id"]
        parent_stage = stage_by_id.get(stage_id)
        if parent_stage is None:
            raise RunConfigContractError("orphan_record", f"{path}.stage_id")
        for field in ("stage_order", "stage_entry_seq"):
            if unit[field] != parent_stage[field]:
                raise RunConfigContractError(
                    "parent_mismatch", f"{path}.{field}"
                )
        unit_id = unit["work_unit_id"]
        if unit_id in unit_to_stage:
            raise RunConfigContractError(
                "duplicate_key", f"{path}.work_unit_id"
            )
        unit_to_stage[unit_id] = stage_id
    return unit_to_stage


def _index_stages_and_units(part: _PartitionedChildren) -> _StageIndex:
    groups: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]] = {}
    stage_by_id: dict[str, dict[str, Any]] = {}
    stage_to_group: dict[str, tuple[int, str]] = {}
    order_by_key: dict[str, int] = {}
    for idx, stage in part.stages:
        path = f"children[{idx}]"
        stage_id = stage["stage_id"]
        if stage_id in stage_by_id:
            raise RunConfigContractError("duplicate_key", f"{path}.stage_id")
        order = stage["stage_order"]
        stage_key = stage["stage_key"]
        prev_order = order_by_key.get(stage_key)
        if prev_order is not None and prev_order != order:
            raise RunConfigContractError(
                "parent_mismatch", f"{path}.stage_order"
            )
        order_by_key[stage_key] = order
        gkey = (order, stage_key)
        stage_by_id[stage_id] = stage
        stage_to_group[stage_id] = gkey
        groups.setdefault(gkey, []).append((idx, stage))

    return _StageIndex(
        groups=groups,
        stage_by_id=stage_by_id,
        stage_to_group=stage_to_group,
        unit_to_stage=_index_units_for_stages(part.work_units, stage_by_id),
    )


def _collect_attempt_variants(
    part: _PartitionedChildren, index: _StageIndex
) -> dict[tuple[int, str], dict[str, list[dict[str, Any]]]]:
    by_group_role: dict[tuple[int, str], dict[str, list[dict[str, Any]]]] = {}
    for idx, attempt in part.attempts:
        path = f"children[{idx}]"
        stage_id = attempt["stage_id"]
        gkey = index.stage_to_group.get(stage_id)
        if gkey is None:
            raise RunConfigContractError("orphan_record", f"{path}.stage_id")
        unit_id = attempt["work_unit_id"]
        owner_stage = index.unit_to_stage.get(unit_id)
        if owner_stage is None:
            raise RunConfigContractError(
                "orphan_record", f"{path}.work_unit_id"
            )
        if owner_stage != stage_id:
            raise RunConfigContractError("parent_mismatch", f"{path}.stage_id")
        variant = _project_attempt_variant(attempt, idx)
        by_group_role.setdefault(gkey, {}).setdefault(
            attempt["role_key"], []
        ).append(variant)
    return by_group_role


def _collect_hit_roles(
    part: _PartitionedChildren, index: _StageIndex
) -> dict[tuple[int, str], set[str]]:
    hit_roles: dict[tuple[int, str], set[str]] = {}
    for idx, event in part.events:
        if event["event_type"] not in _HIT_EVENT_TYPES:
            continue
        path = f"children[{idx}]"
        subject_kind = event["subject_kind"]
        subject_id = event["subject_id"]
        if subject_kind == "stage":
            gkey = index.stage_to_group.get(subject_id)
        elif subject_kind == "work_unit":
            stage_id = index.unit_to_stage.get(subject_id)
            gkey = None if stage_id is None else index.stage_to_group[stage_id]
        else:
            raise RunConfigContractError(
                "parent_mismatch", f"{path}.subject_kind"
            )
        if gkey is None:
            raise RunConfigContractError("orphan_record", f"{path}.subject_id")
        hit_roles.setdefault(gkey, set()).add(event["role_key"])
    return hit_roles


def _build_stage_config(
    gkey: tuple[int, str],
    group_stages: Sequence[tuple[int, dict[str, Any]]],
    role_attempts: Mapping[str, list[dict[str, Any]]],
    hit_only_candidates: set[str],
) -> dict[str, Any]:
    reachability_set: set[str] = set()
    policies: list[dict[str, Any]] = []
    for idx, stage in group_stages:
        reachability_set.add(_STAGE_REACHABILITY[stage["stage_status"]])
        policies.append(_project_stage_policy(stage, idx))

    role_entries: list[dict[str, Any]] = []
    for role_key in sorted(set(role_attempts) | hit_only_candidates):
        if role_key in role_attempts:
            variants = _dedup_sort_variants(
                role_attempts[role_key], "attempts"
            )
        else:
            variants = [{"execution_source": "hit_only"}]
        role_entries.append({"role_key": role_key, "variants": variants})

    return {
        "stage_order": gkey[0],
        "stage_key": gkey[1],
        "reachability": sorted(reachability_set),
        "policy_variants": _dedup_sort_variants(policies, "stages"),
        "role_variants": role_entries,
    }


def effective_config_digest(run: Row, children: Rows) -> str:
    """Compute the §8.4 5-key ``effective_config_digest`` for one run."""
    clean_run = _validate_run(
        run, optional_digests=("effective_config_digest", "run_receipt_digest")
    )
    part = _partition_children(clean_run, children)
    index = _index_stages_and_units(part)
    by_group_role = _collect_attempt_variants(part, index)
    hit_roles = _collect_hit_roles(part, index)
    stage_configs = [
        _build_stage_config(
            gkey,
            index.groups[gkey],
            by_group_role.get(gkey, {}),
            hit_roles.get(gkey, set()),
        )
        for gkey in sorted(index.groups)
    ]
    payload = {
        "workflow_profile": clean_run["workflow_profile"],
        "workflow_version": clean_run["workflow_version"],
        "evidence_mode": clean_run["evidence_mode"],
        "budget_policy": _project_mapping(
            clean_run["budget_policy"], _BUDGET_KEYS, "run.budget_policy"
        ),
        "stage_configs": stage_configs,
    }
    return _safe_canonical_sha256(payload, "effective_config")


def run_receipt_digest(run: Row, children: Rows) -> str:
    """Compute the §8.4 ``run_receipt_digest`` over a run and its children."""
    clean_run = _validate_run(run, optional_digests=("run_receipt_digest",))
    part = _partition_children(clean_run, children)
    run_body = {
        key: val
        for key, val in clean_run.items()
        if key != "run_receipt_digest"
    }
    payload = {
        "run": run_body,
        "stages": _safe_sort(
            [row for _, row in part.stages], stage_sort_key, "stages"
        ),
        "work_units": _safe_sort(
            [row for _, row in part.work_units],
            work_unit_sort_key,
            "work_units",
        ),
        "attempts": _safe_sort(
            [row for _, row in part.attempts], attempt_sort_key, "attempts"
        ),
        "events": _safe_sort(
            [row for _, row in part.events], event_sort_key, "events"
        ),
    }
    return _safe_canonical_sha256(payload, "run_receipt")

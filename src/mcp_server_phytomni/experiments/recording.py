# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared C5 execution context, witness protocol, and in-memory recorder.

Provides the narrow recording, validation, and layered fact-assembly
foundation reused across C5 execution modules without coupling runners to
storage backends.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import (
    Any,
    Final,
    Literal,
    NoReturn,
    NotRequired,
    Protocol,
    Required,
    TypedDict,
    TypeGuard,
    Unpack,
)

from mcp_server_phytomni.contracts.bot_run_config import (
    COMMIT_SHA_PATTERN,
    ID_PATTERN,
    REASON_CODE_PATTERN,
    RECORD_KINDS,
    SCHEMA_VERSION,
    SHA256_PATTERN,
    TIMESTAMP_PATTERN,
    Row,
    Rows,
    RunConfigContractError,
    freeze_row,
    parse_record,
)
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
)

from ._intervention_store import InterventionRegistry
from ._recording_units import (
    ReviewSelectionSummary,
    SelectedUnitOutput,
    UnitExpectationRegistry,
)

__all__ = [
    "FORBIDDEN_PROJECTION_KEYS",
    "PROJECTION_PROTOCOL_VERSION",
    "TABLE_KINDS",
    "CellExecutor",
    "ExecutionFailedError",
    "ExperimentError",
    "Recorder",
    "ReviewSelectionSummary",
    "RunContext",
    "SelectedUnitOutput",
    "SnapshotOptions",
    "WitnessSink",
    "WorkspaceSink",
]

PROJECTION_PROTOCOL_VERSION: Final[str] = "c5-plan-v1"
TABLE_KINDS: Final[tuple[str, ...]] = RECORD_KINDS[1:]
_TABLE_KIND_SET: Final[frozenset[str]] = frozenset(TABLE_KINDS)


def word_set(text: str) -> frozenset[str]:
    """Return a frozenset of whitespace-separated tokens from ``text``."""
    return frozenset(text.split())


def null_fields(names: str) -> dict[str, None]:
    """Return a dict mapping whitespace-separated field names to ``None``."""
    return dict.fromkeys(names.split())


FORBIDDEN_PROJECTION_KEYS: Final[frozenset[str]] = word_set(
    "arm_a_id arm_b_id arm_label_private blind_key comparison_id comparisons "
    "evaluation_labels evaluation_protocol gold ground_truth judgments "
    "left_cell_id partner_cell_id planned_cell_pairs reviewers right_cell_id "
    "rubric scores standard_answer verdicts"
)
_PATTERNS: Final[dict[str, tuple[re.Pattern[str], str]]] = {
    "id": (re.compile(ID_PATTERN), "invalid_id"),
    "reason": (re.compile(REASON_CODE_PATTERN), "invalid_format"),
    "sha256": (re.compile(SHA256_PATTERN), "invalid_sha256"),
    "commit": (re.compile(COMMIT_SHA_PATTERN), "invalid_commit_sha"),
    "ts": (re.compile(TIMESTAMP_PATTERN), "invalid_timestamp"),
}
_SNAPSHOT_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id batch_id plan_digest projection_digest assigned_cell_ids"
)
_SNAPSHOT_ALL: Final[frozenset[str]] = _SNAPSHOT_REQUIRED | word_set(
    "batch_revision prior_manifest_sha256 prior_observation_manifest_sha256 "
    "revision_reason revision_evidence_refs changed_cell_ids"
)


class ExperimentError(ValueError):
    """Sanitized C5 experiment error carrying only a stable code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


class ExecutionFailedError(RuntimeError):
    """Sanitized executor failure carrying an optional safe reason code."""

    def __init__(
        self,
        error_code: str = "execution_failed",
        *,
        dispatch_confirmation: str = "confirmed_sent",
    ) -> None:
        super().__init__(error_code)
        self.error_code = error_code
        self.dispatch_confirmation = dispatch_confirmation


def fail(code: str, path: str) -> NoReturn:
    """Raise a sanitized ``ExperimentError`` with cause suppressed."""
    raise ExperimentError(code, path) from None


def is_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    """Return True when ``value`` is a non-string/bytes sequence."""
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def is_collection(value: Any) -> TypeGuard[Collection[Any]]:
    """Return True when ``value`` is a non-str/bytes/Mapping collection."""
    return isinstance(value, Collection) and not isinstance(
        value, (str, bytes, bytearray, Mapping)
    )


def validate_option_keys(
    options: Mapping[str, Any],
    *,
    required: frozenset[str],
    allowed: frozenset[str],
    prefix: str,
) -> None:
    """Verify closed keyword-option maps without echoing unknown keys."""
    for key in sorted(required):
        if key not in options:
            fail("missing_field", f"{prefix}.{key}")
    for key in options:
        if key not in allowed:
            fail("unexpected_field", f"{prefix}.<key>")


def require_token(value: Any, kind: str, path: str) -> str:
    """Validate string ``value`` against a named contract token pattern."""
    pat, code = _PATTERNS[kind]
    if not isinstance(value, str) or not pat.fullmatch(value):
        fail(code, path)
    if kind == "ts":
        try:
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
        except ValueError:
            fail(code, path)
    return value


def require_bool(value: Any, path: str) -> bool:
    """Require a strict Python ``bool`` without coercion."""
    if not isinstance(value, bool):
        fail("invalid_type", path)
    return value


def require_int(value: Any, path: str, *, minimum: int = 0) -> int:
    """Require a non-boolean integer satisfying ``value >= minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        fail("invalid_type", path)
    if value < minimum:
        fail("invalid_value", path)
    return value


def require_str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    """Require a string value (non-empty unless ``allow_empty`` is True)."""
    if not isinstance(value, str):
        fail("invalid_type", path)
    if not allow_empty and not value:
        fail("invalid_value", path)
    return value


def thaw_strict_json(value: Any, path: str) -> Any:
    """Thaw a JSON-like value, rejecting non-finite floats and bad keys."""
    if isinstance(value, Mapping):
        plain: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                fail("invalid_type", path)
            plain[key] = thaw_strict_json(item, path)
        return plain
    if isinstance(value, (list, tuple)):
        return [thaw_strict_json(item, path) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            fail("invalid_value", path)
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    fail("invalid_type", path)


def encode_canonical_json(value: Any, path: str) -> bytes:
    """Encode ``value`` as canonical UTF-8 JSON bytes or raise safe error."""
    try:
        return canonical_json_bytes(value)
    except (CanonicalJsonError, TypeError):
        fail("invalid_format", path)


def hash_canonical_json(value: Any, path: str) -> str:
    """Return canonical SHA-256 hex digest of ``value`` or raise safe error."""
    return hashlib.sha256(encode_canonical_json(value, path)).hexdigest()


def require_id_list(
    value: Any, path: str, *, unique: bool = False
) -> list[str]:
    """Validate a sequence of contract identifiers."""
    if not is_sequence(value):
        fail("invalid_type", path)
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        cid = require_token(item, "id", f"{path}[{idx}]")
        if unique and cid in seen:
            fail("duplicate_key", f"{path}[{idx}]")
        seen.add(cid)
        out.append(cid)
    return out


def derive_scoped_id(prefix: str, cell_id: str, suffix: str = "") -> str:
    """Derive a deterministic schema-valid identifier scoped to ``cell_id``."""
    candidate = f"{prefix}-{cell_id}{suffix}"
    if len(candidate) <= 128:
        return require_token(candidate, "id", "cell.cell_id")
    short = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:24]
    return require_token(f"{prefix}-{short}{suffix}", "id", "cell.cell_id")


def opt_token(value: Any, kind: str, path: str) -> str | None:
    """Validate optional string token, preserving ``None`` verbatim."""
    return None if value is None else require_token(value, kind, path)


def opt_mapping(value: Any, path: str) -> dict[str, Any] | None:
    """Validate optional JSON mapping, preserving ``None`` verbatim."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        fail("invalid_type", path)
    return thaw_strict_json(value, path)


def _valid_stream(cid: Any, pid: Any, sid: Any) -> tuple[str, str, str]:
    return (
        require_token(cid, "id", "stream_watermarks.cell_id"),
        require_token(pid, "id", "stream_watermarks.producer_id"),
        require_token(sid, "id", "stream_watermarks.stream_id"),
    )


def _claim_owner(
    owners: dict[str, tuple[str, str]],
    key: tuple[str, str, str],
    path: str,
) -> None:
    cid, pid, sid = key
    owner = owners.get(sid)
    if owner is not None and owner != (cid, pid):
        fail("cross_cell_stream", path)
    owners[sid] = (cid, pid)


def _ev_stream_key(row: Row) -> tuple[str, str, str]:
    return (
        str(row["cell_id"]),
        str(row["producer_id"]),
        str(row["stream_id"]),
    )


def extract_revision_fields(
    source: Mapping[str, Any], p: str
) -> dict[str, Any]:
    """Validate batch revision metadata shared by snapshots and manifests."""
    opt = (
        ("prior_manifest_sha256", "sha256"),
        ("prior_observation_manifest_sha256", "sha256"),
        ("revision_reason", "reason"),
    )
    refs = require_id_list(
        source.get("revision_evidence_refs", ()),
        f"{p}.revision_evidence_refs",
    )
    changed = sorted(
        require_id_list(
            source.get("changed_cell_ids", ()),
            f"{p}.changed_cell_ids",
            unique=True,
        )
    )
    return {
        "batch_revision": require_int(
            source.get("batch_revision", 1), f"{p}.batch_revision", minimum=1
        ),
        "revision_evidence_refs": refs,
        "changed_cell_ids": changed,
        **{k: opt_token(source.get(k), t, f"{p}.{k}") for k, t in opt},
    }


class WitnessSink(Protocol):
    """Independent outbound sending-boundary observer protocol."""

    def register_stream(self, stream: Row) -> None:
        """Register or advance one cell-scoped stream on the witness."""
        ...

    def record_dispatch(self, dispatch: Row) -> None:
        """Record one outbound dispatch observed at the sending boundary."""
        ...

    def close_boundary(self, cutoff: Row) -> Row:
        """Close the witness boundary and return receipt reference/digest."""
        ...


class WorkspaceSink(Protocol):
    """Narrow persistence protocol binding ``Recorder`` facts to Workspace."""

    def record_facts(
        self,
        facts: Sequence[tuple[str, Row]],
        *,
        streams: Sequence[tuple[str, str, str]] = (),
    ) -> None:
        """Atomically persist validated C5 table facts and streams."""
        ...

    def commit_unit(
        self,
        unit: Row,
        checkpoint: Row,
        *,
        material_grant: Row | None = None,
    ) -> None:
        """Atomically commit a verified work unit and checkpoint."""
        ...


class SnapshotOptions(TypedDict):
    """Keyword arguments accepted by ``Recorder.snapshot``."""

    experiment_id: Required[str]
    batch_id: Required[str]
    plan_digest: Required[str]
    projection_digest: Required[str]
    assigned_cell_ids: Required[Sequence[str]]
    batch_revision: NotRequired[int]
    prior_manifest_sha256: NotRequired[str | None]
    prior_observation_manifest_sha256: NotRequired[str | None]
    revision_reason: NotRequired[str | None]
    revision_evidence_refs: NotRequired[Sequence[str]]
    changed_cell_ids: NotRequired[Sequence[str]]


MATERIAL_REF_RE: Final[re.Pattern[str]] = re.compile(r"^mat-[a-f0-9]{32}$")
_OPAQUE_MATERIAL_REF_KEYS: Final[frozenset[str]] = word_set(
    "material_ref sha256 size_bytes owner_id purpose scope_mode stage_key "
    "experiment_id valid_from_ts expires_at"
)
_RECORDER_SCOPES: Final[frozenset[str]] = word_set(
    "formal exploratory business"
)


def parse_opaque_material_ref(raw: Any) -> dict[str, Any]:
    """Strictly validate an opaque material reference mapping."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "material")
    validate_option_keys(
        raw,
        required=_OPAQUE_MATERIAL_REF_KEYS,
        allowed=_OPAQUE_MATERIAL_REF_KEYS,
        prefix="material",
    )
    mat_ref = raw["material_ref"]
    if not isinstance(mat_ref, str) or not MATERIAL_REF_RE.fullmatch(mat_ref):
        fail("invalid_id", "material.material_ref")
    scope_mode = raw["scope_mode"]
    if not isinstance(scope_mode, str) or scope_mode not in (
        "formal",
        "exploratory",
    ):
        fail("invalid_scope_mode", "material.scope_mode")
    valid_from = require_token(
        raw["valid_from_ts"], "ts", "material.valid_from_ts"
    )
    expires_at = require_token(raw["expires_at"], "ts", "material.expires_at")
    if valid_from >= expires_at:
        fail("invalid_validity_window", "material.expires_at")
    return {
        "material_ref": mat_ref,
        "sha256": require_token(raw["sha256"], "sha256", "material.sha256"),
        "size_bytes": require_int(
            raw["size_bytes"], "material.size_bytes", minimum=0
        ),
        "owner_id": require_token(raw["owner_id"], "id", "material.owner_id"),
        "purpose": require_token(raw["purpose"], "id", "material.purpose"),
        "scope_mode": scope_mode,
        "stage_key": require_token(
            raw["stage_key"], "id", "material.stage_key"
        ),
        "experiment_id": opt_token(
            raw["experiment_id"], "id", "material.experiment_id"
        ),
        "valid_from_ts": valid_from,
        "expires_at": expires_at,
    }


@dataclass(slots=True)
class _RecorderBindings:
    """Optional workspace, scope boundary, and opaque material bindings."""

    workspace: WorkspaceSink | None
    scope_mode: Literal["formal", "exploratory", "business"]
    allowed_stages: frozenset[str]
    materials: dict[str, Row]
    stage_keys: dict[tuple[str, str, str], str]


class Recorder:
    """Strict C5 fact recorder with optional workspace persistence."""

    def __init__(
        self,
        *,
        workspace: WorkspaceSink | None = None,
        scope_mode: Literal["formal", "exploratory", "business"] = "formal",
        allowed_stages: Collection[str] | None = None,
    ) -> None:
        if scope_mode not in _RECORDER_SCOPES:
            fail("invalid_scope_mode", "recorder.scope_mode")
        if scope_mode == "business" and workspace is not None:
            fail("business_write_forbidden", "recorder.workspace")
        stages: frozenset[str] = frozenset()
        if allowed_stages is not None:
            if not is_collection(allowed_stages):
                fail("invalid_type", "recorder.allowed_stages")
            stages = frozenset(
                require_token(item, "id", f"recorder.allowed_stages[{idx}]")
                for idx, item in enumerate(allowed_stages)
            )
        if scope_mode == "exploratory" and not stages:
            fail("missing_field", "recorder.allowed_stages")
        self._records: dict[str, list[Row]] = {k: [] for k in TABLE_KINDS}
        self._stream_owner: dict[str, tuple[str, str]] = {}
        self._stream_watermarks: dict[tuple[str, str, str], int] = {}
        self._stream_issued: dict[tuple[str, str, str], int] = {}
        self._units = UnitExpectationRegistry(fail_fn=fail)
        self.replay_store = InterventionRegistry(
            fail_fn=fail, require_writable=self._require_writable_scope
        )
        self._bindings = _RecorderBindings(
            workspace=workspace,
            scope_mode=scope_mode,
            allowed_stages=stages,
            materials={},
            stage_keys={},
        )

    def _require_writable_scope(self, stage_key: str | None = None) -> None:
        """Block experimental writes in business scope or unlisted stages."""
        if self._bindings.scope_mode == "business":
            fail("business_write_forbidden", "recorder.scope_mode")
        if (
            stage_key is not None
            and self._bindings.scope_mode == "exploratory"
            and stage_key not in self._bindings.allowed_stages
        ):
            fail("stage_not_authorized", "recorder.stage_key")

    def _update_stream(
        self, key: tuple[str, str, str], seq: int, path: str
    ) -> None:
        _claim_owner(self._stream_owner, key, path)
        self._stream_watermarks[key] = max(
            self._stream_watermarks.get(key, 0), seq
        )
        self._stream_issued[key] = max(self._stream_issued.get(key, 0), seq)

    def _parse_fact(self, raw_kind: Any, raw_record: Any) -> tuple[str, Row]:
        if not isinstance(raw_kind, str) or raw_kind not in _TABLE_KIND_SET:
            fail("invalid_format", "fact.kind")
        if not isinstance(raw_record, Mapping):
            fail("invalid_format", f"fact.{raw_kind}")
        if (
            self._bindings.scope_mode == "exploratory"
            and raw_kind == "stages"
            and "stage_key" in raw_record
        ):
            stage_key = require_token(
                raw_record["stage_key"], "id", "stages.stage_key"
            )
            self._require_writable_scope(stage_key)
        encoded = encode_canonical_json(
            thaw_strict_json(raw_record, raw_kind), raw_kind
        )
        try:
            return raw_kind, parse_record(raw_kind, encoded)
        except RunConfigContractError as exc:
            fail(exc.code, exc.path)

    def _verify_exploratory_stages(
        self, parsed_rows: Sequence[tuple[str, Row]]
    ) -> dict[tuple[str, str, str], str]:
        """Enforce exploratory stage allowlist across staged fact batches."""
        stage_keys = dict(self._bindings.stage_keys)
        for kind, parsed in parsed_rows:
            if kind == "stages":
                stage_key = str(parsed["stage_key"])
                self._require_writable_scope(stage_key)
                s_ref = (
                    str(parsed["cell_id"]),
                    str(parsed["run_id"]),
                    str(parsed["stage_id"]),
                )
                stage_keys[s_ref] = stage_key
        if self._bindings.scope_mode == "exploratory":
            for kind, parsed in parsed_rows:
                if kind in ("work_units", "attempts"):
                    s_ref = (
                        str(parsed["cell_id"]),
                        str(parsed["run_id"]),
                        str(parsed["stage_id"]),
                    )
                    resolved = stage_keys.get(s_ref)
                    if resolved is not None:
                        self._require_writable_scope(resolved)
                    elif self._bindings.workspace is None:
                        fail("stage_not_authorized", "recorder.stage_key")
        return stage_keys

    def register_stream(
        self,
        *,
        cell_id: str,
        producer_id: str,
        stream_id: str,
        last_seq: int = 0,
    ) -> None:
        """Register a cell-scoped stream and advance its watermark."""
        self._require_writable_scope()
        self._update_stream(
            _valid_stream(cell_id, producer_id, stream_id),
            require_int(last_seq, "stream_watermarks.last_seq", minimum=0),
            "stream_watermarks.stream_id",
        )

    def peek_next_seq(
        self, *, cell_id: str, producer_id: str, stream_id: str
    ) -> int:
        """Preview the next 1-based sequence number without mutating state."""
        key = _valid_stream(cell_id, producer_id, stream_id)
        _claim_owner(
            dict(self._stream_owner), key, "stream_watermarks.stream_id"
        )
        return self._stream_issued.get(key, 0) + 1

    def next_seq(
        self, *, cell_id: str, producer_id: str, stream_id: str
    ) -> int:
        """Issue the next contiguous 1-based sequence number for a stream."""
        self._require_writable_scope()
        self.register_stream(
            cell_id=cell_id, producer_id=producer_id, stream_id=stream_id
        )
        key = (cell_id, producer_id, stream_id)
        nxt = self._stream_issued.get(key, 0) + 1
        self._stream_issued[key] = nxt
        return nxt

    def append_all(
        self,
        facts: Sequence[tuple[str, Mapping[str, Any]]],
        *,
        streams: Sequence[tuple[str, str, str]] = (),
    ) -> None:
        """Validate all facts and streams first, then commit atomically."""
        self._require_writable_scope()
        if not is_sequence(facts):
            fail("invalid_type", "facts")
        if not is_sequence(streams):
            fail("invalid_type", "streams")
        owners = dict(self._stream_owner)
        checked: list[tuple[str, str, str]] = []
        for item in streams:
            if not is_sequence(item) or len(item) != 3:
                fail("invalid_type", "streams")
            skey = _valid_stream(item[0], item[1], item[2])
            _claim_owner(owners, skey, "stream_watermarks.stream_id")
            checked.append(skey)
        parsed_rows: list[tuple[str, Row]] = []
        for item in facts:
            if not is_sequence(item) or len(item) != 2:
                fail("invalid_type", "facts")
            kind, parsed = self._parse_fact(item[0], item[1])
            if kind == "events":
                _claim_owner(
                    owners, _ev_stream_key(parsed), "events.stream_id"
                )
            parsed_rows.append((kind, parsed))
        stage_keys = self._verify_exploratory_stages(parsed_rows)
        if self._bindings.workspace is not None:
            self._bindings.workspace.record_facts(parsed_rows, streams=checked)
        self._bindings.stage_keys.update(stage_keys)
        for skey in checked:
            self._update_stream(skey, 0, "stream_watermarks.stream_id")
        for kind, parsed in parsed_rows:
            if kind == "events":
                self._update_stream(
                    _ev_stream_key(parsed),
                    int(parsed["seq"]),
                    "events.stream_id",
                )
            self._records[kind].append(parsed)

    def attach_material(self, ref: Row) -> Row:
        """Validate and bind one opaque material reference to this recorder."""
        self._require_writable_scope()
        parsed = parse_opaque_material_ref(ref)
        if parsed["scope_mode"] != self._bindings.scope_mode:
            fail("material_scope_mismatch", "material.scope_mode")
        self._require_writable_scope(str(parsed["stage_key"]))
        mat_id = str(parsed["material_ref"])
        frozen = freeze_row(parsed)
        existing = self._bindings.materials.get(mat_id)
        if existing is not None:
            if encode_canonical_json(
                thaw_strict_json(existing, "material"), "material"
            ) != encode_canonical_json(
                thaw_strict_json(frozen, "material"), "material"
            ):
                fail("key_conflict", "material.material_ref")
            return existing
        self._bindings.materials[mat_id] = frozen
        return frozen

    def material_refs(self) -> Rows:
        """Return immutable tuple of opaque material refs bound here."""
        return tuple(
            self._bindings.materials[key]
            for key in sorted(self._bindings.materials)
        )

    def commit_unit(
        self,
        unit: Row,
        checkpoint: Row,
        *,
        material_grant: Row | None = None,
    ) -> None:
        """Commit one verified work unit and checkpoint via bound workspace."""
        self._require_writable_scope()
        if not isinstance(unit, Mapping):
            fail("invalid_type", "unit")
        stage_key = require_token(
            unit.get("stage_key"), "id", "unit.stage_key"
        )
        self._require_writable_scope(stage_key)
        if self._bindings.workspace is None:
            fail("workspace_required", "recorder.workspace")
        self._bindings.workspace.commit_unit(
            unit, checkpoint, material_grant=material_grant
        )

    def expect_units(self, stage: Row, units: Rows) -> None:
        """Freeze expected work units for a logical stage before fan-out."""
        self._require_writable_scope()
        if isinstance(stage, Mapping) and "stage_key" in stage:
            self._require_writable_scope(
                require_token(stage["stage_key"], "id", "stage.stage_key")
            )
        self._units.expect_units(stage, units)

    def select_output(self, unit: Row, output: Row) -> None:
        """Record deterministic output selection for an expected work unit."""
        self._require_writable_scope()
        if isinstance(unit, Mapping):
            stage_id = opt_token(unit.get("stage_id"), "id", "unit.stage_id")
            if stage_id is not None:
                scope = (
                    opt_token(
                        unit.get("experiment_id"), "id", "unit.experiment_id"
                    )
                    or "",
                    opt_token(unit.get("cell_id"), "id", "unit.cell_id") or "",
                    opt_token(unit.get("run_id"), "id", "unit.run_id") or "",
                )
                s_key = self._units.stage_key_for(stage_id, scope=scope)
                if s_key is not None:
                    self._require_writable_scope(s_key)
        self._units.select_output(unit, output)

    def expected_units(
        self,
        stage_id: str,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Rows:
        """Return frozen expected units for ``stage_id`` sorted by index."""
        return self._units.expected_units(stage_id, scope=scope)

    def selected_outputs(
        self,
        stage_id: str,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Mapping[int, Row]:
        """Return selected unit outputs keyed by frozen ``unit_index``."""
        return self._units.selected_outputs(stage_id, scope=scope)

    def stage_unit_exports(
        self,
        stage_id: str,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Rows:
        """Export every expected unit for ``stage_id`` in frozen order."""
        return self._units.stage_unit_exports(stage_id, scope=scope)

    def stage_instances(
        self,
        stage_key: str | None = None,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Rows:
        """Return frozen stage expectation instances in entry order."""
        return self._units.stage_instances(stage_key, scope=scope)

    def review_selection_summary(
        self,
        *,
        revise_stage_id: str | None = None,
        scope: tuple[str, str, str] | None = None,
    ) -> ReviewSelectionSummary:
        """Build a frozen summary of Review chapter order and selections."""
        return self._units.review_selection_summary(
            revise_stage_id=revise_stage_id, scope=scope
        )

    def record_intervention_bindings(self, bindings: Rows) -> Rows:
        """Store validated intervention bindings for one cell."""
        return self.replay_store.record_bindings(bindings)

    def intervention_bindings(self, cell_id: str | None = None) -> Rows:
        """Return frozen intervention bindings recorded for ``cell_id``."""
        return self.replay_store.bindings_for(cell_id)

    def stage_replays(
        self, *, replay_kind: str | None = None, cell_id: str | None = None
    ) -> Rows:
        """Return segregated local or downstream stage replay records."""
        return self.replay_store.replays(
            replay_kind=replay_kind, cell_id=cell_id
        )

    def append(self, fact: Row, *, kind: str | None = None) -> None:
        """Strictly validate and store one C5 table record in memory."""
        if not isinstance(fact, Mapping):
            fail("invalid_format", "fact")
        if kind is None:
            if set(fact.keys()) != {"kind", "record"}:
                fail("invalid_format", "fact")
            raw_kind, raw_record = fact["kind"], fact["record"]
        else:
            raw_kind, raw_record = kind, fact
        self.append_all(((raw_kind, raw_record),))

    def records(self, kind: str) -> Rows:
        """Return an immutable tuple of recorded rows for ``kind``."""
        if kind not in _TABLE_KIND_SET:
            fail("invalid_format", "kind")
        return tuple(self._records[kind])

    def snapshot(self, **options: Unpack[SnapshotOptions]) -> Row:
        """Build a deeply frozen batch snapshot for read-only sealing."""
        validate_option_keys(
            options,
            required=_SNAPSHOT_REQUIRED,
            allowed=_SNAPSHOT_ALL,
            prefix="snapshot",
        )
        assigned_ids = sorted(
            require_id_list(
                options["assigned_cell_ids"],
                "snapshot.assigned_cell_ids",
                unique=True,
            )
        )
        wm_keys = ("cell_id", "producer_id", "stream_id", "last_seq")
        return freeze_row(
            {
                "schema_version": SCHEMA_VERSION,
                "experiment_id": require_token(
                    options["experiment_id"], "id", "snapshot.experiment_id"
                ),
                "batch_id": require_token(
                    options["batch_id"], "id", "snapshot.batch_id"
                ),
                "plan_digest": require_token(
                    options["plan_digest"], "sha256", "snapshot.plan_digest"
                ),
                "projection_digest": require_token(
                    options["projection_digest"],
                    "sha256",
                    "snapshot.projection_digest",
                ),
                **extract_revision_fields(options, "snapshot"),
                "assigned": [{"cell_id": cid} for cid in assigned_ids],
                "stream_watermarks": [
                    dict(zip(wm_keys, (*key, seq), strict=True))
                    for key, seq in sorted(self._stream_watermarks.items())
                ],
                **{kind: tuple(self._records[kind]) for kind in TABLE_KINDS},
            }
        )


type CellExecutor = Callable[[Row, RunContext], Awaitable[Row]]


@dataclass(frozen=True, slots=True)
class _RunContextCore:
    """Core required bindings for a C5 cell execution context."""

    projection: Row
    executor: CellExecutor
    recorder: Recorder
    clock: Callable[[], str]
    allowed_profiles: Mapping[str, Row]


@dataclass(frozen=True, slots=True)
class RunContext(_RunContextCore):
    """Immutable execution context created by a trusted C5 entry point."""

    observation_mode: Literal["synthetic", "observed"] = "synthetic"
    producer_id: str = "bot-runner"
    witness: WitnessSink | None = None
    prompt_resolver: Callable[[Row], str] | None = None

    def __post_init__(self) -> None:
        if self.observation_mode not in ("synthetic", "observed"):
            fail("invalid_value", "context.observation_mode")
        require_token(self.producer_id, "id", "context.producer_id")
        if not isinstance(self.allowed_profiles, Mapping):
            fail("invalid_type", "context.allowed_profiles")
        if not isinstance(self.projection, Mapping):
            fail("invalid_type", "context.projection")


@dataclass(frozen=True, slots=True)
class CellIds:
    """Deterministic contract identifiers for one single-turn cell run."""

    turn_id: str
    run_id: str
    bot_run_id: str
    stage_id: str
    work_unit_id: str
    call_id: str
    dispatch_id: str


@dataclass(frozen=True, slots=True)
class AttemptDispatch:
    """Dispatch-boundary status fields for one outbound attempt."""

    call_category: str
    counts_against_tool_budget: bool
    dispatch_confirmation: str
    outcome: str
    error_code: str | None


@dataclass(frozen=True, slots=True)
class AttemptOutcome(AttemptDispatch):
    """Sanitized execution outcome extracted from an executor call."""

    output_digest: str | None
    response_digest: str | None
    reported_model: str | None
    seed_verification: str
    usage: dict[str, Any]
    candidate_meta: tuple[str, int] | None = None


@dataclass(frozen=True, slots=True)
class CellExec:
    """Resolved projection entities bound for one cell execution."""

    cell: Row
    arm: Row
    scenario: Row
    profile: Row
    intervention_bindings: Rows | None = None


@dataclass(frozen=True, slots=True)
class RunOutcomeBundle:
    """Grouped execution artifacts for assembling layered C5 records."""

    ids: CellIds
    stream_id: str
    input_digest: str
    history_digest: str
    started_ts: str
    finished_ts: str
    outcome: AttemptOutcome

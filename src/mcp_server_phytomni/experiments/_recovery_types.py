# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared constants, Row-compatible result containers, and scanners."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, NotRequired, Required, TypedDict

from mcp_server_phytomni.contracts.bot_run_config import Row

from .recording import (
    FORBIDDEN_PROJECTION_KEYS,
    fail,
    is_sequence,
    require_bool,
    require_id_list,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "BLIND_FORBIDDEN_KEYS",
    "COST_FIELDS",
    "CREDENTIAL_FILE_MARKERS",
    "HOLDER_BOUNDARIES",
    "PauseOrderOptions",
    "PauseOrderState",
    "RECOVERY_PROTOCOL_VERSION",
    "RECOVERY_SNAPSHOT_KIND",
    "SECRET_KEYS",
    "UNIT_RECOVERY_ACTIONS",
    "VERSION_LOCK_FIELDS",
    "RecoveryRow",
    "RecoveryRows",
    "add_costs",
    "parse_cost_row",
    "parse_pause_order_opts",
    "parse_version_lock",
    "reject_blind_keys",
    "reject_secret_keys",
    "to_plain_json",
    "zero_cost",
]

_PAUSE_REQUIRED: Final[frozenset[str]] = word_set("decision_version")
_PAUSE_ALLOWED: Final[frozenset[str]] = _PAUSE_REQUIRED | word_set(
    "pause_all paused_cells reason"
)


class PauseOrderOptions(TypedDict):
    """Monotonic blind pause-order options for ``apply_pause_order``."""

    decision_version: Required[int]
    pause_all: NotRequired[bool]
    paused_cells: NotRequired[Sequence[str]]
    reason: NotRequired[str]


@dataclass(slots=True)
class PauseOrderState:
    """Monotonic blind pause-order tracking for one partition."""

    version: int = 0
    paused_all: bool = False
    paused_cells: tuple[str, ...] = ()


def parse_pause_order_opts(
    options: Mapping[str, Any],
) -> tuple[int, bool, tuple[str, ...], str]:
    """Validate closed monotonic pause-order options."""
    validate_option_keys(
        options,
        required=_PAUSE_REQUIRED,
        allowed=_PAUSE_ALLOWED,
        prefix="authority",
    )
    ver = require_int(
        options["decision_version"], "authority.pause_order_version", minimum=1
    )
    p_all = require_bool(
        options.get("pause_all", False), "authority.paused_all"
    )
    reason = require_token(
        options.get("reason", "pause_order_received"),
        "reason",
        "authority.halt_reason",
    )
    cells = tuple(
        sorted(
            set(
                require_id_list(
                    options.get("paused_cells", ()),
                    "authority.paused_cells",
                )
            )
        )
    )
    return ver, p_all, cells, reason


HOLDER_BOUNDARIES: Final[frozenset[str]] = word_set(
    "startup stage_boundary dispatch receipt recovery"
)
VERSION_LOCK_FIELDS: Final[tuple[str, ...]] = (
    "model_version",
    "deployment_version",
    "workflow_version",
    "template_digest",
    "material_digest",
    "contract_version",
)
_VERSION_LOCK_SET: Final[frozenset[str]] = frozenset(VERSION_LOCK_FIELDS)
RECOVERY_SNAPSHOT_KIND: Final[str] = "c5_recovery_snapshot"
RECOVERY_PROTOCOL_VERSION: Final[str] = "c5-recovery-v1"
UNIT_RECOVERY_ACTIONS: Final[frozenset[str]] = word_set(
    "send_again pending reconciled retrieve_saved retry_new_attempt "
    "terminal_exhausted"
)
_COST_FIELD_SET: Final[frozenset[str]] = word_set(
    "model_calls tool_attempts_charged tool_attempts_pending "
    "prompt_tokens completion_tokens elapsed_ms cost_usd"
)
COST_FIELDS: Final[tuple[str, ...]] = tuple(sorted(_COST_FIELD_SET))
_INT_COST_FIELDS: Final[tuple[str, ...]] = tuple(
    field for field in COST_FIELDS if field != "cost_usd"
)

SECRET_KEYS: Final[frozenset[str]] = word_set(
    "access_token api_key api_secret auth_token authorization bearer "
    "client_secret cookie credentials dotenv env license_key passwd "
    "password private_key refresh_token secret secret_key session_token "
    "token"
)
BLIND_FORBIDDEN_KEYS: Final[frozenset[str]] = (
    FORBIDDEN_PROJECTION_KEYS
    | word_set(
        "allowed_changed_fields answer_key arm_labels arm_mapping blind_id "
        "blind_ids blind_map blind_mapping comparison_audit comparison_ids "
        "comparison_reasons comparison_records correct_answer "
        "expected_direction non_target_constraints pair_id pair_ids pairs "
        "partner_cell_ids partner_cells partners peer_cell_id peer_cell_ids "
        "private_tokens target_factor"
    )
)
CREDENTIAL_FILE_MARKERS: Final[tuple[str, ...]] = (
    ".env",
    ".license_key",
    "api_key",
    "api_keys",
    "credential",
    "credentials",
    "id_rsa",
    "passwd",
    "password",
    "private_key",
    "secret",
    "secrets",
    "token",
)


def _freeze_value(value: Any) -> Any:
    """Recursively freeze plain Python data into immutable structures."""
    if isinstance(value, RecoveryRow):
        return value
    if isinstance(value, Mapping):
        return RecoveryRow(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def to_plain_json(value: Any) -> Any:
    """Convert ``RecoveryRow`` / tuples recursively into plain JSON types."""
    if isinstance(value, RecoveryRow):
        return {k: to_plain_json(v) for k, v in value.items()}
    if isinstance(value, Mapping):
        return {str(k): to_plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_json(item) for item in value]
    return value


class RecoveryRow(Mapping[str, Any]):
    """Immutable Row-compatible mapping with attribute and dict access."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data: dict[str, Any] = {
            str(k): _freeze_value(v) for k, v in data.items()
        }

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name in data:
            return data[name]
        raise AttributeError(name)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain canonical JSON-serializable dictionary copy."""
        return {k: to_plain_json(v) for k, v in self._data.items()}

    def __repr__(self) -> str:
        return f"RecoveryRow(keys={tuple(self._data)})"


class RecoveryRows(tuple[RecoveryRow, ...]):
    """Immutable ``Rows`` tuple carrying recovery summary attributes."""

    _meta: RecoveryRow

    def __new__(
        cls,
        items: tuple[RecoveryRow, ...],
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> RecoveryRows:
        frozen = tuple(
            item if isinstance(item, RecoveryRow) else RecoveryRow(item)
            for item in items
        )
        obj = super().__new__(cls, frozen)
        obj._meta = RecoveryRow(meta or {})
        return obj

    def __getattr__(self, name: str) -> Any:
        meta = object.__getattribute__(self, "_meta")
        if name in meta:
            return meta[name]
        raise AttributeError(name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metadata and unit records as a plain dict."""
        return {
            **self._meta.to_dict(),
            "units": [item.to_dict() for item in self],
        }


def reject_secret_keys(
    node: Any,
    path: str,
    *,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    """Recursively fail closed if any secret or credential key is present."""
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Mapping):
            for raw_key, value in cur.items():
                if not isinstance(raw_key, str):
                    fail("invalid_type", path)
                low = raw_key.lower()
                if low in SECRET_KEYS:
                    fail("credentials_forbidden", f"{path}.<key>")
                if raw_key not in skip_keys:
                    stack.append(value)
        elif is_sequence(cur):
            stack.extend(cur)


def reject_blind_keys(
    node: Any,
    path: str,
    *,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    """Recursively fail closed if any blind comparison/label key appears."""
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Mapping):
            for raw_key, value in cur.items():
                if not isinstance(raw_key, str):
                    fail("invalid_type", path)
                if raw_key.lower() in BLIND_FORBIDDEN_KEYS:
                    fail("forbidden_blind_field", f"{path}.<key>")
                if raw_key not in skip_keys:
                    stack.append(value)
        elif is_sequence(cur):
            stack.extend(cur)


def parse_version_lock(raw: Any, path: str) -> dict[str, Any]:
    """Strictly validate a closed 6-field holder version lock."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    reject_secret_keys(raw, path)
    reject_blind_keys(raw, path)
    plain = thaw_strict_json(raw, path)
    validate_option_keys(
        plain,
        required=_VERSION_LOCK_SET,
        allowed=_VERSION_LOCK_SET,
        prefix=path,
    )
    return {
        "model_version": require_token(
            plain["model_version"], "id", f"{path}.model_version"
        ),
        "deployment_version": require_token(
            plain["deployment_version"], "id", f"{path}.deployment_version"
        ),
        "workflow_version": require_token(
            plain["workflow_version"], "id", f"{path}.workflow_version"
        ),
        "template_digest": require_token(
            plain["template_digest"], "sha256", f"{path}.template_digest"
        ),
        "material_digest": require_token(
            plain["material_digest"], "sha256", f"{path}.material_digest"
        ),
        "contract_version": require_int(
            plain["contract_version"], f"{path}.contract_version", minimum=1
        ),
    }


def zero_cost() -> dict[str, Any]:
    """Return a canonical zero-valued cost record."""
    return {
        "model_calls": 0,
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "elapsed_ms": 0,
        "cost_usd": 0.0,
    }


def parse_cost_row(raw: Any, path: str) -> dict[str, Any]:
    """Strictly validate a closed cost mapping, rejecting bools and NaN/Inf."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    reject_secret_keys(raw, path)
    plain = thaw_strict_json(raw, path)
    validate_option_keys(
        plain,
        required=_COST_FIELD_SET,
        allowed=_COST_FIELD_SET,
        prefix=path,
    )
    out: dict[str, Any] = {}
    for col in _INT_COST_FIELDS:
        out[col] = require_int(plain[col], f"{path}.{col}", minimum=0)
    usd = plain["cost_usd"]
    if (
        isinstance(usd, bool)
        or not isinstance(usd, (int, float))
        or not math.isfinite(float(usd))
        or float(usd) < 0.0
    ):
        fail("invalid_value", f"{path}.cost_usd")
    out["cost_usd"] = round(float(usd), 10)
    return out


def add_costs(base: Row, delta: Row) -> dict[str, Any]:
    """Sum two validated cost rows deterministically without float drift."""
    out: dict[str, Any] = {}
    for col in _INT_COST_FIELDS:
        out[col] = int(base[col]) + int(delta[col])
    out["cost_usd"] = round(
        float(base["cost_usd"]) + float(delta["cost_usd"]), 10
    )
    return out

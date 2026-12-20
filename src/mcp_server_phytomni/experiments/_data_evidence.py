# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Closed-schema DataAgent NL2SQL service fact projection for C5 packs.

Validates observed request and response facts and emits strictly sanitized
exchanged rows containing only controlled codes, verified service/snapshot
versions, statuses, digests, truncation flags, and input source.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from . import _evidence_ops as ops
from . import recording as rec
from .recording import fail, word_set

__all__ = [
    "DATA_SOURCES",
    "DATA_STATUS_VALUES",
    "DATA_TRANSPORT_MODES",
    "data_service_fact",
]

DATA_SOURCES: Final[frozenset[str]] = word_set("original rewrite")
DATA_STATUS_VALUES: Final[frozenset[str]] = word_set(
    "succeeded failed timed_out cancelled unknown"
)
DATA_TRANSPORT_MODES: Final[frozenset[str]] = word_set("direct relay unknown")

_DATA_REQUEST_KEYS: Final[frozenset[str]] = word_set(
    "source is_rewrite service_code request_code workspace_code subject_code "
    "transport_mode original_question_digest actual_request_digest "
    "retrieve_context_digest rewrite_model need_insight simplify_response "
    "cache_hit"
)
_DATA_RESPONSE_KEYS: Final[frozenset[str]] = word_set(
    "status attempts service_version service_version_verified "
    "data_snapshot_version data_snapshot_verified empty_table full_row_count "
    "display_row_count column_count display_truncated full_result_verified "
    "full_result_digest display_result_digest final_answer_digest sql_digest "
    "has_sql error_code http_status missing_evidence_reasons "
    "non_attributable_reasons"
)
_EXTRA_FORBIDDEN_DATA_KEYS: Final[frozenset[str]] = word_set(
    "conn_str connection_string credentials data database_dsn database_url "
    "dsn endpoint generated_sql headers host ip passwd port query_sql "
    "raw_payload raw_response raw_rows raw_sql records result_rows rows "
    "sql sql_text token url values x_auth_token"
)
_SENTINEL_VERSION_TOKENS: Final[frozenset[str]] = word_set(
    "unknown unverified none null na n/a"
)


@dataclass(frozen=True, slots=True)
class _VersionFlags:
    """Validated service and data-snapshot version verification fields."""

    service_version: str | None
    service_version_verified: bool
    data_snapshot_version: str | None
    data_snapshot_verified: bool


@dataclass(frozen=True, slots=True)
class _TableShape:
    """Validated row counts, column count, and display truncation state."""

    full_row_count: int | None
    display_row_count: int | None
    column_count: int | None
    display_truncated: bool


def _is_ip_literal(token: str) -> bool:
    host = token
    if token.startswith("[") and "]" in token:
        inner, tail = token[1:].split("]", 1)
        if tail and not (tail.startswith(":") and tail[1:].isdigit()):
            return False
        host = inner
    elif token.count(":") == 1:
        left, port = token.rsplit(":", 1)
        if port.isdigit():
            host = left
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _require_safe_code(
    value: Any, path: str, *, optional: bool = True
) -> str | None:
    if value is None:
        if optional:
            return None
        fail("missing_field", path)
    if isinstance(value, str) and _is_ip_literal(value.strip()):
        fail("invalid_value", path)
    return rec.require_token(value, "id", path)


def _opt_int(
    mapping: Mapping[str, Any],
    key: str,
    path: str,
    *,
    minimum: int = 0,
) -> int | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    return rec.require_int(raw, path, minimum=minimum)


def _reason_list(mapping: Mapping[str, Any], key: str, path: str) -> list[str]:
    raw = mapping.get(key)
    if raw is None:
        return []
    if not rec.is_sequence(raw):
        fail("invalid_type", path)
    return [
        rec.require_token(item, "reason", f"{path}[{idx}]")
        for idx, item in enumerate(raw)
    ]


def _resolve_source(request: Mapping[str, Any]) -> str:
    raw_src = request.get("source")
    raw_rw = request.get("is_rewrite")
    if raw_src is None and raw_rw is None:
        fail("missing_field", "data.request.source")
    is_rw: bool | None = (
        rec.require_bool(raw_rw, "data.request.is_rewrite")
        if raw_rw is not None
        else None
    )
    if raw_src is not None:
        if not isinstance(raw_src, str) or raw_src not in DATA_SOURCES:
            fail("invalid_value", "data.request.source")
        if is_rw is not None and (raw_src == "rewrite") != is_rw:
            fail("invalid_value", "data.request.source")
        return raw_src
    return "rewrite" if is_rw else "original"


def _parse_data_request(request: Mapping[str, Any]) -> dict[str, Any]:
    ops.validate_strict_mapping(
        request,
        allowed=_DATA_REQUEST_KEYS,
        prefix="data.request",
        extra_forbidden=_EXTRA_FORBIDDEN_DATA_KEYS,
    )
    rec.thaw_strict_json(request, "data.request")
    source = _resolve_source(request)
    orig_dig = rec.require_token(
        request.get("original_question_digest"),
        "sha256",
        "data.request.original_question_digest",
    )
    act_dig = rec.require_token(
        request.get("actual_request_digest"),
        "sha256",
        "data.request.actual_request_digest",
    )
    if source == "original" and act_dig != orig_dig:
        fail("request_source_mismatch", "data.request.actual_request_digest")
    transport = request.get("transport_mode", "unknown")
    if not isinstance(transport, str) or transport not in DATA_TRANSPORT_MODES:
        fail("invalid_value", "data.request.transport_mode")
    for bool_key in ("need_insight", "simplify_response"):
        if request.get(bool_key) is not None:
            rec.require_bool(request[bool_key], f"data.request.{bool_key}")
    svc_code = _require_safe_code(
        request.get("service_code", "nl2sql_service"),
        "data.request.service_code",
        optional=False,
    )
    assert svc_code is not None
    return {
        "service_code": svc_code,
        "request_code": _require_safe_code(
            request.get("request_code"), "data.request.request_code"
        ),
        "workspace_code": _require_safe_code(
            request.get("workspace_code"), "data.request.workspace_code"
        ),
        "subject_code": _require_safe_code(
            request.get("subject_code"), "data.request.subject_code"
        ),
        "source": source,
        "transport_mode": transport,
        "rewrite_model": _require_safe_code(
            request.get("rewrite_model"), "data.request.rewrite_model"
        ),
        "original_question_digest": orig_dig,
        "actual_request_digest": act_dig,
        "retrieve_context_digest": rec.opt_token(
            request.get("retrieve_context_digest"),
            "sha256",
            "data.request.retrieve_context_digest",
        ),
        "cache_hit": ops.opt_bool_field(
            request, "cache_hit", "data.request.cache_hit"
        ),
    }


def _parse_one_version(
    response: Mapping[str, Any], ver_key: str, ok_key: str
) -> tuple[str | None, bool]:
    ver_path = f"data.response.{ver_key}"
    ok_path = f"data.response.{ok_key}"
    raw_ver = response.get(ver_key)
    ver_ok = ops.opt_bool_field(response, ok_key, ok_path)
    if (
        isinstance(raw_ver, str)
        and raw_ver.strip().lower() in _SENTINEL_VERSION_TOKENS
    ):
        if ver_ok:
            fail("invalid_version_verification", ok_path)
        return None, False
    ver = _require_safe_code(raw_ver, ver_path)
    if ver is None and ver_ok:
        fail("invalid_version_verification", ok_path)
    return ver, ver_ok


def _parse_versions(response: Mapping[str, Any]) -> _VersionFlags:
    svc_ver, svc_ok = _parse_one_version(
        response, "service_version", "service_version_verified"
    )
    snap_ver, snap_ok = _parse_one_version(
        response, "data_snapshot_version", "data_snapshot_verified"
    )
    return _VersionFlags(
        service_version=svc_ver,
        service_version_verified=svc_ok,
        data_snapshot_version=snap_ver,
        data_snapshot_verified=snap_ok,
    )


def _parse_table_shape(response: Mapping[str, Any]) -> _TableShape:
    full_rows = _opt_int(
        response, "full_row_count", "data.response.full_row_count"
    )
    disp_rows = _opt_int(
        response, "display_row_count", "data.response.display_row_count"
    )
    col_count = _opt_int(
        response, "column_count", "data.response.column_count"
    )
    if (
        full_rows is not None
        and disp_rows is not None
        and disp_rows > full_rows
    ):
        fail("truncation_contradiction", "data.response.display_row_count")
    inferred_trunc = (
        full_rows is not None
        and disp_rows is not None
        and disp_rows < full_rows
    )
    raw_trunc = response.get("display_truncated")
    if raw_trunc is not None:
        disp_trunc = rec.require_bool(
            raw_trunc, "data.response.display_truncated"
        )
        if not disp_trunc and inferred_trunc:
            fail("truncation_contradiction", "data.response.display_truncated")
    else:
        disp_trunc = inferred_trunc
    return _TableShape(
        full_row_count=full_rows,
        display_row_count=disp_rows,
        column_count=col_count,
        display_truncated=disp_trunc,
    )


def _resolve_empty_table(
    response: Mapping[str, Any],
    *,
    status: str,
    shape: _TableShape,
    full_ver: bool,
) -> bool:
    raw_empty = response.get("empty_table")
    if raw_empty is None:
        return (
            status == "succeeded"
            and not shape.display_truncated
            and full_ver
            and shape.full_row_count == 0
        )
    empty_table = rec.require_bool(raw_empty, "data.response.empty_table")
    has_rows = (
        shape.full_row_count is not None and shape.full_row_count > 0
    ) or (shape.display_row_count is not None and shape.display_row_count > 0)
    if empty_table and (
        status != "succeeded"
        or shape.display_truncated
        or not full_ver
        or has_rows
    ):
        fail("invalid_empty_table_state", "data.response.empty_table")
    return empty_table


def _parse_result_integrity(
    response: Mapping[str, Any], *, status: str
) -> dict[str, Any]:
    shape = _parse_table_shape(response)
    full_dig = rec.opt_token(
        response.get("full_result_digest"),
        "sha256",
        "data.response.full_result_digest",
    )
    disp_dig = rec.opt_token(
        response.get("display_result_digest"),
        "sha256",
        "data.response.display_result_digest",
    )
    ans_dig = rec.opt_token(
        response.get("final_answer_digest"),
        "sha256",
        "data.response.final_answer_digest",
    )
    sql_dig = rec.opt_token(
        response.get("sql_digest"), "sha256", "data.response.sql_digest"
    )
    raw_has_sql = response.get("has_sql")
    if raw_has_sql is not None:
        has_sql = rec.require_bool(raw_has_sql, "data.response.has_sql")
        if not has_sql and sql_dig is not None:
            fail("invalid_value", "data.response.has_sql")
    else:
        has_sql = sql_dig is not None

    if (
        shape.display_truncated
        and full_dig is not None
        and disp_dig is not None
        and full_dig == disp_dig
    ):
        fail(
            "display_fragment_as_full_result",
            "data.response.full_result_digest",
        )
    can_verify = (
        status == "succeeded"
        and not shape.display_truncated
        and full_dig is not None
    )
    raw_full_ver = response.get("full_result_verified")
    if raw_full_ver is not None:
        full_ver = rec.require_bool(
            raw_full_ver, "data.response.full_result_verified"
        )
        if full_ver and not can_verify:
            fail(
                "invalid_full_result_claim",
                "data.response.full_result_verified",
            )
    else:
        full_ver = can_verify
    if shape.display_truncated:
        full_dig = None
    empty_table = _resolve_empty_table(
        response, status=status, shape=shape, full_ver=full_ver
    )
    return {
        "empty_table": empty_table,
        "full_row_count": shape.full_row_count,
        "display_row_count": shape.display_row_count,
        "column_count": shape.column_count,
        "display_truncated": shape.display_truncated,
        "full_result_verified": full_ver,
        "full_result_digest": full_dig,
        "display_result_digest": disp_dig,
        "final_answer_digest": ans_dig,
        "sql_digest": sql_dig,
        "has_sql": has_sql,
    }


def _collect_reasons(
    response: Mapping[str, Any],
    *,
    status: str,
    versions: _VersionFlags,
    integrity: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    missing = _reason_list(
        response,
        "missing_evidence_reasons",
        "data.response.missing_evidence_reasons",
    )
    non_attr = _reason_list(
        response,
        "non_attributable_reasons",
        "data.response.non_attributable_reasons",
    )
    if not versions.service_version_verified:
        missing.append("service_version_unverified")
        non_attr.append("service_version_unverified")
    if not versions.data_snapshot_verified:
        missing.append("data_snapshot_unverified")
        non_attr.append("data_snapshot_unverified")
    if integrity["display_truncated"]:
        missing.append("display_result_truncated")
        non_attr.append("full_result_unverified_truncated")
    elif status == "succeeded" and not integrity["full_result_verified"]:
        missing.append("full_result_unverified")
        non_attr.append("full_result_unverified")
    return tuple(dict.fromkeys(missing)), tuple(dict.fromkeys(non_attr))


def data_service_fact(request: Row, response: Row) -> Row:
    """Validate and project one sanitized C5 DataAgent NL2SQL service fact.

    Emits only controlled codes, service/snapshot versions and verification
    flags, statuses, canonical SHA-256 digests, truncation flags, and input
    source. Never retains connection strings, credentials, raw SQL, or rows.
    """
    if not isinstance(request, Mapping):
        fail("invalid_type", "data.request")
    if not isinstance(response, Mapping):
        fail("invalid_type", "data.response")
    req = _parse_data_request(request)
    ops.validate_strict_mapping(
        response,
        allowed=_DATA_RESPONSE_KEYS,
        prefix="data.response",
        extra_forbidden=_EXTRA_FORBIDDEN_DATA_KEYS,
    )
    rec.thaw_strict_json(response, "data.response")
    status = response.get("status")
    if not isinstance(status, str) or status not in DATA_STATUS_VALUES:
        fail("invalid_value", "data.response.status")
    cache_hit = bool(req["cache_hit"])
    attempts = rec.require_int(
        response.get("attempts", 0 if cache_hit else 1),
        "data.response.attempts",
        minimum=0,
    )
    if status == "succeeded" and not cache_hit and attempts == 0:
        fail("invalid_attempt_count", "data.response.attempts")
    versions = _parse_versions(response)
    integrity = _parse_result_integrity(response, status=status)
    err_code = rec.opt_token(
        response.get("error_code"), "reason", "data.response.error_code"
    )
    http_status = _opt_int(
        response, "http_status", "data.response.http_status", minimum=100
    )
    if http_status is not None and http_status > 599:
        fail("invalid_value", "data.response.http_status")
    missing_t, non_attr_t = _collect_reasons(
        response, status=status, versions=versions, integrity=integrity
    )
    attributable = (
        status == "succeeded"
        and versions.service_version_verified
        and versions.data_snapshot_verified
        and bool(integrity["full_result_verified"])
        and not missing_t
        and not non_attr_t
    )
    return freeze_row(
        {
            **req,
            "service_version": versions.service_version,
            "service_version_verified": versions.service_version_verified,
            "data_snapshot_version": versions.data_snapshot_version,
            "data_snapshot_verified": versions.data_snapshot_verified,
            "status": status,
            "attempts": attempts,
            "http_status": http_status,
            "error_code": err_code,
            **integrity,
            "missing_evidence_reasons": missing_t,
            "non_attributable_reasons": non_attr_t,
            "attributable": attributable,
        }
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Private C5 observation and egress-boundary helpers for DataAgent.

Bridges DataAgent nodes and NL2SQL transport loops to task-local C5 scopes
strictly via domain-neutral ``agents.shared.profiles`` and
``runtime.outbound._egress_gate`` without importing ``experiments``.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import re
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final

import httpx

from ...common.http import UpstreamTimeoutError
from ...contracts.bot_run_config import ID_PATTERN, REASON_CODE_PATTERN
from ...contracts.canonical_json import canonical_sha256
from ...runtime.outbound._egress_gate import (
    EgressBoundaryHint,
    EgressRouteMeta,
    current_egress_gate,
    egress_boundary_scope,
    is_egress_control_error,
)
from ..shared.profiles import current_controlled_hook, stage_role_scope

__all__ = [
    "DataRunObs",
    "DataSearchStageObs",
    "Nl2SqlExecObs",
    "classify_data_failure",
    "current_data_run_obs",
    "current_nl2sql_exec_obs",
    "data_rewrite_chat_context",
    "data_run_obs_scope",
    "nl2sql_direct_boundary_scope",
    "nl2sql_exec_obs_scope",
    "nl2sql_iam_boundary_scope",
    "note_nl2sql_cache_hit",
    "record_data_retrieve_post",
    "record_data_rewrite_failure",
    "record_data_rewrite_post",
    "record_data_search_stage",
    "record_nl2sql_attempt_failure",
    "record_nl2sql_attempt_success",
    "record_nl2sql_rotation",
    "resolve_nl2sql_max_retries",
]

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_REASON_RE: Final[re.Pattern[str]] = re.compile(REASON_CODE_PATTERN)
_POST_SEND_CONTROL_CODES: Final[frozenset[str]] = frozenset(
    {
        "dispatch_unknown_halted",
        "budget_settle_failed",
        "witness_post_send_failed",
    }
)
_SENTINEL_VERSION_TOKENS: Final[frozenset[str]] = frozenset(
    {"unknown", "unverified", "none", "null", "na", "n/a"}
)
_TRUNCATION_FLAGS: Final[tuple[str, ...]] = (
    "truncated",
    "display_truncated",
    "is_truncated",
    "has_more",
    "display_only",
)
_METADATA_CONTAINERS: Final[tuple[str, ...]] = (
    "metadata",
    "service_metadata",
    "pagination",
    "meta",
)


@dataclass(slots=True)
class DataRunObs:
    """Task-local sanitized observation carrier for one DataAgent run."""

    retrieve_context_digest: str | None = None
    rewrite_model: str | None = None
    rewrite_query_digest: str | None = None


@dataclass(slots=True)
class Nl2SqlExecObs:
    """Task-local per-call observation carrier for one NL2SQL execution."""

    attempts: int = 0
    cache_hit: bool = False
    transport_mode: str = "unknown"
    current_attempt: int = 0
    http_status: int | None = None


@dataclass(frozen=True, slots=True)
class DataSearchStageObs:
    """Compact input bundle for recording one Data ``nl2sql`` stage fact."""

    user_query: str
    actual_query: str
    is_rewrite: bool
    request: Any
    result: Any
    exec_obs: Nl2SqlExecObs | None
    status: str


_DATA_RUN_OBS: ContextVar[DataRunObs | None] = ContextVar(
    "phytomni_data_run_obs",
    default=None,
)
_NL2SQL_EXEC_OBS: ContextVar[Nl2SqlExecObs | None] = ContextVar(
    "phytomni_nl2sql_exec_obs",
    default=None,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_ip_host(text: str) -> bool:
    parts = text.rsplit(":", 1)
    candidate = (
        parts[0] if text.count(":") == 1 and parts[1].isdigit() else text
    )
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return False
    return True


def _safe_id_token(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or not _ID_RE.fullmatch(cleaned):
        return None
    if _is_ip_host(cleaned):
        return None
    return cleaned


def _safe_reason(value: Any, default: str) -> str:
    if isinstance(value, str) and _REASON_RE.fullmatch(value.strip()):
        return value.strip()
    return default


def _is_post_send_control_error(exc: BaseException) -> bool:
    raw_code = getattr(exc, "code", None)
    if raw_code in _POST_SEND_CONTROL_CODES:
        return True
    return (
        raw_code == "witness_record_failed"
        and getattr(exc, "path", "") == "witness.post_send"
    )


def _extract_http_status_from_error(exc: BaseException) -> int | None:
    for candidate in (exc, exc.__cause__, exc.__context__):
        if isinstance(candidate, httpx.HTTPStatusError):
            resp = candidate.response
            if resp is not None and 100 <= resp.status_code <= 599:
                return int(resp.status_code)
    return None


def classify_data_failure(
    exc: BaseException, *, default_code: str = "nl2sql_failed"
) -> tuple[str, str]:
    """Classify one Data/NL2SQL failure into ``(status, error_code)``."""
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled", "cancelled"
    raw_code = getattr(exc, "code", None)
    if raw_code == "dispatch_unknown_halted":
        return "unknown", "dispatch_unknown_halted"
    if isinstance(
        exc, (TimeoutError, httpx.TimeoutException, UpstreamTimeoutError)
    ) or isinstance(exc.__cause__, (TimeoutError, httpx.TimeoutException)):
        return "timed_out", "upstream_timeout"
    return "failed", _safe_reason(raw_code, default_code)


def _non_bool_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def current_data_run_obs() -> DataRunObs | None:
    """Return active task-local ``DataRunObs``, if any."""
    return _DATA_RUN_OBS.get()


def current_nl2sql_exec_obs() -> Nl2SqlExecObs | None:
    """Return active task-local ``Nl2SqlExecObs``, if any."""
    return _NL2SQL_EXEC_OBS.get()


@contextmanager
def data_run_obs_scope() -> Iterator[DataRunObs | None]:
    """Bind a task-local ``DataRunObs`` when a C5 hook is active."""
    if current_controlled_hook() is None:
        yield None
        return
    obs = DataRunObs()
    token = _DATA_RUN_OBS.set(obs)
    try:
        yield obs
    finally:
        _DATA_RUN_OBS.reset(token)


@contextmanager
def nl2sql_exec_obs_scope() -> Iterator[Nl2SqlExecObs | None]:
    """Bind a task-local ``Nl2SqlExecObs`` when a C5 hook is active."""
    if current_controlled_hook() is None:
        yield None
        return
    existing = _NL2SQL_EXEC_OBS.get()
    if existing is not None:
        yield existing
        return
    obs = Nl2SqlExecObs()
    token = _NL2SQL_EXEC_OBS.set(obs)
    try:
        yield obs
    finally:
        _NL2SQL_EXEC_OBS.reset(token)


@asynccontextmanager
async def data_rewrite_chat_context(_state: Any) -> AsyncIterator[None]:
    """Bind ``('rewrite', 'rewriter')`` stage role for Data's chat subgraph."""
    if current_controlled_hook() is None:
        yield
        return
    with stage_role_scope("rewrite", "rewriter"):
        yield


def resolve_nl2sql_max_retries(default_max_retries: int) -> int:
    """Resolve effective NL2SQL retry count from active controlled role."""
    hook = current_controlled_hook()
    if hook is None or hook.execution_mode != "controlled_experiment":
        return default_max_retries
    role_cfg = hook.resolve_role("nl2sql", "nl2sql_service")
    for section_key in ("retry_policy", "hard_constraints"):
        section = role_cfg.get(section_key)
        if isinstance(section, Mapping):
            max_attempts = _non_bool_int(section.get("max_attempts"))
            if max_attempts is not None and max_attempts >= 1:
                return max_attempts - 1
    return default_max_retries


def nl2sql_iam_boundary_scope() -> Any:
    """Return a non-tool credential boundary scope for direct IAM calls."""
    if current_egress_gate() is None:
        return nullcontext()
    return egress_boundary_scope(
        EgressBoundaryHint(
            metering_boundary="direct_http",
            call_category="relay_gateway",
            counts_against_tool_budget=False,
            route=EgressRouteMeta(
                transport_mode="direct",
                service="iam",
                operation="nl2sql:credential",
                retry_layer="credential_mint",
            ),
        )
    )


def nl2sql_direct_boundary_scope(attempt: int = 0) -> Any:
    """Return a ``direct_nl2sql`` egress boundary scope for one send."""
    if current_egress_gate() is None:
        return nullcontext()
    return egress_boundary_scope(
        EgressBoundaryHint(
            metering_boundary="direct_nl2sql",
            call_category="nl2sql",
            counts_against_tool_budget=True,
            route=EgressRouteMeta(
                transport_mode="direct",
                service="nl2sql",
                operation="nl2sql_query",
                retry_layer="conversation_rotation" if attempt > 0 else None,
            ),
        )
    )


def _extract_version_pair(
    result: Mapping[str, Any],
    *,
    keys: tuple[str, ...],
    verified_key: str,
) -> tuple[str | None, bool]:
    raw_val: Any = None
    matched_container: Mapping[str, Any] | None = None
    for key in keys:
        if result.get(key) is not None:
            raw_val = result[key]
            break
    if raw_val is None:
        for container_key in ("metadata", "service_metadata", "meta"):
            nested = result.get(container_key)
            if isinstance(nested, Mapping):
                for key in keys:
                    if nested.get(key) is not None:
                        raw_val = nested[key]
                        matched_container = nested
                        break
            if raw_val is not None:
                break
    if (
        isinstance(raw_val, str)
        and raw_val.strip().lower() in _SENTINEL_VERSION_TOKENS
    ):
        return None, False
    token = _safe_id_token(raw_val)
    if token is None:
        return None, False
    top_ver = result.get(verified_key)
    nested_ver = (
        matched_container.get(verified_key)
        if matched_container is not None
        else None
    )
    if top_ver is False or nested_ver is False:
        return token, False
    return token, True


def _extract_headers_and_rows(
    result: Mapping[str, Any],
) -> tuple[list[str], list[Any] | None]:
    raw_header = result.get("header")
    if raw_header is None:
        raw_header = result.get("headers")
    headers: list[str] = []
    if isinstance(raw_header, Sequence) and not isinstance(
        raw_header, (str, bytes)
    ):
        for col in raw_header:
            if isinstance(col, Mapping):
                headers.append(
                    str(col.get("caption") or col.get("name") or "")
                )
            else:
                headers.append(str(col))
    raw_rows = result.get("data")
    if raw_rows is None:
        raw_rows = result.get("rows")
    rows = (
        list(raw_rows)
        if isinstance(raw_rows, Sequence)
        and not isinstance(raw_rows, (str, bytes))
        else None
    )
    return headers, rows


def _mapping_signals_truncated(mapping: Mapping[str, Any]) -> bool:
    return (
        any(mapping.get(flag) is True for flag in _TRUNCATION_FLAGS)
        or mapping.get("result_complete") is False
    )


def _extract_truncation_and_totals(
    result: Mapping[str, Any], display_rows: int | None
) -> tuple[bool, int | None]:
    truncated = _mapping_signals_truncated(result)
    total_keys = ("full_row_count", "total_rows", "total_count", "total")
    total_rows: int | None = None
    for key in total_keys:
        parsed = _non_bool_int(result.get(key))
        if parsed is not None:
            total_rows = parsed
            break
    for container_key in _METADATA_CONTAINERS:
        nested = result.get(container_key)
        if not isinstance(nested, Mapping):
            continue
        if _mapping_signals_truncated(nested):
            truncated = True
        if total_rows is None:
            for key in total_keys:
                parsed = _non_bool_int(nested.get(key))
                if parsed is not None:
                    total_rows = parsed
                    break
    if (
        total_rows is not None
        and display_rows is not None
        and total_rows > display_rows
    ):
        truncated = True
    full_count = (
        total_rows
        if total_rows is not None
        else (None if truncated else display_rows)
    )
    return truncated, full_count


def _extract_sql_digest(result: Mapping[str, Any]) -> str | None:
    for key in ("sql", "generated_sql", "query_sql"):
        val = result.get(key)
        if isinstance(val, str) and val.strip():
            return _sha256_text(val)
    return None


def _compute_final_answer_digest(
    result: Mapping[str, Any],
    *,
    headers: list[str],
    display_rows: int | None,
    display_result_digest: str | None,
) -> str | None:
    answer_text: str | None = None
    for key in ("answer", "insight", "aggregate_summary", "summary"):
        raw = result.get(key)
        if isinstance(raw, str) and raw.strip():
            answer_text = raw
            break
    if answer_text is None and display_rows is not None:
        row_label = "row" if display_rows == 1 else "rows"
        col_label = "column" if len(headers) == 1 else "columns"
        answer_text = (
            f"{display_rows} {row_label} x {len(headers)} {col_label}"
        )
    rice_map = result.get("rice_gene_id_mapping")
    mapping_ver = (
        str(rice_map.get("mapping_version"))
        if isinstance(rice_map, Mapping) and rice_map.get("mapping_version")
        else None
    )
    if (
        answer_text is None
        and not headers
        and display_rows is None
        and mapping_ver is None
    ):
        return None
    return canonical_sha256(
        {
            "answer_sha256": (
                _sha256_text(answer_text) if answer_text is not None else None
            ),
            "display_result_digest": display_result_digest,
            "display_row_count": display_rows,
            "column_count": len(headers),
            "rice_mapping_version": mapping_ver,
        }
    )


def _empty_response_dict() -> dict[str, Any]:
    return {
        "service_version": None,
        "service_version_verified": False,
        "data_snapshot_version": None,
        "data_snapshot_verified": False,
        "display_truncated": False,
        "full_result_verified": False,
        "empty_table": False,
        "full_row_count": None,
        "display_row_count": None,
        "column_count": None,
        "full_result_digest": None,
        "display_result_digest": None,
        "final_answer_digest": None,
        "sql_digest": None,
        "has_sql": False,
    }


def _extract_response_dict(result: Any) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        return _empty_response_dict()
    svc_ver, svc_ok = _extract_version_pair(
        result,
        keys=("service_version", "nl2sql_version"),
        verified_key="service_version_verified",
    )
    snap_ver, snap_ok = _extract_version_pair(
        result,
        keys=("data_snapshot_version", "snapshot_version", "dataset_version"),
        verified_key="data_snapshot_verified",
    )
    headers, rows = _extract_headers_and_rows(result)
    disp_rows = len(rows) if rows is not None else None
    disp_trunc, full_rows = _extract_truncation_and_totals(result, disp_rows)
    disp_dig = (
        canonical_sha256({"headers": headers, "rows": rows})
        if rows is not None
        else None
    )
    full_ver = (not disp_trunc) and (rows is not None)
    sql_dig = _extract_sql_digest(result)
    return {
        "service_version": svc_ver,
        "service_version_verified": svc_ok,
        "data_snapshot_version": snap_ver,
        "data_snapshot_verified": snap_ok,
        "display_truncated": disp_trunc,
        "full_result_verified": full_ver,
        "empty_table": full_ver and disp_rows == 0,
        "full_row_count": full_rows,
        "display_row_count": disp_rows,
        "column_count": len(headers) if headers or rows is not None else None,
        "full_result_digest": disp_dig if full_ver else None,
        "display_result_digest": disp_dig,
        "final_answer_digest": _compute_final_answer_digest(
            result,
            headers=headers,
            display_rows=disp_rows,
            display_result_digest=disp_dig,
        ),
        "sql_digest": sql_dig,
        "has_sql": sql_dig is not None,
    }


def record_data_retrieve_post(
    *,
    user_query: str,
    docs: Sequence[Mapping[str, Any]],
    included_count: int,
    retrieve_context: str,
    retrieve_prompt: str,
) -> None:
    """Record sanitized Data scenario retrieval-post stage observation."""
    hook = current_controlled_hook()
    if hook is None:
        return
    ctx_digest = _sha256_text(retrieve_context)
    run_obs = _DATA_RUN_OBS.get()
    if run_obs is not None:
        run_obs.retrieve_context_digest = ctx_digest
    hook.record_stage(
        "retrieve_scenarios",
        {
            "stage_key": "retrieve_scenarios",
            "role_key": "retriever",
            "stage_status": "succeeded",
            "original_question_digest": _sha256_text(user_query),
            "retrieve_context_digest": ctx_digest,
            "retrieve_prompt_digest": _sha256_text(retrieve_prompt),
            "retrieved_doc_count": len(docs),
            "included_scenario_count": included_count,
            "scenario_truncated": included_count < len(docs),
            "doc_order": tuple(str(doc.get("chunk_id", "")) for doc in docs),
            "isolation": dict(hook.isolation_metadata),
        },
    )


def record_data_rewrite_post(
    *,
    user_query: str,
    retrieve_prompt: str | None,
    phyto_response: Mapping[str, Any],
    rewrite_query: str,
) -> None:
    """Record sanitized Data rewrite-post stage binding original & rewrite."""
    hook = current_controlled_hook()
    if hook is None:
        return
    rewrite_model = _safe_id_token(phyto_response.get("model"))
    role_cfg = hook.resolve_role("rewrite", "rewriter")
    bound_rewrite_model = _safe_id_token(role_cfg.get("bound_model"))
    rw_digest = _sha256_text(rewrite_query)
    run_obs = _DATA_RUN_OBS.get()
    if run_obs is not None:
        run_obs.rewrite_model = rewrite_model
        run_obs.rewrite_query_digest = rw_digest
    hook.record_stage(
        "rewrite_post",
        {
            "stage_key": "rewrite_post",
            "role_key": "rewriter",
            "stage_status": "succeeded",
            "source": "rewrite",
            "rewrite_model": rewrite_model,
            "bound_rewrite_model": bound_rewrite_model,
            "original_question_digest": _sha256_text(user_query),
            "retrieve_prompt_digest": (
                _sha256_text(retrieve_prompt)
                if isinstance(retrieve_prompt, str)
                else None
            ),
            "rewrite_query_digest": rw_digest,
            "isolation": dict(hook.isolation_metadata),
        },
    )


def record_data_rewrite_failure(
    *,
    user_query: str,
    retrieve_prompt: str | None,
    error_code: str,
) -> None:
    """Record sanitized failed Data rewrite-post stage observation."""
    hook = current_controlled_hook()
    if hook is None:
        return
    hook.record_stage(
        "rewrite_post",
        {
            "stage_key": "rewrite_post",
            "role_key": "rewriter",
            "stage_status": "failed",
            "source": "rewrite",
            "original_question_digest": _sha256_text(user_query),
            "retrieve_prompt_digest": (
                _sha256_text(retrieve_prompt)
                if isinstance(retrieve_prompt, str)
                else None
            ),
            "rewrite_query_digest": None,
            "error_code": _safe_reason(error_code, "rewrite_failed"),
            "isolation": dict(hook.isolation_metadata),
        },
    )


def note_nl2sql_cache_hit(message_content: str) -> None:
    """Record one NL2SQL cache hit without counting any outbound attempt."""
    obs = _NL2SQL_EXEC_OBS.get()
    if obs is not None:
        obs.cache_hit = True
    hook = current_controlled_hook()
    if hook is None:
        return
    hook.record_event(
        {
            "event_type": "nl2sql_cache_hit",
            "stage_key": "nl2sql",
            "role_key": "nl2sql_service",
            "actual_request_digest": _sha256_text(message_content),
        }
    )


def record_nl2sql_attempt_success(
    *,
    message_content: str,
    transport_mode: str,
    attempt: int,
    result: Any,
    http_status: int | None = 200,
) -> None:
    """Record one real NL2SQL wire send attempt that returned a payload."""
    obs = _NL2SQL_EXEC_OBS.get()
    if obs is not None:
        obs.attempts += 1
        obs.transport_mode = transport_mode
        obs.current_attempt = attempt
        obs.http_status = http_status
    hook = current_controlled_hook()
    if hook is None:
        return
    extracted = _extract_response_dict(result)
    hook.record_attempt(
        {
            "stage_key": "nl2sql",
            "role_key": "nl2sql_service",
            "call_category": "nl2sql",
            "transport_mode": transport_mode,
            "attempt_no": attempt + 1,
            "rotated": attempt > 0,
            "actual_request_digest": _sha256_text(message_content),
            "service_version": extracted["service_version"],
            "service_version_verified": extracted["service_version_verified"],
            "data_snapshot_version": extracted["data_snapshot_version"],
            "data_snapshot_verified": extracted["data_snapshot_verified"],
            "display_truncated": extracted["display_truncated"],
            "full_result_verified": extracted["full_result_verified"],
            "http_status": http_status,
            "outcome": "succeeded",
            "error_code": None,
        }
    )


def record_nl2sql_attempt_failure(
    *,
    message_content: str,
    transport_mode: str,
    attempt: int,
    exc: BaseException,
) -> None:
    """Record one failed or cancelled NL2SQL send (skipping pre-send)."""
    raw_code = getattr(exc, "code", None)
    is_pre_send_block = is_egress_control_error(
        exc
    ) and not _is_post_send_control_error(exc)
    http_status = (
        None if is_pre_send_block else _extract_http_status_from_error(exc)
    )
    obs = _NL2SQL_EXEC_OBS.get()
    if obs is not None:
        obs.transport_mode = transport_mode
        if not is_pre_send_block:
            obs.attempts += 1
            obs.current_attempt = attempt
            obs.http_status = http_status
    hook = current_controlled_hook()
    if hook is None:
        return
    if is_pre_send_block:
        hook.record_event(
            {
                "event_type": "nl2sql_attempt_blocked",
                "stage_key": "nl2sql",
                "role_key": "nl2sql_service",
                "transport_mode": transport_mode,
                "attempt_no": attempt + 1,
                "reason_code": _safe_reason(raw_code, "egress_blocked"),
            }
        )
        return
    outcome, err_code = classify_data_failure(
        exc, default_code="nl2sql_request_failed"
    )
    hook.record_attempt(
        {
            "stage_key": "nl2sql",
            "role_key": "nl2sql_service",
            "call_category": "nl2sql",
            "transport_mode": transport_mode,
            "attempt_no": attempt + 1,
            "rotated": attempt > 0,
            "actual_request_digest": _sha256_text(message_content),
            "service_version": None,
            "service_version_verified": False,
            "data_snapshot_version": None,
            "data_snapshot_verified": False,
            "display_truncated": False,
            "full_result_verified": False,
            "http_status": http_status,
            "outcome": outcome,
            "error_code": err_code,
        }
    )


def record_nl2sql_rotation(
    *,
    transport_mode: str,
    attempt: int,
    error_code: str = "nl2sql_rotated",
    exc: BaseException | None = None,
) -> None:
    """Record one NL2SQL conversation rotation retry event."""
    status_code = (
        _extract_http_status_from_error(exc) if exc is not None else None
    )
    gate = current_egress_gate()
    if gate is not None:
        gate.record_retry_backoff(
            {
                "retry_kind": "conversation_rotation",
                "attempt_no": attempt + 1,
                "delay_ms": 0,
                "status_code": status_code,
                "error_code": _safe_reason(error_code, "nl2sql_rotated"),
            }
        )
    hook = current_controlled_hook()
    if hook is None:
        return
    hook.record_event(
        {
            "event_type": "nl2sql_conversation_rotated",
            "stage_key": "nl2sql",
            "role_key": "nl2sql_service",
            "transport_mode": transport_mode,
            "attempt_no": attempt + 1,
            "reason_code": _safe_reason(error_code, "nl2sql_rotated"),
        }
    )


def _build_request_fact(
    stage_obs: DataSearchStageObs,
    *,
    cache_hit: bool,
    transport: str,
) -> dict[str, Any]:
    run_obs = _DATA_RUN_OBS.get()
    payload = getattr(stage_obs.request, "payload_data", {}) or {}
    dialog_id = str(payload.get("dialog_id", ""))
    req_code = (
        f"req-{_sha256_text(f'{stage_obs.actual_query}|{dialog_id}')[:16]}"
    )
    return {
        "source": "rewrite" if stage_obs.is_rewrite else "original",
        "is_rewrite": bool(stage_obs.is_rewrite),
        "service_code": "nl2sql_service",
        "request_code": req_code,
        "workspace_code": _safe_id_token(
            getattr(stage_obs.request, "workspace_id", None)
        ),
        "subject_code": _safe_id_token(payload.get("subject_id")),
        "transport_mode": transport,
        "original_question_digest": _sha256_text(stage_obs.user_query),
        "actual_request_digest": _sha256_text(stage_obs.actual_query),
        "retrieve_context_digest": (
            run_obs.retrieve_context_digest
            if run_obs is not None and stage_obs.is_rewrite
            else None
        ),
        "rewrite_model": (
            run_obs.rewrite_model
            if run_obs is not None and stage_obs.is_rewrite
            else None
        ),
        "need_insight": bool(payload.get("need_insight", False)),
        "simplify_response": bool(payload.get("simplify_response", True)),
        "cache_hit": cache_hit,
    }


def record_data_search_stage(
    stage_obs: DataSearchStageObs,
    *,
    error_code: str | None = None,
) -> None:
    """Emit the complete sanitized ``nl2sql`` stage binding for C5 packs."""
    hook = current_controlled_hook()
    if hook is None:
        return
    exec_obs = stage_obs.exec_obs
    cache_hit = bool(exec_obs.cache_hit) if exec_obs is not None else False
    attempts = (
        exec_obs.attempts
        if exec_obs is not None
        else (0 if cache_hit or stage_obs.status != "succeeded" else 1)
    )
    transport = exec_obs.transport_mode if exec_obs is not None else "unknown"
    http_status = exec_obs.http_status if exec_obs is not None else None
    extracted = (
        _extract_response_dict(stage_obs.result)
        if stage_obs.status == "succeeded"
        else _empty_response_dict()
    )
    request_fact = _build_request_fact(
        stage_obs, cache_hit=cache_hit, transport=transport
    )
    response_fact = {
        "status": stage_obs.status,
        "attempts": attempts,
        "http_status": http_status,
        **extracted,
        "error_code": (
            _safe_reason(error_code, "nl2sql_failed")
            if error_code is not None
            else None
        ),
    }
    hook.record_stage(
        "nl2sql",
        {
            "stage_key": "nl2sql",
            "role_key": "nl2sql_service",
            "stage_status": stage_obs.status,
            "source": request_fact["source"],
            "attempts": attempts,
            "service_version": extracted["service_version"],
            "service_version_verified": extracted["service_version_verified"],
            "data_snapshot_version": extracted["data_snapshot_version"],
            "data_snapshot_verified": extracted["data_snapshot_verified"],
            "display_truncated": extracted["display_truncated"],
            "full_result_verified": extracted["full_result_verified"],
            "empty_table": extracted["empty_table"],
            "request_fact": request_fact,
            "response_fact": response_fact,
            "isolation": dict(hook.isolation_metadata),
        },
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Key-safe asynchronous client for the Phytomni HTTP run API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from mcp_server_phytomni.contracts.deep_genome import (
    DEEP_GENOME_PROGRESS_FIELDS,
    DeepGenomeReportSnapshot,
    sanitize_nonnegative_int,
)
from mcp_server_phytomni.runtime.locale import SupportedLocale

_RUN_STATUSES = frozenset(
    {"running", "input_required", "succeeded", "failed", "cancelled"}
)
_REPORT_STAGES = frozenset({"waiting_for_brief_gene", "intermediate", "final"})
_REPORT_COMPLETENESS = frozenset({"none", "partial", "complete"})
_REPORT_STATES = frozenset({"none", "intermediate", "final", "degraded"})

__all__ = [
    "HttpClientError",
    "PhytomniHttpClient",
    "RunProtocolError",
    "RunSnapshot",
    "SupportedLocale",
    "SubmittedRun",
]


class HttpClientError(RuntimeError):
    """Raised for transport failures or unexpected HTTP statuses."""


class RunProtocolError(HttpClientError):
    """Raised when a successful response does not match the run contract."""


@dataclass(frozen=True)
class SubmittedRun:
    """Accepted run identity returned by the asynchronous submit endpoint."""

    run_id: str | None
    task_ids: tuple[str, ...] = ()
    status: str | None = None
    tracking_degraded: bool = False


@dataclass(frozen=True)
class _RunIdentity:
    """Identity fields shared by one public run snapshot."""

    run_id: str
    status: str


@dataclass(frozen=True)
class _RunAnswer:
    """Answer field kept ahead of the shared report projection."""

    answer: str | None = None


@dataclass(frozen=True)
class _RunReport(DeepGenomeReportSnapshot, _RunAnswer):
    """Report fields shared by one public run snapshot."""


@dataclass(frozen=True)
class _RunHealth:
    """Progress and degradation fields shared by one public snapshot."""

    progress: Mapping[str, int | bool | str] = field(default_factory=dict)
    degraded: bool = False
    degraded_reason: str | None = None
    failures: tuple[Mapping[str, str], ...] = ()


@dataclass(frozen=True)
class RunSnapshot(_RunHealth, _RunReport, _RunIdentity):
    """Public run state without remote child identities or raw payloads."""

    report_state: str | None = None
    failure_count: int | None = None


class PhytomniHttpClient:
    """Call authenticated asynchronous run endpoints without leaking secrets.

    The optional ``httpx.AsyncClient`` is caller-owned and is never closed by
    this wrapper. When it is omitted, a private client is created lazily and
    closed by the async context manager.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = _normalize_base_url(base_url)
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api key is required")
        self._api_key = api_key
        self._client = client
        self._owns_client = client is None

    def __repr__(self) -> str:
        """Return a representation that omits the API key and URL query."""
        return f"PhytomniHttpClient(base_url={self._base_url!r})"

    async def __aenter__(self) -> PhytomniHttpClient:
        """Return this client for async context-manager use."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> None:
        """Close only the private HTTP client, never an injected client."""
        del exc_type, exc, traceback
        await self.aclose()

    async def aclose(self) -> None:
        """Close the private transport when one was created by this wrapper."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def submit(
        self,
        agent: str,
        arguments: Mapping[str, Any],
        *,
        locale: SupportedLocale | None = None,
    ) -> SubmittedRun:
        """Submit one agent run and validate its accepted identity."""
        if not isinstance(agent, str) or not agent.strip():
            raise ValueError("agent is required")
        if not isinstance(arguments, Mapping):
            raise TypeError("arguments must be a mapping")
        request_body: dict[str, Any] = {"arguments": dict(arguments)}
        if locale is not None:
            request_body["locale"] = locale
        payload = await self._request(
            "POST",
            ("v1", "agents", agent, "runs"),
            expected_status=202,
            json_body=request_body,
        )
        response = _require_mapping(payload, "submit")
        run_id = _optional_text(response.get("id"))
        task_ids = _optional_task_ids(response.get("task_ids"))
        status = _optional_status(response.get("status"))
        tracking_degraded = response.get("degraded_tracking") is True
        if run_id is None and not (task_ids and tracking_degraded):
            raise RunProtocolError(
                "accepted run has neither durable id nor degraded task ids"
            )
        return SubmittedRun(
            run_id=run_id,
            task_ids=task_ids,
            status=status,
            tracking_degraded=tracking_degraded,
        )

    async def get_run(self, run_id: str) -> RunSnapshot:
        """Read one owner-scoped run snapshot without remote polling."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run id is required")
        payload = await self._request(
            "GET",
            ("v1", "runs", run_id),
            expected_status=200,
        )
        body = _require_mapping(payload, "run")
        resolved_run_id = _required_text(body.get("run_id"), "run id")
        if resolved_run_id != run_id:
            raise RunProtocolError("run response identity mismatch")
        status = body.get("status")
        if not isinstance(status, str) or status not in _RUN_STATUSES:
            raise RunProtocolError("run response has an unsupported status")

        return _new_run_snapshot(
            resolved_run_id, status, _optional_mapping(body, "result")
        )

    async def _request(
        self,
        method: str,
        path_parts: Sequence[str],
        *,
        expected_status: int,
        json_body: Mapping[str, Any] | None = None,
    ) -> Any:
        """Issue one request and return decoded JSON without echoing data."""
        client = self._get_client()
        try:
            response = await client.request(
                method,
                self._url(path_parts),
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=json_body,
            )
        except httpx.TimeoutException:
            raise HttpClientError("HTTP request timed out") from None
        except httpx.RequestError:
            raise HttpClientError("HTTP request failed") from None
        if response.status_code != expected_status:
            raise HttpClientError(
                f"HTTP request failed with status {response.status_code}"
            )
        try:
            return response.json()
        except ValueError:
            raise RunProtocolError(
                "HTTP response was not valid JSON"
            ) from None

    def _get_client(self) -> httpx.AsyncClient:
        """Return the injected or lazily-created transport."""
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    def _url(self, path_parts: Sequence[str]) -> str:
        """Build a path-only URL with each dynamic component quoted."""
        path = self._base_url
        for part in path_parts:
            path = f"{path}/{quote(part, safe='')}"
        return path


def _new_run_snapshot(
    run_id: str, status: str, result: Mapping[str, Any]
) -> RunSnapshot:
    """Project only display text, report state and bounded progress."""
    formatted = _optional_mapping(result, "formatted")
    answer = _optional_text(formatted.get("answer"))
    metadata = _optional_mapping(formatted, "metadata")
    genome = _optional_mapping(metadata, "deep_genome")
    execution = _optional_mapping(result, "execution")
    report = _optional_mapping(execution, "report")
    state = _optional_choice(
        report.get("state"), _REPORT_STATES, "report state", "none"
    )
    stage = _optional_choice(
        genome.get("stage"),
        _REPORT_STAGES,
        "report stage",
        "waiting_for_brief_gene",
    )
    intermediate = (
        stage == "intermediate" if genome else state == "intermediate"
    )
    final = state == "final" and (not genome or stage == "final")
    return RunSnapshot(
        run_id=run_id,
        status=status,
        answer=answer,
        intermediate_report=answer if intermediate else None,
        final_report=answer if final else None,
        report_stage=stage,
        report_completeness=_optional_choice(
            genome.get("completeness"),
            _REPORT_COMPLETENESS,
            "report completeness",
            "none",
        ),
        report_revision=sanitize_nonnegative_int(genome.get("revision")),
        report_updated_at=_optional_text(genome.get("updated_at")),
        progress=_public_progress(genome.get("progress")),
        degraded=(
            report.get("degraded") is True
            or genome.get("degraded") is True
            or state == "degraded"
        ),
        report_state=state if report else None,
        failure_count=(
            sanitize_nonnegative_int(genome["failure_count"])
            if "failure_count" in genome
            else None
        ),
    )


def _normalize_base_url(value: str) -> str:
    """Normalize a base URL while discarding query and fragment components."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("base URL is required")
    parsed = urlsplit(value.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("base URL must use HTTP or HTTPS")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base URL credentials are not supported")
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    """Require a JSON object without echoing its contents."""
    if not isinstance(value, Mapping):
        raise RunProtocolError(f"{label} response must be a JSON object")
    return value


def _optional_mapping(
    parent: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    """Allow absent or null blocks, but reject malformed objects."""
    value = parent.get(key)
    return {} if value is None else _require_mapping(value, key)


def _required_text(value: Any, label: str) -> str:
    """Require a nonblank string field."""
    if not isinstance(value, str) or not value.strip():
        raise RunProtocolError(f"{label} is missing or invalid")
    return value


def _optional_text(value: Any) -> str | None:
    """Return a nonblank string field or ``None``."""
    if isinstance(value, str) and value.strip():
        return value
    return None


def _optional_status(value: Any) -> str | None:
    """Validate an optional submit status."""
    if value is None:
        return None
    if value not in _RUN_STATUSES:
        raise RunProtocolError("submit response has an unsupported status")
    return value


def _optional_task_ids(value: Any) -> tuple[str, ...]:
    """Validate optional accepted task identifiers."""
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RunProtocolError("submit task_ids must be a JSON array")
    task_ids: list[str] = []
    for item in value:
        task_ids.append(_required_text(item, "submit task id"))
    return tuple(task_ids)


def _optional_choice(
    value: Any,
    choices: frozenset[str],
    label: str,
    default: str,
) -> str:
    """Return a validated public enum or its safe default."""
    if value is None:
        return default
    if not isinstance(value, str) or value not in choices:
        raise RunProtocolError(f"{label} is invalid")
    return value


def _public_progress(value: Any) -> Mapping[str, int | bool | str]:
    """Keep only the documented public progress keys and value types."""
    if not isinstance(value, Mapping):
        return {}
    projected: dict[str, int | bool | str] = {}
    planning = value.get("planning_complete")
    if isinstance(planning, bool):
        projected["planning_complete"] = planning
    brief_status = _optional_text(value.get("brief_gene_status"))
    if brief_status:
        projected["brief_gene_status"] = brief_status
    for key in DEEP_GENOME_PROGRESS_FIELDS[2:]:
        item = value.get(key)
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            projected[key] = item
    return projected

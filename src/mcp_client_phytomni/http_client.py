# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Key-safe asynchronous client for the Phytomni HTTP run API."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from mcp_server_phytomni.contracts.deep_genome import (
    DEEP_GENOME_PROGRESS_FIELDS,
    DeepGenomeReportSnapshot,
    sanitize_nonnegative_int,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    ConsumerNegotiation,
    assert_no_consumer_conflation,
    extract_delivery_view_from_payload,
    negotiate_consumer,
    strip_transport_private_fields,
)
from mcp_server_phytomni.runtime.locale import SupportedLocale

from .claim_reader import (
    DEFAULT_STREAM_CHUNK_BYTES,
    ClaimTransportError,
    EvidenceRef,
    ReadOptions,
    VerifiedContent,
    ViewRenewalResult,
    build_page_query_params,
    extract_delivery_from_formatted,
    extract_reference_from_delivery,
    parse_json_object_bytes,
    read_verified,
    validate_same_origin_url,
    validate_verification_request_mapping,
    verify_inline_delivery,
)

_RUN_STATUSES = frozenset(
    {"running", "input_required", "succeeded", "failed", "cancelled"}
)
_REPORT_STAGES = frozenset({"waiting_for_brief_gene", "intermediate", "final"})
_REPORT_COMPLETENESS = frozenset({"none", "partial", "complete"})
_REPORT_STATES = frozenset({"none", "intermediate", "final", "degraded"})

__all__ = [
    "HttpClaimEvidenceReader",
    "HttpClientError",
    "PhytomniHttpClient",
    "RunProtocolError",
    "RunSnapshot",
    "SupportedLocale",
    "SubmittedRun",
    "VerifiedRunEvidence",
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


@dataclass(frozen=True)
class VerifiedRunEvidence:
    """Run snapshot paired with verified C3 v2 evidence or an explicit gap."""

    snapshot: RunSnapshot
    delivery_state: str | None = None
    verified_claims: VerifiedContent | None = None
    claim_evidence_ref: EvidenceRef | None = None
    unavailable_reason: str | None = None
    delivery_view: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class _RunDeliveryContext:
    execution_id: str | None = None
    mode: Literal["stream", "page"] = "stream"
    options: ReadOptions | None = None


class HttpClaimEvidenceReader:
    """Same-origin reader for authorized HTTP claim-evidence routes."""

    def __init__(
        self,
        owner: PhytomniHttpClient,
        *,
        execution_id: str | None = None,
        service_owner: str | None = None,
    ) -> None:
        self._owner = owner
        self._execution_id = execution_id
        self._service_owner = _normalize_service_owner(service_owner)

    def _path_parts(self, ref: EvidenceRef) -> tuple[str, ...]:
        exec_id = self._execution_id
        if exec_id is None and ref.answer_identity.kind == "v2":
            exec_id = ref.answer_identity.execution_id
        if exec_id is not None:
            return (
                "v2",
                "executions",
                exec_id,
                "targets",
                "artifact",
                ref.id,
                "content",
            )
        return ("v1", "claim-evidence", ref.id)

    async def open_content(self, ref: EvidenceRef) -> AsyncIterator[bytes]:
        """Stream canonical bundle bytes without following any redirect."""
        async for chunk in self._owner.stream_claim_bytes(
            self._path_parts(ref),
            service_owner=self._service_owner,
        ):
            yield chunk

    async def read_page(
        self,
        ref: EvidenceRef,
        *,
        view: Literal["inventory", "detail"],
        claim_id: str | None = None,
        cursor: str | None = None,
        page_size: int | None = None,
    ) -> Mapping[str, Any]:
        """Fetch one same-origin paginated claim-evidence response."""
        params = build_page_query_params(view, claim_id, cursor, page_size)
        return await self._owner.request_claim_json(
            self._path_parts(ref),
            params=params,
            service_owner=self._service_owner,
        )

    async def renew_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Renew an authorized view reference over same-origin HTTP."""
        exec_id = self._execution_id
        if exec_id is None and ref.answer_identity.kind == "v2":
            exec_id = ref.answer_identity.execution_id
        return await self._owner.renew_claim_view(
            ref.verification_id,
            artifact_id=ref.id,
            execution_id=exec_id,
            service_owner=self._service_owner,
        )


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
        service_owner: str | None = None,
        delivery_contract: ConsumerNegotiation | None = None,
    ) -> None:
        self._base_url = _normalize_base_url(base_url)
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api key is required")
        self._api_key = api_key
        self._service_owner = _normalize_service_owner(service_owner)
        self._delivery_contract = delivery_contract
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
        verification: Mapping[str, Any] | None = None,
    ) -> SubmittedRun:
        """Submit one agent run and validate its accepted identity."""
        if not isinstance(agent, str) or not agent.strip():
            raise ValueError("agent is required")
        if not isinstance(arguments, Mapping):
            raise TypeError("arguments must be a mapping")
        request_body: dict[str, Any] = {"arguments": dict(arguments)}
        if locale is not None:
            request_body["locale"] = locale
        if verification is not None:
            validated_ver = validate_verification_request_mapping(verification)
            if validated_ver["request_kind"] == "recheck" and arguments:
                raise ValueError("recheck cannot include business arguments")
            request_body["verification"] = validated_ver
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

    async def recheck(
        self,
        source_id: str,
        *,
        agent: str,
        locale: SupportedLocale | None = None,
        idempotency_key: str | None = None,
    ) -> Mapping[str, Any]:
        """Request an immutable historical recheck with no fake query."""
        if not isinstance(agent, str) or not agent.strip():
            raise ValueError("agent is required")
        verification = validate_verification_request_mapping(
            {"request_kind": "recheck", "recheck_of": source_id}
        )
        body: dict[str, Any] = {"arguments": {}, "verification": verification}
        if locale is not None:
            body["locale"] = locale
        extra_headers = (
            {"Idempotency-Key": idempotency_key}
            if idempotency_key is not None
            else None
        )
        payload = await self._request(
            "POST",
            ("v1", "agents", agent, "runs"),
            expected_status=200,
            json_body=body,
            extra_headers=extra_headers,
        )
        return _require_mapping(payload, "recheck")

    async def get_run(self, run_id: str) -> RunSnapshot:
        """Read one owner-scoped run snapshot without remote polling."""
        snapshot, _delivery, _view = await self._get_run_and_delivery(run_id)
        return snapshot

    async def get_delivery_view(self, run_id: str) -> dict[str, Any] | None:
        """Read and validate one separated delivery view for ``run_id``."""
        _snapshot, _delivery, view = await self._get_run_and_delivery(run_id)
        return dict(view) if view is not None else None

    def claim_reader(
        self, *, execution_id: str | None = None
    ) -> HttpClaimEvidenceReader:
        """Return a same-origin reader bound to this HTTP client."""
        return HttpClaimEvidenceReader(self, execution_id=execution_id)

    async def read_claim_evidence(
        self,
        ref: EvidenceRef,
        *,
        execution_id: str | None = None,
        mode: Literal["stream", "page"] = "stream",
        options: ReadOptions | None = None,
    ) -> VerifiedContent:
        """Fetch and verify one authorized C3 v2 reference same-origin."""
        reader = self.claim_reader(execution_id=execution_id)
        return await read_verified(ref, reader, mode=mode, options=options)

    async def renew_claim_view(
        self,
        verification_id: str,
        *,
        artifact_id: str | None = None,
        execution_id: str | None = None,
        answer_id: str | None = None,
        service_owner: str | None = None,
    ) -> ViewRenewalResult:
        """Re-authorize and renew a C3 v2 view reference same-origin."""
        if execution_id is not None and artifact_id is not None:
            path_parts: Sequence[str] = (
                "v2",
                "executions",
                execution_id,
                "targets",
                "artifact",
                artifact_id,
                "content",
            )
            params: dict[str, Any] = {"view": "renew"}
        elif artifact_id is not None:
            path_parts = ("v1", "claim-evidence", artifact_id)
            params = {"view": "renew"}
        else:
            path_parts = (
                "v1",
                "claim-evidence",
                "records",
                verification_id,
                "view",
            )
            params = {"answer_id": answer_id} if answer_id else {}
        payload = await self.request_claim_json(
            path_parts, params=params, service_owner=service_owner
        )
        return ViewRenewalResult.from_mapping(payload)

    def _claim_headers(
        self,
        path_parts: Sequence[str],
        *,
        service_owner: str | None = None,
    ) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if path_parts and path_parts[0] == "v2":
            owner = (
                service_owner
                if service_owner is not None
                else self._service_owner
            )
            if owner is None:
                raise ClaimTransportError("v2_service_owner_required")
            headers["X-Phyto-Owner"] = owner
        return headers

    async def stream_claim_bytes(
        self,
        path_parts: Sequence[str],
        *,
        service_owner: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream one same-origin no-redirect claim-evidence GET body."""
        url = self._claim_url(path_parts)
        headers = self._claim_headers(path_parts, service_owner=service_owner)
        client = self._get_client()
        try:
            async with client.stream(
                "GET",
                url,
                headers=headers,
                follow_redirects=False,
            ) as response:
                _check_claim_response_status(response.status_code)
                async for chunk in response.aiter_bytes(
                    chunk_size=DEFAULT_STREAM_CHUNK_BYTES
                ):
                    if chunk:
                        yield chunk
        except httpx.TimeoutException:
            raise ClaimTransportError("read_timeout") from None
        except httpx.RequestError:
            raise ClaimTransportError("http_request_failed") from None

    async def fetch_run_claim_evidence(
        self,
        run_id: str,
        *,
        execution_id: str | None = None,
        mode: Literal["stream", "page"] = "stream",
        options: ReadOptions | None = None,
    ) -> VerifiedRunEvidence:
        """Read one run snapshot and verify any public claim_delivery."""
        snapshot, delivery, view = await self._get_run_and_delivery(run_id)
        if not isinstance(delivery, Mapping):
            return VerifiedRunEvidence(snapshot=snapshot, delivery_view=view)
        ctx = _RunDeliveryContext(
            execution_id=execution_id, mode=mode, options=options
        )
        verified = await self._verify_run_delivery(snapshot, delivery, ctx)
        if view is None:
            return verified
        return VerifiedRunEvidence(
            snapshot=verified.snapshot,
            delivery_state=verified.delivery_state,
            verified_claims=verified.verified_claims,
            claim_evidence_ref=verified.claim_evidence_ref,
            unavailable_reason=verified.unavailable_reason,
            delivery_view=view,
        )

    async def _verify_run_delivery(
        self,
        snapshot: RunSnapshot,
        delivery: Mapping[str, Any],
        ctx: _RunDeliveryContext,
    ) -> VerifiedRunEvidence:
        state = delivery.get("delivery_state")
        if state == "unavailable":
            raw_reason = delivery.get("unavailable_reason")
            reason = (
                raw_reason
                if isinstance(raw_reason, str) and raw_reason.strip()
                else "unavailable"
            )
            return VerifiedRunEvidence(
                snapshot=snapshot,
                delivery_state="unavailable",
                unavailable_reason=reason,
            )
        if state == "inline":
            try:
                verified = verify_inline_delivery(delivery)
            except (ClaimTransportError, ValueError, RuntimeError) as exc:
                return VerifiedRunEvidence(
                    snapshot=snapshot,
                    delivery_state="inline",
                    unavailable_reason=getattr(
                        exc, "reason_code", "invalid_inline_delivery"
                    ),
                )
            return VerifiedRunEvidence(
                snapshot=snapshot,
                delivery_state="inline",
                verified_claims=verified,
            )
        if state == "reference":
            return await self._verify_run_reference(snapshot, delivery, ctx)
        return VerifiedRunEvidence(
            snapshot=snapshot,
            delivery_state=str(state) if state is not None else None,
            unavailable_reason="invalid_delivery_state",
        )

    async def _verify_run_reference(
        self,
        snapshot: RunSnapshot,
        delivery: Mapping[str, Any],
        ctx: _RunDeliveryContext,
    ) -> VerifiedRunEvidence:
        try:
            ref = extract_reference_from_delivery(delivery)
        except (ClaimTransportError, ValueError, RuntimeError) as exc:
            return VerifiedRunEvidence(
                snapshot=snapshot,
                delivery_state="reference",
                unavailable_reason=getattr(
                    exc, "reason_code", "invalid_evidence_ref"
                ),
            )
        if snapshot.status == "running":
            return VerifiedRunEvidence(
                snapshot=snapshot,
                delivery_state="reference",
                claim_evidence_ref=ref,
            )
        try:
            verified = await self.read_claim_evidence(
                ref,
                execution_id=ctx.execution_id,
                mode=ctx.mode,
                options=ctx.options,
            )
        except (ClaimTransportError, ValueError, RuntimeError) as exc:
            return VerifiedRunEvidence(
                snapshot=snapshot,
                delivery_state="reference",
                claim_evidence_ref=ref,
                unavailable_reason=getattr(
                    exc, "reason_code", "claim_read_failed"
                ),
            )
        return VerifiedRunEvidence(
            snapshot=snapshot,
            delivery_state="reference",
            verified_claims=verified,
            claim_evidence_ref=ref,
        )

    async def _get_run_and_delivery(
        self, run_id: str
    ) -> tuple[
        RunSnapshot, Mapping[str, Any] | None, Mapping[str, Any] | None
    ]:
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
        result = _optional_mapping(body, "result")
        delivery_view = _validated_delivery_view(body)
        snapshot = _new_run_snapshot(resolved_run_id, status, result)
        formatted = _optional_mapping(result, "formatted")
        delivery = extract_delivery_from_formatted(formatted)
        return snapshot, delivery, delivery_view

    async def request_claim_json(
        self,
        path_parts: Sequence[str],
        *,
        params: Mapping[str, Any],
        service_owner: str | None = None,
    ) -> Mapping[str, Any]:
        """Issue a same-origin no-redirect GET returning a JSON object."""
        url = self._claim_url(path_parts)
        headers = self._claim_headers(path_parts, service_owner=service_owner)
        client = self._get_client()
        try:
            async with client.stream(
                "GET",
                url,
                headers=headers,
                params=dict(params),
                follow_redirects=False,
            ) as response:
                _check_claim_response_status(response.status_code)
                chunks: list[bytes] = []
                async for chunk in response.aiter_bytes(
                    chunk_size=DEFAULT_STREAM_CHUNK_BYTES
                ):
                    if chunk:
                        chunks.append(chunk)
        except httpx.TimeoutException:
            raise ClaimTransportError("read_timeout") from None
        except httpx.RequestError:
            raise ClaimTransportError("http_request_failed") from None
        return parse_json_object_bytes(b"".join(chunks))

    def _claim_url(self, path_parts: Sequence[str]) -> str:
        """Build and same-origin verify one path-only claim-evidence URL."""
        for part in path_parts:
            if not _is_safe_path_segment(part):
                raise ClaimTransportError("external_url_rejected")
        return validate_same_origin_url(self._base_url, self._url(path_parts))

    async def _request(
        self,
        method: str,
        path_parts: Sequence[str],
        *,
        expected_status: int,
        json_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> Any:
        """Issue one request and return decoded JSON without echoing data."""
        client = self._get_client()
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self._delivery_contract is not None:
            contract = self._delivery_contract
            allowed = negotiate_consumer(contract).allowed_v2
            cap_names = tuple(
                name
                for name in (
                    "supports_correction_invalidation",
                    "supports_independent_axes",
                    "supports_late_delivery_link",
                    "supports_separated_groups",
                )
                if getattr(contract, name) is True
            )
            headers[DELIVERY_CONTRACT_HEADER] = contract.contract_version
            headers[DELIVERY_CONFIRMED_HEADER] = "true" if allowed else "false"
            headers[DELIVERY_CAPS_HEADER] = (
                ",".join(cap_names) if cap_names else "none"
            )
        if extra_headers:
            headers.update(extra_headers)
        try:
            response = await client.request(
                method,
                self._url(path_parts),
                headers=headers,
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


def _is_safe_path_segment(part: Any) -> bool:
    """Return whether one claim URL path segment is strictly safe."""
    if not isinstance(part, str) or not part or part in (".", ".."):
        return False
    return not any(token in part for token in ("://", "/", "@"))


def _check_claim_response_status(status_code: int) -> None:
    """Reject redirects and non-200 statuses with safe reason codes."""
    if 300 <= status_code < 400:
        raise ClaimTransportError("redirect_rejected")
    if status_code != 200:
        raise ClaimTransportError(f"http_status_{status_code}")


def _validated_delivery_view(
    body: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Reject merged, conflated, or private-key-leaking views before scrub."""
    raw_view = extract_delivery_view_from_payload(body, strip=False)
    if raw_view is None:
        return None
    violations = assert_no_consumer_conflation(raw_view)
    if violations:
        raise RunProtocolError(
            f"delivery view violates contract: {violations[0]}"
        )
    return strip_transport_private_fields(raw_view)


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


def _normalize_service_owner(value: str | None) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not value.strip()
        or "\r" in value
        or "\n" in value
    ):
        raise ValueError("service_owner must be a non-blank header value")
    return value.strip()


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

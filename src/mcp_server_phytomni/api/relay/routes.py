# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Upstream-facing /v1/relay router for the credential-injecting relay.

The router is always mounted; a per-request guard re-reads RELAY_ENABLED
so the surface is hidden by default and an operator can disable it
mid-incident without restarting a worker. It exposes a liveness probe
plus the OpenAI-family (transparent) and platform-family (envelope)
relay routes, each scope-gated and forwarding through the core.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, Response
from mcp.shared.exceptions import McpError
from starlette.requests import Request

from ...agents.shared.gauss import gauss_query
from ...auth.iam import get_token
from ...common.relay_client import is_opaque_relay_text
from ...config.defaults import ApiConfig, DeepGenomeConfig
from ...config.settings import get_sensitive_config
from ...runtime.genome_execution._platform_config import is_isolated_config
from ...runtime.genome_execution.coordinator import (
    verify_relay_final_binding,
)
from ...runtime.genome_execution.platform import (
    RELAY_ISOLATED_HEADER,
    RELAY_PREBIND_HEADER,
    PlatformPrebindError,
    RelayMintContext,
    RelayPrebindContext,
    RelayVerifyContext,
    extract_relay_prebind_token,
    get_relay_authority,
    mint_relay_prebind_proof,
    verify_relay_prebind_request,
)
from ...runtime.genome_execution.time_budget import (
    RELAY_TIMEOUT_PROJECTION_HEADER,
    TimeBudgetError,
    validate_relay_timeout_body,
)
from ...runtime.outbound import OutboundPoolName
from ...runtime.outbound.lifecycle import resolve_deployment_manifest_summary
from ...runtime.request_context import current_request_id
from ..auth import ApiPrincipal, relay_scope_satisfied
from ._c5_dispatch import (
    RelayLeafSpec,
    relay_leaf_scope,
)
from .audit import RelayAuditRecord, get_audit_store
from .css import add_css_routes
from .deps import (
    read_relay_body,
    relay_enabled_guard,
    require_relay_access,
)
from .forward import (
    RelayErrorMode,
    RelayInjectionStrategy,
    RelayUpstream,
    build_relay_query,
    forward_relay_request,
    validate_relay_path_segment,
)
from .obs import add_obs_routes
from .research_grants import ResearchGrantStore
from .research_input import (
    add_research_input_routes,
    get_research_grant_store,
)

__all__ = [
    "create_relay_router",
    "relay_enabled_guard",
    "require_relay_access",
    "read_relay_body",
]


@dataclass(frozen=True, slots=True)
class _OpenAIRelaySpec:
    """Configuration for one OpenAI-family relay route."""

    name: str
    path: str
    method: str
    url_field: str
    key_field: str
    model_field: str
    pool: OutboundPoolName


@dataclass(frozen=True, slots=True)
class _PlatformRelaySpec:
    """Configuration for one platform-family relay route."""

    name: str
    path: str
    method: str
    url_attr: str
    inject_kind: str
    region_attr: str | None
    pool: OutboundPoolName


@dataclass(frozen=True, slots=True)
class _AnalysisLifecycleSpec:
    """Configuration for one analysis lifecycle relay route."""

    path: str
    method: str
    query_allow: tuple[str, ...]
    operation: str
    pool: OutboundPoolName


# OpenAI-family relay services: each fronts an upstream the operator
# reaches with an Authorization: Bearer key, with the SDK path appended
# to the configured base URL. The customer query string is never carried
# onto the operator-credentialed call (the upstream URL is config-only).
_OPENAI_RELAYS = (
    _OpenAIRelaySpec(
        name="llm",
        path="chat/completions",
        method="POST",
        url_field="BASE_URL",
        key_field="API_KEY",
        model_field="MODEL_ID",
        pool=OutboundPoolName.LLM,
    ),
    _OpenAIRelaySpec(
        name="coder",
        path="chat/completions",
        method="POST",
        url_field="CODER_URL",
        key_field="CODER_API_KEY",
        model_field="CODER_MODEL",
        pool=OutboundPoolName.LLM,
    ),
    _OpenAIRelaySpec(
        name="embed",
        path="embeddings",
        method="POST",
        url_field="EMBED_URL",
        key_field="EMBED_API_KEY",
        model_field="EMBED_MODEL",
        pool=OutboundPoolName.LLM,
    ),
)

# Platform-family relay services (ENVELOPE mode): the configured URL is
# the POST target verbatim (no path appended). inject kind is one of
# "none" (upstream is unauthenticated) or "iam" (X-Auth-Token via
# get_token, with the optional region attr).
_PLATFORM_RELAYS = (
    _PlatformRelaySpec(
        name="database",
        path="nl2sql",
        method="POST",
        url_attr="DATABASE_URL",
        inject_kind="iam",
        region_attr=None,
        pool=OutboundPoolName.NL2SQL,
    ),
    _PlatformRelaySpec(
        name="analysis",
        path="tasks",
        method="POST",
        url_attr="ANALYSIS_URL",
        inject_kind="iam",
        region_attr="ANALYSIS_REGION",
        pool=OutboundPoolName.ANALYSIS_CONTROL,
    ),
)

_PRIVATE_RESEARCH_KEYS = frozenset(
    ("research_grant_sidecar", "research_input_grants", "research_grants")
    + ("exact_reference", "grant_id", "snapshot_digest")
    + ("parent_run_id", "execution_fingerprint")
)


@dataclass(frozen=True, slots=True)
class _ResearchSidecarBinding:
    """Parsed operator-private binding carried by a Research sidecar."""

    parent_run_id: str
    execution_fingerprint: str
    expected: Mapping[str, tuple[str, str, str]]


async def _relay_no_inject() -> dict[str, str]:
    """Inject no operator credential (the upstream is unauthenticated)."""
    return {}


def _build_platform_inject(
    kind: str, region: str | None
) -> RelayInjectionStrategy:
    """Build the per-service injection strategy for a platform route.

    ``none`` injects nothing; ``iam`` mints an IAM ``X-Auth-Token`` via
    ``get_token`` (with the service's region when one applies).
    """
    if kind == "none":
        return _relay_no_inject

    async def _iam_inject() -> dict[str, str]:
        token = await get_token(region=region) if region else await get_token()
        return {"X-Auth-Token": token}

    return _iam_inject


def _openai_relay_handler(
    spec: _OpenAIRelaySpec,
) -> Callable[..., Awaitable[Response]]:
    """Build a TRANSPARENT relay handler for one OpenAI-family service.

    The handler is scope-gated, reads the body under the byte budget,
    injects the operator Bearer key, and forwards to the config base URL
    with ``path`` appended (the client query is dropped — the upstream
    URL is config-resolved only).
    """

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access(spec.name)),
    ) -> Response:
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        sensitive = get_sensitive_config()
        base = getattr(sensitive, spec.url_field).rstrip("/")
        key = getattr(sensitive, spec.key_field).get_secret_value()
        relay_bound_model = getattr(sensitive, spec.model_field)
        body, configured_model = _bind_operator_model(body, relay_bound_model)
        deployment = resolve_deployment_manifest_summary(
            getattr(config, "DEPLOYMENT_MANIFEST_PATH", None),
            service_alias=spec.name,
        )

        async def _inject() -> dict[str, str]:
            return {"Authorization": f"Bearer {key}"}

        return await forward_relay_request(
            request=request,
            body=body,
            upstream=RelayUpstream(
                url=f"{base}/{spec.path}",
                error_mode=RelayErrorMode.TRANSPARENT,
                service=spec.name,
                inject_headers=_inject,
                pool=spec.pool,
            ),
            principal=principal,
            audit_store=get_audit_store(config.RELAY_AUDIT_DB_PATH),
            configured_model=configured_model,
            relay_bound_model=relay_bound_model,
            deployment_verified_version=(
                deployment.deployment_verified_version
            ),
            missing_evidence_reason=deployment.missing_evidence_reason,
            service_alias=deployment.service_alias,
            policy_version=deployment.build_version,
        )

    return _handler


def _bind_operator_model(body: bytes, model: str) -> tuple[bytes, str]:
    """Capture requested model and bind the operator-owned model."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(
            status_code=400, detail="invalid OpenAI relay request"
        ) from None
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="invalid OpenAI relay request"
        )
    raw_configured = payload.get("model")
    configured_model = (
        raw_configured.strip()[:128]
        if isinstance(raw_configured, str) and raw_configured.strip()
        else "unknown"
    )
    payload["model"] = model
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return encoded, configured_model


def _platform_relay_handler(
    spec: _PlatformRelaySpec,
) -> Callable[..., Awaitable[Response]]:
    """Build an ENVELOPE relay handler for one platform-family service.

    The handler is scope-gated, reads the body under the byte budget,
    forwards it verbatim to the config-resolved URL (used as-is, no path
    appended, no client query), and injects the per-service credential.
    """

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access(spec.name)),
    ) -> Response:
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        return await _forward_platform_body(
            request=request,
            body=body,
            principal=principal,
            spec=spec,
        )

    return _handler


def _prebind_now_epoch() -> int:
    """Return the current integer UTC epoch seconds for prebind checks."""
    return int(time.time())


def _analysis_prebind_handler() -> Callable[..., Awaitable[Response]]:
    """Build the operator-attested prebind handler for isolated analysis."""

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("analysis")),
    ) -> Response:
        started = time.monotonic()
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        try:
            dg_cfg = DeepGenomeConfig()
            cfg_isolated = bool(
                is_isolated_config(dg_cfg) or is_isolated_config(config)
            )
            proof = mint_relay_prebind_proof(
                body,
                RelayMintContext(
                    owner_id=principal.user_id,
                    key_prefix=principal.key_prefix,
                    config=dg_cfg,
                    now=_prebind_now_epoch(),
                    authority=get_relay_authority(
                        isolated=cfg_isolated, config=dg_cfg
                    ),
                    isolated=cfg_isolated,
                ),
            )
        except PlatformPrebindError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.code
            ) from None
        entry = RelayAuditRecord(
            request_id=current_request_id() or "",
            user_id=principal.user_id,
            key_prefix=principal.key_prefix,
            service="analysis",
            operation="analysis_prebind",
            status_code=200,
            duration_ms=int((time.monotonic() - started) * 1000),
            request_body=json.dumps(
                {
                    "compute_resource": proof.compute_resource,
                    "generation": proof.generation,
                }
            ),
        )
        get_audit_store(config.RELAY_AUDIT_DB_PATH).record(entry)
        return JSONResponse({"prebind_proof": proof.to_dict()})

    return _handler


def _extract_analysis_prebind(
    request: Request, body: bytes
) -> tuple[bytes, RelayPrebindContext | None]:
    """Extract and strip an optional prebind envelope from an analysis POST."""
    try:
        return extract_relay_prebind_token(
            body,
            header_value=request.headers.get(RELAY_PREBIND_HEADER),
            isolated_header=request.headers.get(RELAY_ISOLATED_HEADER),
        )
    except PlatformPrebindError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.code
        ) from None


def _resolve_relay_server_generations(config: object) -> tuple[int, int]:
    """Return authoritative server-side (auth_gen, maintenance_gen)."""
    auth_gen = int(getattr(config, "AUTH_GENERATION", 1))
    maint_gen = int(getattr(config, "MAINTENANCE_GENERATION", 0))
    return auth_gen, maint_gen


def _verify_analysis_prebind(
    context: RelayPrebindContext | None,
    bound_body: bytes,
    principal: ApiPrincipal,
    *,
    request: Request | None = None,
) -> None:
    """Reject prebound analysis submits if proof or operator app drifted."""
    owner_scope = f"{principal.user_id}:{principal.key_prefix}"
    cfg = DeepGenomeConfig()
    cfg_isolated = bool(
        is_isolated_config(cfg) or is_isolated_config(ApiConfig())
    )
    if request is not None:
        iso_hdr = (request.headers.get(RELAY_ISOLATED_HEADER) or "").strip()
        eff_isolated = iso_hdr == "1" or cfg_isolated
        srv_auth, srv_maint = _resolve_relay_server_generations(cfg)
        final_check = verify_relay_final_binding(
            request.headers,
            owner_scope=owner_scope,
            isolated=eff_isolated,
            server_auth_generation=srv_auth,
            server_maintenance_generation=srv_maint,
        )
        if not final_check.allowed:
            raise HTTPException(
                status_code=final_check.status_code, detail=final_check.code
            )
    if context is None:
        return
    try:
        verify_relay_prebind_request(
            context,
            bound_body,
            RelayVerifyContext(
                owner_scope=owner_scope,
                owner_id=principal.user_id,
                config=cfg,
                now=_prebind_now_epoch(),
                authority=get_relay_authority(
                    isolated=cfg_isolated, config=cfg
                ),
                isolated=cfg_isolated,
            ),
        )
    except PlatformPrebindError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.code
        ) from None


def _validate_analysis_timeout(request: Request, body: bytes) -> bytes:
    """Validate and strip an optional unit-bearing timeout projection."""
    try:
        return validate_relay_timeout_body(
            body,
            header_value=request.headers.get(RELAY_TIMEOUT_PROJECTION_HEADER),
            now=_prebind_now_epoch(),
            platform_config=DeepGenomeConfig(),
        )
    except TimeBudgetError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.code
        ) from None


def _research_analysis_relay_handler(
    spec: _PlatformRelaySpec,
) -> Callable[..., Awaitable[Response]]:
    """Build the analysis submit handler with grant-store injection."""

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("analysis")),
        grant_store: ResearchGrantStore = Depends(get_research_grant_store),
    ) -> Response:
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        body = _unwrap_research_analysis_body(body, principal, grant_store)
        body, prebind_ctx = _extract_analysis_prebind(request, body)
        body = _bind_operator_analysis_app(body)
        _verify_analysis_prebind(prebind_ctx, body, principal, request=request)
        body = _validate_analysis_timeout(request, body)
        return await _forward_platform_body(
            request=request,
            body=body,
            principal=principal,
            spec=spec,
        )

    return _handler


def _bind_operator_analysis_app(body: bytes) -> bytes:
    """Resolve a child compute tier to the operator-owned analysis app UUID."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(
            status_code=400, detail="invalid analysis relay request"
        ) from None
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="invalid analysis relay request"
        )
    compute_resource = payload.pop("compute_resource", None)
    app_ids = DeepGenomeConfig().APP_ID
    if (
        not isinstance(compute_resource, str)
        or compute_resource not in app_ids
    ):
        raise HTTPException(
            status_code=400, detail="invalid analysis relay request"
        )
    payload["tool_id"] = app_ids[compute_resource]
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


async def _forward_platform_body(
    request: Request,
    body: bytes,
    principal: ApiPrincipal,
    spec: _PlatformRelaySpec,
) -> Response:
    """Forward one already-read platform body through the relay core."""
    config = ApiConfig()
    platform = DeepGenomeConfig()
    region = getattr(platform, spec.region_attr) if spec.region_attr else None
    upstream = RelayUpstream(
        url=getattr(platform, spec.url_attr),
        error_mode=RelayErrorMode.ENVELOPE,
        service=spec.name,
        inject_headers=_build_platform_inject(spec.inject_kind, region),
        pool=spec.pool,
    )
    return await forward_relay_request(
        request=request,
        body=body,
        upstream=upstream,
        principal=principal,
        audit_store=get_audit_store(config.RELAY_AUDIT_DB_PATH),
    )


def _unwrap_research_analysis_body(
    body: bytes,
    principal: ApiPrincipal,
    grant_store: ResearchGrantStore,
) -> bytes:
    """Verify a private sidecar and return only its Analyst request bytes."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        return body
    if not isinstance(payload, dict) or "research_input_grants" not in payload:
        return body
    if set(payload) != {"analysis_request", "research_input_grants"}:
        raise _invalid_research_sidecar()
    if not relay_scope_satisfied(principal.scopes, "research-input"):
        raise HTTPException(status_code=403, detail="insufficient scope")
    analysis_request = payload.get("analysis_request")
    sidecar = payload.get("research_input_grants")
    _verify_research_sidecar(principal, sidecar, grant_store)
    if not isinstance(analysis_request, dict):
        raise _invalid_research_sidecar()
    if _contains_private_grant_key(analysis_request):
        raise _invalid_research_sidecar()
    return json.dumps(
        analysis_request, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _verify_research_sidecar(
    principal: ApiPrincipal,
    sidecar: object,
    grant_store: ResearchGrantStore,
) -> None:
    """Require exactly one active grant row per sidecar object."""
    binding = _parse_research_sidecar(sidecar)
    rows = _read_research_grant_rows(grant_store, tuple(binding.expected))
    now = datetime.now(UTC).isoformat()
    if len(rows) != len(binding.expected):
        raise _invalid_research_sidecar()
    for row in rows:
        if not _grant_row_matches(row, principal, binding, now):
            raise _invalid_research_sidecar()


def _parse_research_sidecar(
    sidecar: object,
) -> _ResearchSidecarBinding:
    """Parse strict sidecar bindings without exposing their values."""
    if not isinstance(sidecar, dict) or set(sidecar) != {
        "schema_version",
        "parent_run_id",
        "execution_fingerprint",
        "objects",
    }:
        raise _invalid_research_sidecar()
    parent_run_id = sidecar["parent_run_id"]
    execution_fingerprint = sidecar["execution_fingerprint"]
    objects = sidecar["objects"]
    if (
        sidecar["schema_version"] != 1
        or not is_opaque_relay_text(parent_run_id)
        or not is_opaque_relay_text(execution_fingerprint)
        or not isinstance(objects, list)
        or not objects
    ):
        raise _invalid_research_sidecar()
    expected: dict[str, tuple[str, str, str]] = {}
    dataset_ids: set[str] = set()
    references: set[str] = set()
    for item in objects:
        grant_id, binding = _parse_research_sidecar_object(item)
        dataset_id, exact_reference, _ = binding
        if (
            dataset_id in dataset_ids
            or exact_reference in references
            or grant_id in expected
        ):
            raise _invalid_research_sidecar()
        dataset_ids.add(dataset_id)
        references.add(exact_reference)
        expected[grant_id] = binding
    return _ResearchSidecarBinding(
        parent_run_id=parent_run_id,
        execution_fingerprint=execution_fingerprint,
        expected=expected,
    )


def _parse_research_sidecar_object(
    item: object,
) -> tuple[str, tuple[str, str, str]]:
    """Parse one exact grant object from a private sidecar."""
    if not isinstance(item, dict) or set(item) != {
        "dataset_id",
        "exact_reference",
        "grant_id",
        "snapshot_digest",
    }:
        raise _invalid_research_sidecar()
    values = tuple(
        item[field]
        for field in (
            "dataset_id",
            "exact_reference",
            "grant_id",
            "snapshot_digest",
        )
    )
    if not all(is_opaque_relay_text(value) for value in values):
        raise _invalid_research_sidecar()
    dataset_id, exact_reference, grant_id, snapshot_digest = values
    return grant_id, (dataset_id, exact_reference, snapshot_digest)


def _grant_row_matches(
    row: sqlite3.Row,
    principal: ApiPrincipal,
    binding: _ResearchSidecarBinding,
    now: str,
) -> bool:
    """Compare one private row against its exact sidecar binding."""
    grant_id = row["grant_id"]
    expected_values = binding.expected.get(grant_id)
    if expected_values is None:
        return False
    return _grant_context_matches(row, principal, binding) and (
        _grant_is_unexpired(row["expires_at"], now)
        and tuple(
            row[field]
            for field in ("dataset_id", "exact_reference", "snapshot_digest")
        )
        == expected_values
    )


def _grant_context_matches(
    row: sqlite3.Row,
    principal: ApiPrincipal,
    binding: _ResearchSidecarBinding,
) -> bool:
    """Compare principal/run/execution/schema/state binding fields."""
    return (
        row["principal_key_prefix"] == principal.key_prefix
        and row["parent_run_id"] == binding.parent_run_id
        and row["execution_fingerprint"] == binding.execution_fingerprint
        and row["grant_schema_version"] == 3
        and row["state"] == "active"
    )


def _read_research_grant_rows(
    grant_store: ResearchGrantStore,
    grant_ids: tuple[str, ...],
) -> list[sqlite3.Row]:
    """Read only binding columns from the operator-private grant table."""
    placeholders = ",".join("?" for _ in grant_ids)
    query = (
        "SELECT grant_id, principal_key_prefix, parent_run_id, "
        "execution_fingerprint, dataset_id, exact_reference, "
        "snapshot_digest, state, expires_at, grant_schema_version "
        "FROM research_object_grants "
        f"WHERE grant_id IN ({placeholders})"
    )
    try:
        with closing(sqlite3.connect(grant_store.db_path)) as connection:
            connection.row_factory = sqlite3.Row
            return list(connection.execute(query, grant_ids))
    except (OSError, sqlite3.Error):
        raise _invalid_research_sidecar() from None


def _grant_is_unexpired(expires_at: object, now: str) -> bool:
    """Compare store timestamps without accepting malformed expiry data."""
    if not isinstance(expires_at, str):
        return False
    try:
        return datetime.fromisoformat(expires_at) > datetime.fromisoformat(now)
    except ValueError:
        return False


def _contains_private_grant_key(value: object) -> bool:
    """Reject a nested private sidecar instead of forwarding it upstream."""
    if isinstance(value, Mapping):
        return any(
            key in _PRIVATE_RESEARCH_KEYS or _contains_private_grant_key(child)
            for key, child in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_private_grant_key(child) for child in value)
    return False


def _invalid_research_sidecar() -> HTTPException:
    """Build one non-disclosing sidecar rejection."""
    return HTTPException(
        status_code=400, detail="invalid research grant sidecar"
    )


# Analysis-platform lifecycle ops. The client task id is validated and
# appended to ANALYSIS_URL (the submit base); the op suffix follows, with
# an IAM X-Auth-Token for the analysis region. ``logs`` opts its task_name
# query key back in; status/terminate carry no client query.
_ANALYSIS_LIFECYCLE = (
    _AnalysisLifecycleSpec(
        path="/{task_id}",
        method="GET",
        query_allow=(),
        operation="analysis_status",
        pool=OutboundPoolName.ANALYSIS_STATUS,
    ),
    _AnalysisLifecycleSpec(
        path="/{task_id}/logs",
        method="GET",
        query_allow=("task_name",),
        operation="analysis_logs",
        pool=OutboundPoolName.ANALYSIS_STATUS,
    ),
    _AnalysisLifecycleSpec(
        path="/{task_id}/tasks/{task_name}/instances",
        method="GET",
        query_allow=(),
        operation="analysis_task_instances",
        pool=OutboundPoolName.ANALYSIS_STATUS,
    ),
    _AnalysisLifecycleSpec(
        path="/{task_id}/terminate",
        method="POST",
        query_allow=(),
        operation="analysis_terminate",
        pool=OutboundPoolName.ANALYSIS_CONTROL,
    ),
)


async def _forward_analysis_lifecycle(
    spec: _AnalysisLifecycleSpec,
    lifecycle_path: str,
    request: Request,
    principal: ApiPrincipal,
) -> Response:
    """Forward one validated analysis lifecycle path with IAM injection."""
    config = ApiConfig()
    body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
    platform = DeepGenomeConfig()
    url = f"{platform.ANALYSIS_URL}{lifecycle_path}"
    query = build_relay_query(request.url.query, spec.query_allow)
    if query:
        url = f"{url}?{query}"
    upstream = RelayUpstream(
        url=url,
        error_mode=RelayErrorMode.ENVELOPE,
        service="analysis",
        inject_headers=_build_platform_inject("iam", platform.ANALYSIS_REGION),
        pool=spec.pool,
        operation=spec.operation,
    )
    return await forward_relay_request(
        request=request,
        body=body,
        upstream=upstream,
        principal=principal,
        audit_store=get_audit_store(config.RELAY_AUDIT_DB_PATH),
    )


def _analysis_lifecycle_handler(
    spec: _AnalysisLifecycleSpec,
) -> Callable[..., Awaitable[Response]]:
    """Build an IAM-injected handler for one analysis-lifecycle op.

    Scope-gated on ``relay:analysis``, the handler validates the client
    path segments, appends ``suffix`` (and the allowlisted query, if any)
    to the config ANALYSIS_URL, and injects the operator IAM token for the
    analysis region. The upstream URL is server-resolved: the only
    client-derived parts are validated path segments plus allowlisted keys.
    """
    if "{task_name}" in spec.path:

        async def _handler(
            task_id: str,
            task_name: str,
            request: Request,
            principal: ApiPrincipal = Depends(
                require_relay_access("analysis")
            ),
        ) -> Response:
            safe_id = validate_relay_path_segment(task_id, field="task_id")
            safe_task = validate_relay_path_segment(
                task_name, field="task_name"
            )
            lifecycle_path = spec.path.format(
                task_id=safe_id, task_name=safe_task
            )
            return await _forward_analysis_lifecycle(
                spec, lifecycle_path, request, principal
            )

        return _handler

    async def _single_handler(
        task_id: str,
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("analysis")),
    ) -> Response:
        safe_id = validate_relay_path_segment(task_id, field="task_id")
        lifecycle_path = spec.path.format(task_id=safe_id)
        return await _forward_analysis_lifecycle(
            spec, lifecycle_path, request, principal
        )

    _single_handler.__name__ = "_handler"
    return _single_handler


def _bi_query_handler() -> Callable[..., Awaitable[Response]]:
    """Build the server-side BI query handler (no HTTP forward).

    Scope-gated on ``relay:bi``, the handler reads ``{"sql": ...}`` under
    the byte budget, runs it against GaussDB via ``gauss_query``, and
    returns the envelope. A driver error is converted to the
    ``{"message": "sql error", "data": []}`` envelope at this HTTP edge
    (gauss_query raises McpError in-process). Audit records metadata only.
    """

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("bi")),
    ) -> Response:
        started = time.monotonic()
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        try:
            sql = json.loads(body)["sql"]
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail="missing sql") from exc
        if not isinstance(sql, str) or not sql.strip():
            raise HTTPException(status_code=400, detail="invalid sql")
        try:
            with relay_leaf_scope(
                RelayLeafSpec(
                    metering_boundary="relay_bi",
                    call_category="database",
                    counts_against_tool_budget=True,
                    service="bi",
                    operation="bi_query",
                )
            ):
                payload = await gauss_query(sql)
        except McpError:
            payload = {"message": "sql error", "data": []}
        entry = RelayAuditRecord(
            request_id=current_request_id() or "",
            user_id=principal.user_id,
            key_prefix=principal.key_prefix,
            service="bi",
            operation="bi_query",
            status_code=200,
            duration_ms=int((time.monotonic() - started) * 1000),
            request_body=json.dumps({"sql_len": len(sql)}),
        )
        get_audit_store(config.RELAY_AUDIT_DB_PATH).record(entry)
        return JSONResponse(payload)

    return _handler


def create_relay_router() -> APIRouter:
    """Build the ``/v1/relay`` router gated by the enable kill-switch.

    Returns:
        An ``APIRouter`` whose every route runs ``relay_enabled_guard``
        first, exposing a liveness probe and the OpenAI-family relay
        routes (llm / coder / embed).
    """
    router = APIRouter(
        prefix="/v1/relay",
        dependencies=[Depends(relay_enabled_guard)],
    )

    @router.get("/healthz")
    async def relay_healthz() -> dict[str, str]:
        """Return a relay liveness signal when the relay is enabled."""
        return {"status": "ok"}

    # Literal research-grant routes must precede every parameterized relay
    # registration so capability and object-grant paths cannot be shadowed.
    add_research_input_routes(router)

    for openai_spec in _OPENAI_RELAYS:
        router.add_api_route(
            f"/{openai_spec.name}/{openai_spec.path}",
            _openai_relay_handler(openai_spec),
            methods=[openai_spec.method],
        )

    for platform_spec in _PLATFORM_RELAYS:
        handler = (
            _research_analysis_relay_handler(platform_spec)
            if platform_spec.name == "analysis"
            and platform_spec.path == "tasks"
            else _platform_relay_handler(platform_spec)
        )
        router.add_api_route(
            f"/{platform_spec.name}/{platform_spec.path}",
            handler,
            methods=[platform_spec.method],
        )

    router.add_api_route("/bi/query", _bi_query_handler(), methods=["POST"])
    router.add_api_route(
        "/analysis/prebind", _analysis_prebind_handler(), methods=["POST"]
    )

    # Registered after the literal /analysis/tasks submit route so a POST to
    # it matches the submit, not the {task_id} param route.
    for lifecycle_spec in _ANALYSIS_LIFECYCLE:
        router.add_api_route(
            f"/analysis{lifecycle_spec.path}",
            _analysis_lifecycle_handler(lifecycle_spec),
            methods=[lifecycle_spec.method],
        )

    add_css_routes(router)
    add_obs_routes(router)

    return router

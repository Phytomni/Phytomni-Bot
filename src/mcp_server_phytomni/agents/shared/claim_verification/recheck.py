# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable append-only historical recheck for registered C3 records."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Final, TypedDict, Unpack

from ....contracts.claim_evidence import ID_PATTERN, VerificationRequest
from ._check_types import CheckExecutionOptions
from ._recheck_support import (
    IdempotencyLookup,
    RecheckPrerequisiteError,
    RecheckReasonCode,
    RecheckSourceRegistry,
    RegisteredVerificationSource,
    SourceLifecycleFlags,
    SourceManifestState,
    assert_no_d32_fallback,
    build_effective_corpus,
    build_recheck_inventory,
    fail,
    validate_source_and_access,
    verify_answer_text,
    verify_materials_for_recheck,
)
from ._service_support import (
    BundleHeader,
    CacheScope,
    VerificationCache,
    build_cache_key,
    build_evidence_bundle,
    combined_cancel_event,
    resolve_verification_id,
    store_if_cacheable,
)
from .checks import EvidenceVerifier, check_claims
from .materials import MaterialAccess
from .outcomes import assess_delivery, summarize
from .request import resolve_request
from .types import (
    AccessContext,
    AdmissionOptions,
    CheckResult,
    Corpus,
    FrozenAnswer,
    Inventory,
    VerificationOutputs,
    VerificationPlan,
    VerificationRecordMeta,
    VerificationRun,
)

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_ALLOWED_RECHECK_KWARGS: Final[frozenset[str]] = frozenset(
    {
        "source_registry",
        "material_access",
        "answer_text",
        "answer_loader",
        "expected_agent",
        "verifier",
        "options",
        "verification_id",
        "idempotency_key",
        "cache",
        "retrievable",
        "timeout_seconds",
        "cancel_event",
        "publish",
        "publish_binding",
        "policy",
    }
)


class RecheckKwargs(TypedDict, total=False):
    """Allowed collaborators and controls for ``recheck``."""

    source_registry: RecheckSourceRegistry
    material_access: MaterialAccess | None
    answer_text: str | None
    answer_loader: (
        Callable[[RegisteredVerificationSource, AccessContext], str | None]
        | None
    )
    expected_agent: str | None
    verifier: EvidenceVerifier | None
    options: CheckExecutionOptions | None
    verification_id: str | None
    idempotency_key: str | None
    cache: VerificationCache | None
    retrievable: bool
    timeout_seconds: float | None
    cancel_event: asyncio.Event | None
    publish: bool
    publish_binding: Any | None
    policy: Any | None


@dataclass(frozen=True, slots=True)
class _FinalizeContext:
    source: RegisteredVerificationSource
    answer: FrozenAnswer
    corpus: Corpus
    inventory: Inventory
    plan: VerificationPlan


class InMemoryRecheckRegistry:
    """In-memory ``RecheckSourceRegistry`` for isolated unit tests."""

    def __init__(self) -> None:
        self._sources: dict[str, RegisteredVerificationSource] = {}
        self._published: dict[str, VerificationRun] = {}
        self._idempotency: dict[
            tuple[str, str | None, str], tuple[str, str, str]
        ] = {}

    def register(self, source: RegisteredVerificationSource) -> None:
        """Register one immutable source record without copying raw text."""
        self._sources[source.source_id] = source

    def load_source(
        self, source_id: str, access: AccessContext
    ) -> RegisteredVerificationSource | None:
        """Return registered metadata for ``source_id`` if present."""
        del access
        return self._sources.get(source_id)

    def lookup_idempotent(
        self, lookup: IdempotencyLookup
    ) -> VerificationRun | None:
        """Return prior recheck run or raise on conflicting key reuse."""
        existing = self._idempotency.get(
            (lookup.owner_id, lookup.tenant_id, lookup.idempotency_key)
        )
        if existing is None:
            return None
        prior_src, prior_agent, prior_ver_id = existing
        if prior_src != lookup.source_id or prior_agent != lookup.agent:
            raise fail("recheck_idempotency_conflict", lookup.source_id)
        return self._published.get(prior_ver_id)

    def publish_recheck(
        self,
        run: VerificationRun,
        access: AccessContext,
        *,
        idempotency_key: str | None = None,
        binding: Any | None = None,
    ) -> None:
        """Append one new recheck record without touching the parent."""
        del binding
        assert run.verification_id is not None
        assert run.parent_verification_id is not None
        self._published[run.verification_id] = run
        if idempotency_key is not None:
            key = (access.owner_id, access.tenant_id, idempotency_key)
            self._idempotency[key] = (
                run.parent_verification_id,
                run.plan.agent,
                run.verification_id,
            )


def _reject_extra_kwargs(kwargs: dict[str, object]) -> None:
    extra = set(kwargs) - _ALLOWED_RECHECK_KWARGS
    if extra:
        raise TypeError(
            f"unexpected keyword argument(s): {', '.join(sorted(extra))}"
        )


def _resolve_answer_text(
    source: RegisteredVerificationSource,
    access: AccessContext,
    kwargs: RecheckKwargs,
) -> str | None:
    explicit = kwargs.get("answer_text")
    if explicit is not None:
        return explicit
    loader = kwargs.get("answer_loader")
    if callable(loader):
        return loader(source, access)
    return None


def _lookup_idempotent(
    registry: RecheckSourceRegistry,
    source: RegisteredVerificationSource,
    access: AccessContext,
    idempotency_key: str | None,
) -> VerificationRun | None:
    if idempotency_key is None:
        return None
    lookup_fn = getattr(registry, "lookup_idempotent", None)
    if not callable(lookup_fn):
        return None
    result = lookup_fn(
        IdempotencyLookup(
            owner_id=access.owner_id,
            tenant_id=access.tenant_id,
            source_id=source.source_id,
            agent=source.agent,
            idempotency_key=idempotency_key,
        )
    )
    return result if isinstance(result, VerificationRun) else None


def _build_recheck_plan(
    source: RegisteredVerificationSource, access: AccessContext
) -> VerificationPlan:
    return resolve_request(
        source.agent,
        None,
        VerificationRequest(
            request_kind="recheck", recheck_of=source.source_id
        ),
        options=AdmissionOptions(access=access, locked_at_routing=True),
    )


def _effective_options(
    base_opts: CheckExecutionOptions,
    cancel_event: asyncio.Event | None,
    timeout_seconds: float | None,
) -> CheckExecutionOptions:
    if timeout_seconds is None:
        return replace(base_opts, cancel_event=cancel_event)
    if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    return replace(
        base_opts,
        timeout_seconds=min(base_opts.timeout_seconds, timeout_seconds),
        cancel_event=cancel_event,
    )


def _finalize_recheck_run(
    ctx: _FinalizeContext,
    checks: CheckResult,
    ver_id: str,
    retrievable: bool,
) -> VerificationRun:
    summary = summarize(ctx.inventory, checks)
    bundle = build_evidence_bundle(
        ctx.answer,
        ctx.corpus,
        ctx.inventory,
        checks,
        BundleHeader(
            verification_id=ver_id,
            record_kind="recheck",
            parent_verification_id=ctx.source.source_id,
            scope_summary=f"recheck:parent={ctx.source.source_id}",
        ),
    )
    draft = VerificationRun(
        plan=ctx.plan,
        answer=ctx.answer,
        outputs=VerificationOutputs(
            inventory=ctx.inventory,
            corpus=ctx.corpus,
            checks=checks,
            summary=summary,
            bundle=bundle,
        ),
        meta=VerificationRecordMeta(
            verification_id=ver_id,
            record_kind="recheck",
            parent_verification_id=ctx.source.source_id,
        ),
    )
    delivery = assess_delivery(ctx.plan, draft, retrievable)
    return replace(draft, outputs=replace(draft.outputs, delivery=delivery))


def _publish_recheck(
    registry: RecheckSourceRegistry,
    run: VerificationRun,
    access: AccessContext,
    kwargs: RecheckKwargs,
) -> None:
    if not kwargs.get("publish", True):
        return
    publisher = getattr(registry, "publish_recheck", None)
    if not callable(publisher):
        return
    publisher(
        run,
        access,
        idempotency_key=kwargs.get("idempotency_key"),
        binding=kwargs.get("publish_binding"),
    )


async def _execute_and_store(
    ctx: _FinalizeContext,
    registry: RecheckSourceRegistry,
    access: AccessContext,
    kwargs: RecheckKwargs,
) -> VerificationRun:
    base_opts = kwargs.get("options") or CheckExecutionOptions()
    retrievable = kwargs.get("retrievable", True)
    cache = kwargs.get("cache")
    cache_key = (
        build_cache_key(
            ctx.answer,
            ctx.corpus,
            ctx.plan,
            access,
            CacheScope(
                "recheck",
                ctx.source.source_id,
                base_opts.redact_restricted_snippets,
            ),
        )
        if cache is not None and retrievable
        else None
    )
    if cache is not None and cache_key is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
    async with combined_cancel_event(
        base_opts.cancel_event, kwargs.get("cancel_event")
    ) as cancel_event:
        eff_opts = _effective_options(
            base_opts, cancel_event, kwargs.get("timeout_seconds")
        )
        checks = await check_claims(
            ctx.inventory,
            ctx.corpus,
            ctx.plan,
            access=kwargs.get("material_access"),
            verifier=kwargs.get("verifier"),
            options=eff_opts,
        )
    assert_no_d32_fallback(checks, ctx.source.source_id)
    ver_id = resolve_verification_id(
        kwargs.get("verification_id"), "rechk", avoid=ctx.source.source_id
    )
    run = _finalize_recheck_run(ctx, checks, ver_id, retrievable)
    _publish_recheck(registry, run, access, kwargs)
    return store_if_cacheable(cache, cache_key, run, retrievable=retrievable)


async def recheck(
    source_id: str,
    access: AccessContext,
    **kwargs: Unpack[RecheckKwargs],
) -> VerificationRun:
    """Re-verify an immutable original record using original materials only.

    Always verifies caller ownership/tenant, material permissions, live
    material existence, version/hash fingerprints, and visible answer SHA-256
    before running checks or consulting any idempotency/cache hit. Never
    applies D32's inaccessible-citation completion exception, never calls
    retrieval or generation, and never mutates the original record.
    """
    _reject_extra_kwargs(dict(kwargs))
    if not isinstance(access, AccessContext):
        raise TypeError("access must be an AccessContext")
    if not isinstance(source_id, str) or not _ID_RE.fullmatch(source_id):
        raise fail("recheck_source_not_found")
    registry = kwargs.get("source_registry")
    if registry is None:
        raise fail("recheck_source_not_found", source_id)
    source = validate_source_and_access(
        source_id,
        registry.load_source(source_id, access),
        access,
        expected_agent=kwargs.get("expected_agent"),
    )
    answer = verify_answer_text(
        source, _resolve_answer_text(source, access, kwargs)
    )
    corpus = build_effective_corpus(source, access)
    verify_materials_for_recheck(
        source,
        corpus,
        access,
        kwargs.get("material_access"),
        policy=kwargs.get("policy"),
    )
    prior = _lookup_idempotent(
        registry, source, access, kwargs.get("idempotency_key")
    )
    if prior is not None:
        return prior
    ctx = _FinalizeContext(
        source=source,
        answer=answer,
        corpus=corpus,
        inventory=build_recheck_inventory(source),
        plan=_build_recheck_plan(source, access),
    )
    return await _execute_and_store(ctx, registry, access, kwargs)


__all__ = [
    "recheck",
    "RecheckKwargs",
    "InMemoryRecheckRegistry",
    "RecheckSourceRegistry",
    "RegisteredVerificationSource",
    "SourceManifestState",
    "SourceLifecycleFlags",
    "IdempotencyLookup",
    "RecheckPrerequisiteError",
    "RecheckReasonCode",
]

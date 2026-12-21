# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Single-pass C3 verification orchestration and independent supplements."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, TypedDict, Unpack

from ....contracts.claim_evidence import ClaimInventoryItem, EvidenceBundle
from ._check_types import CheckExecutionOptions
from ._service_supplement import (
    BindingCheckResult,
    SupplementRetriever,
    build_initial_supplement_claims,
    check_supplement_authorization,
    deduplicate_supplement_rows,
    normalize_supplement_docs,
    validate_parent_run,
    validate_supplement_bindings,
)
from ._service_support import (
    BundleHeader,
    CacheScope,
    CallInterruptedError,
    TriggerDecision,
    VerificationCache,
    attach_candidate_locators,
    await_with_controls,
    build_cache_key,
    build_evidence_bundle,
    combined_cancel_event,
    evaluate_auto_trigger,
    extract_with_controls,
    is_cacheable_run,
    is_nested_verification_scope,
    resolve_access_context,
    resolve_verification_id,
    scope_summary_for,
)
from .checks import EvidenceVerifier, check_claims
from .materials import MaterialAccess, freeze_corpus
from .outcomes import assess_delivery, summarize
from .request import lock_plan_at_routing
from .types import (
    AccessContext,
    CheckResult,
    Corpus,
    Delivery,
    DeliveryAssessment,
    DuplicateEvidenceRecord,
    FrozenAnswer,
    InternalInventoryStatus,
    InternalVerificationStatus,
    Inventory,
    SegmentClaimExtractor,
    Summary,
    VerificationOutputs,
    VerificationPlan,
    VerificationRecordMeta,
    VerificationRun,
)

_ALLOWED_VERIFY_KWARGS: Final[frozenset[str]] = frozenset(
    {
        "access",
        "extractor",
        "verifier",
        "options",
        "access_context",
        "cache",
        "verification_id",
        "supplement_retriever",
        "retrievable",
        "timeout_seconds",
        "cancel_event",
    }
)
_ALLOWED_SUPP_KWARGS: Final[frozenset[str]] = frozenset(
    {
        "retriever",
        "access",
        "verifier",
        "options",
        "access_context",
        "protocol_approved",
        "cache",
        "verification_id",
        "retrievable",
        "timeout_seconds",
        "cancel_event",
        "supplement_claims",
    }
)


class VerifyAnswerKwargs(TypedDict, total=False):
    """Optional collaborators and controls for ``verify_answer``."""

    access: MaterialAccess | None
    extractor: SegmentClaimExtractor | None
    verifier: EvidenceVerifier | None
    options: CheckExecutionOptions | None
    access_context: AccessContext | None
    cache: VerificationCache | None
    verification_id: str | None
    supplement_retriever: SupplementRetriever | None
    retrievable: bool
    timeout_seconds: float | None
    cancel_event: asyncio.Event | None


class VerifySupplementKwargs(TypedDict, total=False):
    """Collaborators and authorization controls for supplement runs."""

    retriever: SupplementRetriever
    access: MaterialAccess | None
    verifier: EvidenceVerifier | None
    options: CheckExecutionOptions | None
    access_context: AccessContext | None
    protocol_approved: bool
    cache: VerificationCache | None
    verification_id: str | None
    retrievable: bool
    timeout_seconds: float | None
    cancel_event: asyncio.Event | None
    supplement_claims: Sequence[ClaimInventoryItem] | None


@dataclass(frozen=True, slots=True)
class _ExecControls:
    access: MaterialAccess | None
    verifier: EvidenceVerifier | None
    options: CheckExecutionOptions
    cancel_event: asyncio.Event | None
    deadline: float | None


@dataclass(frozen=True, slots=True)
class _InitialResult:
    answer: FrozenAnswer
    corpus: Corpus
    plan: VerificationPlan
    outputs: tuple[Inventory, CheckResult, TriggerDecision]
    verification_id: str
    retrievable: bool


@dataclass(frozen=True, slots=True)
class _SupplementContext:
    parent_run: VerificationRun
    plan: VerificationPlan
    ver_id: str
    access_context: AccessContext | None
    retrievable: bool


@dataclass(frozen=True, slots=True)
class _FailPayload:
    inventory: Inventory | None = None
    checks: CheckResult | None = None
    summary: Summary | None = None
    bundle: EvidenceBundle | None = None
    corpus: Corpus | None = None
    duplicate_evidence: tuple[DuplicateEvidenceRecord, ...] = ()


def _reject_extra_kwargs(
    kwargs: dict[str, object], allowed: frozenset[str]
) -> None:
    extra = set(kwargs) - allowed
    if extra:
        raise TypeError(
            f"unexpected keyword argument(s): {', '.join(sorted(extra))}"
        )


def _validate_initial_plan(
    answer: FrozenAnswer, plan: VerificationPlan
) -> VerificationPlan:
    if plan.recheck_of is not None:
        raise ValueError(
            "recheck plans must be executed through a dedicated recheck path"
        )
    return lock_plan_at_routing(plan, answer.agent)


def _make_deadline(timeout_seconds: float | None) -> float | None:
    if timeout_seconds is None:
        return None
    if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    return asyncio.get_running_loop().time() + timeout_seconds


def _effective_check_options(
    controls: _ExecControls,
) -> CheckExecutionOptions | None:
    if controls.deadline is None:
        return replace(controls.options, cancel_event=controls.cancel_event)
    remaining = controls.deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        return None
    return replace(
        controls.options,
        timeout_seconds=min(controls.options.timeout_seconds, remaining),
        cancel_event=controls.cancel_event,
    )


async def _run_initial_checks(
    inventory: Inventory,
    corpus: Corpus,
    plan: VerificationPlan,
    decision: TriggerDecision,
    controls: _ExecControls,
) -> tuple[Inventory, CheckResult]:
    if inventory.inventory_status == "incomplete" and (
        inventory.incomplete_reason in ("cancelled", "timed_out")
    ):
        return inventory, CheckResult(
            claim_outcomes=inventory.claims,
            verification_status="incomplete",
            incomplete_reason=inventory.incomplete_reason,
        )
    if not decision.should_verify:
        enriched = attach_candidate_locators(
            inventory, corpus, controls.access, controls.cancel_event
        )
        return enriched, CheckResult(
            claim_outcomes=enriched.claims,
            verification_status="not_requested",
        )
    effective_opts = _effective_check_options(controls)
    if effective_opts is None:
        return inventory, CheckResult(
            claim_outcomes=inventory.claims,
            verification_status="incomplete",
            incomplete_reason="timed_out",
        )
    checks = await check_claims(
        inventory,
        corpus,
        plan,
        access=controls.access,
        verifier=controls.verifier,
        options=effective_opts,
    )
    return inventory, checks


def _mark_unapproved_supplement(
    checks: CheckResult, plan: VerificationPlan
) -> tuple[CheckResult, bool]:
    if plan.supplement_requested and not plan.supplement_authorized:
        if checks.verification_status == "incomplete":
            return checks, True
        return (
            replace(
                checks,
                verification_status="incomplete",
                incomplete_reason="supplement_not_authorized",
            ),
            False,
        )
    return checks, False


def _finalize_initial_run(result: _InitialResult) -> VerificationRun:
    inventory, checks, decision = result.outputs
    final_checks, extra_unauth_note = _mark_unapproved_supplement(
        checks, result.plan
    )
    summary = summarize(inventory, final_checks)
    if extra_unauth_note and (
        "supplement_not_authorized" not in summary.notes
    ):
        summary = replace(
            summary,
            notes=(*summary.notes, "supplement_not_authorized"),
        )
    bundle = build_evidence_bundle(
        result.answer,
        result.corpus,
        inventory,
        final_checks,
        BundleHeader(
            verification_id=result.verification_id,
            record_kind="initial",
            parent_verification_id=None,
            scope_summary=scope_summary_for(result.plan, decision),
        ),
    )
    draft = VerificationRun(
        plan=result.plan,
        answer=result.answer,
        outputs=VerificationOutputs(
            inventory=inventory,
            corpus=result.corpus,
            checks=final_checks,
            summary=summary,
            bundle=bundle,
        ),
        meta=VerificationRecordMeta(
            verification_id=result.verification_id,
            record_kind="initial",
            parent_verification_id=None,
        ),
    )
    delivery = assess_delivery(result.plan, draft, result.retrievable)
    return replace(draft, outputs=replace(draft.outputs, delivery=delivery))


def _store_if_cacheable(
    cache: VerificationCache | None,
    cache_key: str | None,
    run: VerificationRun,
    *,
    retrievable: bool,
) -> VerificationRun:
    if (
        cache is not None
        and cache_key is not None
        and is_cacheable_run(run, retrievable=retrievable)
    ):
        cache.put(cache_key, run)
    return run


def _initial_cache_key(
    answer: FrozenAnswer,
    corpus: Corpus,
    plan: VerificationPlan,
    kwargs: VerifyAnswerKwargs,
    base_opts: CheckExecutionOptions,
) -> str | None:
    if kwargs.get("cache") is None or not kwargs.get("retrievable", True):
        return None
    access_ctx = resolve_access_context(corpus, kwargs.get("access_context"))
    return build_cache_key(
        answer,
        corpus,
        plan,
        access_ctx,
        CacheScope("initial", None, base_opts.redact_restricted_snippets),
    )


async def _execute_initial_pipeline(
    answer: FrozenAnswer,
    corpus: Corpus,
    locked_plan: VerificationPlan,
    kwargs: VerifyAnswerKwargs,
    base_opts: CheckExecutionOptions,
) -> tuple[Inventory, CheckResult, TriggerDecision]:
    deadline = _make_deadline(kwargs.get("timeout_seconds"))
    async with combined_cancel_event(
        base_opts.cancel_event, kwargs.get("cancel_event")
    ) as cancel_event:
        inventory = await extract_with_controls(
            answer,
            locked_plan,
            kwargs.get("extractor"),
            cancel_event,
            deadline,
        )
        decision = evaluate_auto_trigger(locked_plan, answer, inventory)
        controls = _ExecControls(
            kwargs.get("access"),
            kwargs.get("verifier"),
            base_opts,
            cancel_event,
            deadline,
        )
        inv_out, checks = await _run_initial_checks(
            inventory, corpus, locked_plan, decision, controls
        )
    return inv_out, checks, decision


async def verify_answer(
    answer: FrozenAnswer,
    corpus: Corpus,
    plan: VerificationPlan,
    **kwargs: Unpack[VerifyAnswerKwargs],
) -> VerificationRun:
    """Orchestrate single-pass extraction and existing-evidence checking.

    Never invokes outbound supplemental retrieval, even when
    ``supplement_retriever`` is supplied or ``plan.supplement_authorized`` is
    ``True``. Authorized supplement runs execute separately through
    ``run_supplement_verification``.
    """
    _reject_extra_kwargs(dict(kwargs), _ALLOWED_VERIFY_KWARGS)
    locked_plan = _validate_initial_plan(answer, plan)
    resolve_access_context(corpus, kwargs.get("access_context"))
    base_opts = kwargs.get("options") or CheckExecutionOptions()
    retrievable = kwargs.get("retrievable", True)
    cache = kwargs.get("cache")
    cache_key = _initial_cache_key(
        answer, corpus, locked_plan, kwargs, base_opts
    )
    if cache is not None and cache_key is not None:
        hit = cache.get(cache_key)
        if hit is not None:
            return hit
    ver_id = resolve_verification_id(kwargs.get("verification_id"), "ver")
    outputs = await _execute_initial_pipeline(
        answer, corpus, locked_plan, kwargs, base_opts
    )
    run = _finalize_initial_run(
        _InitialResult(
            answer, corpus, locked_plan, outputs, ver_id, retrievable
        )
    )
    return _store_if_cacheable(cache, cache_key, run, retrievable=retrievable)


async def verify_primary_answer(
    answer: FrozenAnswer,
    corpus: Corpus,
    plan: VerificationPlan,
    **kwargs: Unpack[VerifyAnswerKwargs],
) -> VerificationRun:
    """Verify a top-level primary answer once, rejecting nested invocations."""
    if is_nested_verification_scope():
        raise RuntimeError(
            "verify_primary_answer cannot run inside a nested subgraph"
        )
    return await verify_answer(answer, corpus, plan, **kwargs)


def _build_blocked_supplement_run(
    ctx: _SupplementContext,
    reason: str,
    payload: _FailPayload | None = None,
) -> VerificationRun:
    data = payload or _FailPayload()
    parent_run = ctx.parent_run
    assert parent_run.answer is not None
    assert parent_run.verification_id is not None
    empty_inv = data.inventory or Inventory(
        inventory_status="not_collected",
        incomplete_reason=reason,
    )
    fail_checks = data.checks or CheckResult(
        claim_outcomes=empty_inv.claims,
        verification_status="incomplete",
        incomplete_reason=reason,
    )
    final_summary = data.summary or summarize(empty_inv, fail_checks)
    final_bundle = data.bundle
    if final_bundle is None and empty_inv.inventory_status == "not_collected":
        final_bundle = build_evidence_bundle(
            parent_run.answer,
            Corpus(),
            empty_inv,
            fail_checks,
            BundleHeader(
                verification_id=ctx.ver_id,
                record_kind="supplement",
                parent_verification_id=parent_run.verification_id,
                scope_summary=(
                    f"supplement:parent={parent_run.verification_id};denied"
                ),
            ),
        )
    delivery = Delivery(
        delivery_state=(
            "inline" if final_bundle is not None else "unavailable"
        ),
        can_deliver_answer=False,
        degraded=False,
        unavailable_reason=reason,
        verification_id=ctx.ver_id,
        content_sha256=parent_run.answer.answer_sha256,
        assessment=DeliveryAssessment(
            status="incomplete",
            verification_gap=reason,
            human_approved=False,
            unverified_original_citation_count=0,
            required_verification=True,
        ),
    )
    return VerificationRun(
        plan=ctx.plan,
        answer=parent_run.answer,
        outputs=VerificationOutputs(
            inventory=empty_inv,
            corpus=data.corpus if data.corpus is not None else Corpus(),
            checks=fail_checks,
            summary=final_summary,
            delivery=delivery,
            bundle=final_bundle,
            duplicate_evidence=data.duplicate_evidence,
        ),
        meta=VerificationRecordMeta(
            verification_id=ctx.ver_id,
            record_kind="supplement",
            parent_verification_id=parent_run.verification_id,
        ),
    )


def _resolve_supplement_checks(
    binding_result: BindingCheckResult,
    checked: CheckResult | None,
    parent_run: VerificationRun,
    reject_reason: str | None,
    access: MaterialAccess | None,
) -> tuple[CheckResult, tuple[DuplicateEvidenceRecord, ...]]:
    if checked is None:
        return (
            CheckResult(
                claim_outcomes=binding_result.all_claims,
                verification_status="incomplete",
                incomplete_reason=reject_reason or "no_bound_claims",
            ),
            (),
        )
    dedup_claims, dedup_rows, dups = deduplicate_supplement_rows(
        binding_result.valid_claims, checked, parent_run, access=access
    )
    by_id = {c.claim_id: c for c in dedup_claims}
    merged = tuple(by_id.get(c.claim_id, c) for c in binding_result.all_claims)
    v_status: InternalVerificationStatus = (
        "incomplete"
        if reject_reason is not None
        else checked.verification_status
    )
    inc_reason = (
        reject_reason
        if reject_reason is not None
        else checked.incomplete_reason
    )
    return (
        CheckResult(
            claim_outcomes=merged,
            evidence_rows=dedup_rows,
            citation_attempts=checked.citation_attempts,
            verification_status=v_status,
            incomplete_reason=inc_reason,
            accounting=checked.accounting,
        ),
        dups,
    )


def _merge_supplement_outcomes(
    binding_result: BindingCheckResult,
    checked: CheckResult | None,
    parent_run: VerificationRun,
    access: MaterialAccess | None = None,
) -> tuple[
    Inventory,
    CheckResult,
    Summary,
    tuple[DuplicateEvidenceRecord, ...],
]:
    assert parent_run.inventory is not None
    assert parent_run.checks is not None
    assert parent_run.answer is not None
    reject_reason = (
        f"binding_rejected:{binding_result.rejected_reasons[0][1]}"
        if binding_result.rejected_reasons
        else None
    )
    checks, dups = _resolve_supplement_checks(
        binding_result, checked, parent_run, reject_reason, access
    )
    inv_status: InternalInventoryStatus = (
        "incomplete" if reject_reason is not None else "complete"
    )
    inventory = Inventory(
        inventory_status=inv_status,
        claims=binding_result.all_claims,
        incomplete_reason=reject_reason,
        selected_occurrence_ids=(
            ()
            if binding_result.has_duplicate_occ_ids
            else binding_result.selected_occurrence_ids
        ),
    )
    summary = summarize(
        inventory,
        checks,
        parent_inventory=parent_run.inventory,
        parent_checks=parent_run.checks,
        parent_answer_sha256=parent_run.answer.answer_sha256,
        answer_sha256=parent_run.answer.answer_sha256,
    )
    if dups:
        summary = replace(
            summary,
            notes=(*summary.notes, "duplicate_parent_evidence_excluded"),
        )
    return inventory, checks, summary, dups


def _incomplete_valid_check(
    claims: Sequence[ClaimInventoryItem], reason: str
) -> CheckResult:
    return CheckResult(
        claim_outcomes=tuple(claims),
        verification_status="incomplete",
        incomplete_reason=reason,
    )


def _interrupted_reason(controls: _ExecControls) -> str | None:
    if controls.cancel_event is not None and controls.cancel_event.is_set():
        return "cancelled"
    if (
        controls.deadline is not None
        and asyncio.get_running_loop().time() >= controls.deadline
    ):
        return "timed_out"
    return None


async def _fetch_raw_supplement_docs(
    ctx: _SupplementContext,
    valid_claims: Sequence[ClaimInventoryItem],
    retriever: SupplementRetriever,
    controls: _ExecControls,
) -> tuple[Sequence[Mapping[str, Any]] | None, str | None]:
    if (pre_err := _interrupted_reason(controls)) is not None:
        return None, pre_err
    try:
        docs = await await_with_controls(
            retriever(
                ctx.parent_run, valid_claims, ctx.plan, ctx.access_context
            ),
            controls.cancel_event,
            controls.deadline,
        )
    except CallInterruptedError as exc:
        return None, exc.reason
    except (
        TimeoutError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
    ) as exc:
        return None, f"supplement_retriever_error:{type(exc).__name__}"
    if (post_err := _interrupted_reason(controls)) is not None:
        return None, post_err
    return docs, None


async def _execute_supplement_fetch(
    ctx: _SupplementContext,
    binding_result: BindingCheckResult,
    retriever: SupplementRetriever,
    controls: _ExecControls,
) -> tuple[Corpus, CheckResult | None]:
    assert ctx.parent_run.answer is not None
    empty_corpus = Corpus(access_scope=ctx.access_context)
    if not binding_result.valid_claims:
        return empty_corpus, None
    if controls.access is None:
        return empty_corpus, _incomplete_valid_check(
            binding_result.valid_claims, "material_access_unavailable"
        )
    raw_docs, fetch_err = await _fetch_raw_supplement_docs(
        ctx, binding_result.valid_claims, retriever, controls
    )
    if fetch_err is not None:
        return empty_corpus, _incomplete_valid_check(
            binding_result.valid_claims, fetch_err
        )
    assert raw_docs is not None
    supp_corpus = freeze_corpus(
        ctx.parent_run.answer,
        normalize_supplement_docs(raw_docs),
        controls.access,
        access_scope=ctx.access_context,
    )
    valid_selected = tuple(
        dict.fromkeys(
            occ.occurrence_id
            for claim in binding_result.valid_claims
            for occ in claim.occurrences
        )
    )
    supp_inv = Inventory(
        inventory_status="complete",
        claims=binding_result.valid_claims,
        selected_occurrence_ids=valid_selected,
    )
    eff_opts = _effective_check_options(controls)
    if eff_opts is None:
        return supp_corpus, _incomplete_valid_check(
            binding_result.valid_claims, "timed_out"
        )
    checked = await check_claims(
        supp_inv,
        supp_corpus,
        ctx.plan,
        access=controls.access,
        verifier=controls.verifier,
        options=eff_opts,
    )
    return supp_corpus, checked


def _finalize_supplement_run(
    ctx: _SupplementContext,
    supp_corpus: Corpus,
    binding_result: BindingCheckResult,
    checked: CheckResult | None,
    access: MaterialAccess | None = None,
) -> VerificationRun:
    assert ctx.parent_run.answer is not None
    assert ctx.parent_run.verification_id is not None
    inventory, checks, summary, dups = _merge_supplement_outcomes(
        binding_result, checked, ctx.parent_run, access=access
    )
    if binding_result.has_duplicate_occ_ids:
        reason = (
            checks.incomplete_reason
            or "binding_rejected:split_or_merged_parent"
        )
        return _build_blocked_supplement_run(
            ctx,
            reason,
            _FailPayload(inventory, checks, summary, None, supp_corpus, dups),
        )
    bundle = build_evidence_bundle(
        ctx.parent_run.answer,
        supp_corpus,
        inventory,
        checks,
        BundleHeader(
            verification_id=ctx.ver_id,
            record_kind="supplement",
            parent_verification_id=ctx.parent_run.verification_id,
            scope_summary=scope_summary_for(
                ctx.plan,
                TriggerDecision(True, "supplement"),
                parent_verification_id=ctx.parent_run.verification_id,
                claim_count=len(inventory.claims),
            ),
        ),
    )
    draft = VerificationRun(
        plan=ctx.plan,
        answer=ctx.parent_run.answer,
        outputs=VerificationOutputs(
            inventory=inventory,
            corpus=supp_corpus,
            checks=checks,
            summary=summary,
            bundle=bundle,
            duplicate_evidence=dups,
        ),
        meta=VerificationRecordMeta(
            verification_id=ctx.ver_id,
            record_kind="supplement",
            parent_verification_id=ctx.parent_run.verification_id,
        ),
    )
    delivery = assess_delivery(ctx.plan, draft, ctx.retrievable)
    return replace(draft, outputs=replace(draft.outputs, delivery=delivery))


def _supplement_cache_key(
    ctx: _SupplementContext,
    base_opts: CheckExecutionOptions,
    claims: Sequence[ClaimInventoryItem],
    protocol_approved: bool,
) -> str:
    assert ctx.parent_run.answer is not None
    return build_cache_key(
        ctx.parent_run.answer,
        Corpus(access_scope=ctx.access_context),
        ctx.plan,
        ctx.access_context,
        CacheScope(
            "supplement",
            ctx.parent_run.verification_id,
            base_opts.redact_restricted_snippets,
            {
                "protocol_approved": protocol_approved,
                "claim_ids": [c.claim_id for c in claims],
            },
        ),
    )


def _resolve_supp_setup(
    parent_run: VerificationRun,
    plan: VerificationPlan,
    kwargs: VerifySupplementKwargs,
) -> tuple[
    _SupplementContext,
    SupplementRetriever,
    str | None,
]:
    validate_parent_run(parent_run)
    assert parent_run.answer is not None
    assert parent_run.verification_id is not None
    locked_plan = _validate_initial_plan(parent_run.answer, plan)
    retriever = kwargs.get("retriever")
    if retriever is None:
        raise TypeError("retriever is required for supplemental verification")
    ver_id = resolve_verification_id(
        kwargs.get("verification_id"),
        "supp",
        avoid=parent_run.verification_id,
    )
    authorized, deny_reason, eff_access = check_supplement_authorization(
        parent_run,
        locked_plan,
        kwargs.get("access_context"),
        protocol_approved=kwargs.get("protocol_approved", False),
    )
    ctx = _SupplementContext(
        parent_run,
        locked_plan,
        ver_id,
        eff_access,
        kwargs.get("retrievable", True),
    )
    return ctx, retriever, (None if authorized else deny_reason)


async def _execute_authorized_supplement(
    ctx: _SupplementContext,
    retriever: SupplementRetriever,
    claims: Sequence[ClaimInventoryItem],
    kwargs: VerifySupplementKwargs,
    base_opts: CheckExecutionOptions,
) -> VerificationRun:
    deadline = _make_deadline(kwargs.get("timeout_seconds"))
    async with combined_cancel_event(
        base_opts.cancel_event, kwargs.get("cancel_event")
    ) as cancel_event:
        controls = _ExecControls(
            kwargs.get("access"),
            kwargs.get("verifier"),
            base_opts,
            cancel_event,
            deadline,
        )
        binding_result = validate_supplement_bindings(claims, ctx.parent_run)
        supp_corpus, checked = await _execute_supplement_fetch(
            ctx, binding_result, retriever, controls
        )
    return _finalize_supplement_run(
        ctx, supp_corpus, binding_result, checked, access=kwargs.get("access")
    )


async def run_supplement_verification(
    parent_run: VerificationRun,
    plan: VerificationPlan,
    **kwargs: Unpack[VerifySupplementKwargs],
) -> VerificationRun:
    """Run an authorized supplemental check as a separate immutable record."""
    _reject_extra_kwargs(dict(kwargs), _ALLOWED_SUPP_KWARGS)
    ctx, retriever, deny_reason = _resolve_supp_setup(parent_run, plan, kwargs)
    if deny_reason is not None:
        return _build_blocked_supplement_run(ctx, deny_reason)
    base_opts = kwargs.get("options") or CheckExecutionOptions()
    raw_claims = kwargs.get("supplement_claims")
    claims = (
        tuple(raw_claims)
        if raw_claims is not None
        else build_initial_supplement_claims(parent_run, ctx.plan)
    )
    cache = kwargs.get("cache")
    cache_key = (
        _supplement_cache_key(
            ctx, base_opts, claims, kwargs.get("protocol_approved", False)
        )
        if cache is not None and ctx.retrievable and raw_claims is None
        else None
    )
    if cache is not None and cache_key is not None:
        hit = cache.get(cache_key)
        if hit is not None:
            return hit
    run = await _execute_authorized_supplement(
        ctx, retriever, claims, kwargs, base_opts
    )
    return _store_if_cacheable(
        cache, cache_key, run, retrievable=ctx.retrievable
    )


__all__ = [
    "SupplementRetriever",
    "TriggerDecision",
    "VerificationCache",
    "VerifyAnswerKwargs",
    "VerifySupplementKwargs",
    "evaluate_auto_trigger",
    "run_supplement_verification",
    "verify_answer",
    "verify_primary_answer",
]

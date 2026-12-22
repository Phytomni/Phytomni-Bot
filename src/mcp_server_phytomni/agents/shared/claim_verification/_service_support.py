# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal trigger, cache, extraction-control, and bundle helpers (C3)."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Final, Literal

from ....contracts.canonical_json import canonical_sha256
from ....contracts.claim_evidence import (
    ID_PATTERN,
    CandidateLocator,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceBundle,
    validate_against_answer,
)
from ....storage.path_policy import IdFactory
from ._check_types import (
    MaterialInaccessibleError,
    PassageContext,
    PassageMetadata,
)
from ._checks_support import (
    SegmentIntegrityError,
    read_handle_segments,
    screen_passages_for_claim,
)
from .inventory import extract_inventory
from .materials import MaterialAccess, corpus_to_material_summary
from .types import (
    AccessContext,
    CheckResult,
    ClaimProposal,
    Corpus,
    ExtractionSegment,
    FrozenAnswer,
    InternalRecordKind,
    Inventory,
    MaterialRecord,
    SegmentClaimExtractor,
    VerificationPlan,
    VerificationRun,
)

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_ID_FACTORY: Final[IdFactory] = IdFactory()
_IN_NESTED_SUBGRAPH: ContextVar[bool] = ContextVar(
    "phytomni_c3_nested_subgraph", default=False
)


@contextmanager
def nested_verification_scope() -> Iterator[None]:
    """Mark execution inside a nested subgraph to suppress primary runs."""
    token = _IN_NESTED_SUBGRAPH.set(True)
    try:
        yield
    finally:
        _IN_NESTED_SUBGRAPH.reset(token)


def is_nested_verification_scope() -> bool:
    """Return True when executing inside a nested subgraph invocation."""
    return _IN_NESTED_SUBGRAPH.get()


_QUANT_COMPARISON_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[pq]\s*[<>≤≥=]\s*0?\.\d+(?:e[+-]?\d+)?(?![A-Za-z])"
    r"|\bstatistically\s+significant\b"
    r"|\bsignificant(?:ly)?\s+(?:higher|lower|greater|smaller|more|less"
    r"|increas\w*|decreas\w*|reduc\w*|improv\w*|differ\w*|chang\w*"
    r"|effect|association|correlation)\b"
    r"|\bfdr\s*[<>≤≥=]\s*0?\.\d+"
    r"|\b(?:anova|t-test|wilcoxon|mann-whitney|chi-square)\b"
    r"|\d+(?:\.\d+)?\s*(?:%|percent|-?fold|×)"
    r"|\b(?:compared\s+(?:with|to)|higher\s+than|lower\s+than"
    r"|greater\s+than|smaller\s+than|larger\s+than|more\s+than"
    r"|less\s+than|versus|vs\.?|outperform\w*|exceed\w*)\b"
    r"|(?:显著(?:高于|低于|提高|降低|增加|减少|差异|不同|相关|优于)"
    r"|差异显著|统计学意义|P值|高于|低于|多于|少于|相比|相较于"
    r"|提高\s*\d|降低\s*\d|增加\s*\d|减少\s*\d|\d+(?:\.\d+)?\s*(?:%|倍)"
    r"|较.{1,12}(?:高|低|增|减))",
    re.IGNORECASE,
)
_CAUSAL_MECHANISM_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:caus(?:es|ed|ing)|leads?\s+to|led\s+to|results?\s+in"
    r"|resulted\s+in|drives?|driven\s+by|mediat(?:es|ed|ing)"
    r"|triggers?|triggered\s+by|confers?|conferred|induc(?:es|ed|ing)"
    r"|promot(?:es|ed|ing)|inhibit(?:s|ed|ing)|repress(?:es|ed|ing)"
    r"|suppress(?:es|ed|ing)|block(?:s|ed|ing)|prevent(?:s|ed|ing)"
    r"|activat(?:es|ed|ing)|upregulat(?:es|ed|ing)|downregulat(?:es|ed|ing)"
    r"|regulat(?:es|ed|ing)|required\s+for|necessary\s+for|essential\s+for"
    r"|responsible\s+for|determin(?:es|ed|ing)|knockout\s+of"
    r"|overexpression\s+of|loss\s+of\s+function|gain\s+of\s+function"
    r"|enhanc(?:es|ed|ing)|increases?\s+\w+(?:\s+\w+)?\s+by"
    r"|decreases?\s+\w+(?:\s+\w+)?\s+by|reduces?\s+\w+(?:\s+\w+)?\s+by)\b"
    r"|(?:导致|造成|引起|促使|驱动|介导|调控|激活|抑制|促进|诱导|阻断"
    r"|阻止|上调|下调|赋予|决定|负责|必需|敲除|过表达|功能缺失"
    r"|通过.{1,20}(?:机制|途径|通路|激活|抑制|调控)"
    r"|增强.{1,10}(?:抗性|耐性|表达|活性|产量)"
    r"|降低.{1,10}(?:抗性|耐性|表达|活性|产量)"
    r"|提高.{1,10}(?:抗性|耐性|表达|活性|产量))",
    re.IGNORECASE,
)
_DECISION_ADVICE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:recommend(?:s|ed|ing|ations?)?|we\s+advise|advisable"
    r"|should\s+(?:not\s+|be\s+)?(?:apply|use|avoid|select|adopt|prefer"
    r"|prioritize|perform|test|screen|validate|grow|plant|irrigate"
    r"|fertilize|combine|consider|used|applied|avoided|selected|adopted"
    r"|prioritized)|avoid\s+(?:using|applying|planting)"
    r"|prioritiz(?:e|es|ed|ing)|preferable\s+to|opt\s+for"
    r"|best\s+practice|optimal\s+(?:strategy|rate|dose|timing|treatment)"
    r"|decision\s+rule)\b"
    r"|(?:建议|推荐|应当|应该|应采用|应选择|应避免|应优先|宜选用|宜采用"
    r"|不宜|优先选择|优先采用|优先考虑|避免使用|最佳方案|最优策略"
    r"|防控策略|施用方案|施肥方案)",
    re.IGNORECASE,
)
_TRANSIENT_TASK_STATES: Final[frozenset[str]] = frozenset(
    {"timed_out", "transient_failure", "cancelled", "unexecuted"}
)


@dataclass(frozen=True, slots=True)
class TriggerDecision:
    """Result of evaluating whether locked verification scope executes."""

    should_verify: bool
    reason: str
    matched_rules: tuple[str, ...] = ()


class VerificationCache:
    """Run-scoped in-memory cache keyed by full verification identity."""

    def __init__(self) -> None:
        self._entries: dict[str, VerificationRun] = {}

    def get(self, key: str) -> VerificationRun | None:
        """Return a cached immutable ``VerificationRun`` if present."""
        return self._entries.get(key)

    def put(self, key: str, run: VerificationRun) -> None:
        """Store one settled, non-transient ``VerificationRun``."""
        self._entries[key] = run

    def __len__(self) -> int:
        return len(self._entries)


class CallInterruptedError(RuntimeError):
    """Raised when an in-flight call is cancelled or exceeds its deadline."""

    def __init__(self, reason: Literal["cancelled", "timed_out"]) -> None:
        super().__init__(reason)
        self.reason: Literal["cancelled", "timed_out"] = reason


@dataclass(slots=True)
class _ExtractionState:
    interrupted_reason: Literal["cancelled", "timed_out"] | None = None


def _match_trigger_rules(texts: Sequence[str]) -> tuple[str, ...]:
    rules: list[str] = []
    combined = "\n".join(texts)
    if _QUANT_COMPARISON_RE.search(combined):
        rules.append("quantitative_comparison")
    if _CAUSAL_MECHANISM_RE.search(combined):
        rules.append("causal_mechanism")
    if _DECISION_ADVICE_RE.search(combined):
        rules.append("decision_advice")
    return tuple(rules)


def evaluate_auto_trigger(
    plan: VerificationPlan,
    answer: FrozenAnswer,
    inventory: Inventory,
) -> TriggerDecision:
    """Decide whether to verify all claims using frozen answer content only."""
    if plan.mode == "all":
        return TriggerDecision(True, "explicit_all", ("explicit_all",))
    if plan.mode == "selected":
        return TriggerDecision(
            True, "explicit_selected", ("explicit_selected",)
        )
    if plan.agent == "review":
        return TriggerDecision(
            True, "agent_default_review", ("agent_default_review",)
        )
    inspected = [answer.text, *(claim.text for claim in inventory.claims)]
    matched = _match_trigger_rules(inspected)
    if matched:
        return TriggerDecision(True, f"auto_triggered:{matched[0]}", matched)
    return TriggerDecision(False, "ordinary_conceptual_not_requested")


def resolve_verification_id(
    raw_id: str | None,
    prefix: str,
    *,
    avoid: str | None = None,
) -> str:
    """Validate an explicit ``verification_id`` or allocate a fresh one."""
    if raw_id is not None:
        if not isinstance(raw_id, str) or not _ID_RE.fullmatch(raw_id):
            raise ValueError("verification_id must match ID_PATTERN")
        if avoid is not None and raw_id == avoid:
            raise ValueError(
                "verification_id must differ from parent_verification_id"
            )
        return raw_id
    candidate = _ID_FACTORY.new_id(prefix)
    if avoid is not None and candidate == avoid:
        return f"{candidate}-s"
    return candidate


def resolve_access_context(
    corpus: Corpus,
    access_context: AccessContext | None,
) -> AccessContext | None:
    """Enforce owner and tenant consistency between corpus and caller."""
    scope = corpus.access_scope
    if access_context is None:
        return scope
    if not isinstance(access_context, AccessContext):
        raise TypeError("access_context must be an AccessContext or None")
    if scope is not None and (
        access_context.owner_id != scope.owner_id
        or access_context.tenant_id != scope.tenant_id
    ):
        raise PermissionError(
            "caller owner/tenant does not match corpus access scope"
        )
    return access_context


def is_checkable_record(rec: MaterialRecord) -> bool:
    """Return whether a frozen material record is checkable literature."""
    return (
        rec.is_checkable_literature
        and rec.entry.material_type != "database_annotation"
    )


def serialize_material_record(
    rec: MaterialRecord, *, handles_key: str = "handles"
) -> dict[str, object]:
    """Serialize one ``MaterialRecord`` without copying raw text."""
    return {
        "material_id": rec.material_id,
        "entry": rec.entry.model_dump(mode="json"),
        "citation_refs": list(rec.citation_refs),
        "is_checkable_literature": rec.is_checkable_literature,
        "content_hash": rec.content_hash,
        handles_key: [
            {
                "handle_id": h.handle_id,
                "doc_id": h.doc_id,
                "version": h.version,
                "channel": h.channel,
                "permission_scope": h.permission_scope,
                "restricted": h.restricted,
                "acquisition_scope": h.acquisition_scope,
                "locator_ids": list(h.locator_ids),
                "content_hash": h.content_hash,
                "version_byte_length": h.version_byte_length,
            }
            for h in rec.channel_handles
        ],
    }


def _corpus_fingerprint(corpus: Corpus) -> dict[str, object]:
    return {
        "materials": [
            entry.model_dump(mode="json") for entry in corpus.materials
        ],
        "records": [serialize_material_record(rec) for rec in corpus.records],
        "raw_citation_bindings": [
            list(pair) for pair in corpus.raw_citation_bindings
        ],
        "citation_mappings": [
            {
                "citation_ref": m.citation_ref,
                "doc_id": m.doc_id,
                "version": m.version,
                "material_ids": list(m.material_ids),
                "ambiguous": m.ambiguous,
            }
            for m in corpus.citation_mappings
        ],
    }


def _access_fingerprint(
    access_context: AccessContext | None,
) -> dict[str, object] | None:
    if access_context is None:
        return None
    return {
        "owner_id": access_context.owner_id,
        "tenant_id": access_context.tenant_id,
        "delegated_owner_id": access_context.delegated_owner_id,
        "material_permissions": sorted(access_context.material_permissions),
        "supplement_authorized": access_context.supplement_authorized,
    }


@dataclass(frozen=True, slots=True)
class CacheScope:
    """Identity and redaction dimensions appended to a cache key."""

    record_kind: InternalRecordKind
    parent_verification_id: str | None
    redact_restricted_snippets: bool
    extra: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class BundleHeader:
    """Record header metadata for constructing a closed v2 bundle."""

    verification_id: str
    record_kind: InternalRecordKind
    parent_verification_id: str | None
    scope_summary: str


def build_cache_key(
    answer: FrozenAnswer,
    corpus: Corpus,
    plan: VerificationPlan,
    access_context: AccessContext | None,
    scope: CacheScope,
) -> str:
    """Build a canonical SHA-256 cache key isolating every scope dimension."""
    payload: dict[str, object] = {
        "request_signature": plan.request_signature,
        "answer_sha256": answer.answer_sha256,
        "answer_identity": answer.answer_identity.model_dump(mode="json"),
        "section_spans": [list(span) for span in answer.section_spans],
        "raw_citation_map": [list(pair) for pair in answer.raw_citation_map],
        "agent": plan.agent,
        "rule_version": plan.rule_version,
        "corpus": _corpus_fingerprint(corpus),
        "access_context": _access_fingerprint(access_context),
        "record_kind": scope.record_kind,
        "parent_verification_id": scope.parent_verification_id,
        "redact_restricted_snippets": scope.redact_restricted_snippets,
        "extra": dict(scope.extra or {}),
    }
    return canonical_sha256(payload)


def is_cacheable_run(run: VerificationRun, *, retrievable: bool) -> bool:
    """Return True only for settled, retrievable, non-transient runs."""
    if not retrievable or run.inventory is None or run.checks is None:
        return False
    if run.inventory.inventory_status != "complete":
        return False
    if run.checks.verification_status not in ("complete", "not_requested"):
        return False
    return not any(
        rec.state in _TRANSIENT_TASK_STATES
        for rec in run.checks.accounting.task_records
    )


def _remaining_seconds(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return deadline - asyncio.get_running_loop().time()


@asynccontextmanager
async def combined_cancel_event(
    first: asyncio.Event | None,
    second: asyncio.Event | None,
) -> AsyncIterator[asyncio.Event | None]:
    """Merge up to two cancellation events without leaking background tasks."""
    if first is None or second is None or first is second:
        yield first if first is not None else second
        return
    merged = asyncio.Event()
    if first.is_set() or second.is_set():
        merged.set()
        yield merged
        return

    async def _watch(source: asyncio.Event) -> None:
        await source.wait()
        merged.set()

    async with asyncio.TaskGroup() as group:
        watchers = (
            group.create_task(_watch(first)),
            group.create_task(_watch(second)),
        )
        try:
            yield merged
        finally:
            for task in watchers:
                task.cancel()


async def _run_awaitable[T](awaitable: Awaitable[T]) -> T:
    return await awaitable


def _close_unstarted_coroutine(coro: Awaitable[object]) -> None:
    if (
        inspect.iscoroutine(coro)
        and inspect.getcoroutinestate(coro) == inspect.CORO_CREATED
    ):
        coro.close()


async def _await_with_cancel[T](
    coro: Awaitable[T],
    cancel_event: asyncio.Event,
    remaining: float | None,
) -> T:
    interrupted: Literal["cancelled", "timed_out"] | None = None
    result: list[T] = []
    try:
        async with asyncio.TaskGroup() as group:
            work_task = group.create_task(_run_awaitable(coro))
            cancel_task = group.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {work_task, cancel_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for pending_task in pending:
                pending_task.cancel()
            if not done:
                interrupted = "timed_out"
            elif cancel_task in done:
                interrupted = "cancelled"
            else:
                result.append(work_task.result())
    except ExceptionGroup as group_exc:
        if interrupted is None:
            raise group_exc.exceptions[0] from None
    if interrupted is not None:
        _close_unstarted_coroutine(coro)
        raise CallInterruptedError(interrupted)
    return result[0]


async def await_with_controls[T](
    coro: Awaitable[T],
    cancel_event: asyncio.Event | None,
    deadline: float | None,
) -> T:
    """Await ``coro`` with cooperative cancel and deadline enforcement.

    Raises ``CallInterruptedError`` only on cancellation or deadline expiry.
    Internal ``TimeoutError`` and custom ``Exception`` subclasses from
    ``coro`` propagate unwrapped with their original type preserved.
    """
    if cancel_event is not None and cancel_event.is_set():
        _close_unstarted_coroutine(coro)
        raise CallInterruptedError("cancelled")
    remaining = _remaining_seconds(deadline)
    if remaining is not None and remaining <= 0:
        _close_unstarted_coroutine(coro)
        raise CallInterruptedError("timed_out")
    if cancel_event is not None:
        return await _await_with_cancel(coro, cancel_event, remaining)
    if remaining is None:
        return await coro
    timer = asyncio.timeout(remaining)
    try:
        async with timer:
            return await coro
    except TimeoutError:
        if timer.expired():
            raise CallInterruptedError("timed_out") from None
        raise


def _normalize_interrupted_inventory(
    inventory: Inventory,
    reason: Literal["cancelled", "timed_out"],
) -> Inventory:
    updated_segs = tuple(
        (
            replace(seg, failure_reason=reason)
            if seg.status == "failed"
            and seg.failure_reason == "extractor_error:CallInterruptedError"
            else seg
        )
        for seg in inventory.segment_results
    )
    return Inventory(
        inventory_status="incomplete",
        claims=inventory.claims,
        segment_results=updated_segs,
        incomplete_reason=reason,
        selected_occurrence_ids=inventory.selected_occurrence_ids,
    )


async def extract_with_controls(
    answer: FrozenAnswer,
    plan: VerificationPlan,
    extractor: SegmentClaimExtractor | None,
    cancel_event: asyncio.Event | None,
    deadline: float | None,
) -> Inventory:
    """Extract once while honoring cancellation and timeout cooperatively."""
    if cancel_event is not None and cancel_event.is_set():
        return Inventory(
            inventory_status="incomplete",
            incomplete_reason="cancelled",
        )
    remaining = _remaining_seconds(deadline)
    if remaining is not None and remaining <= 0:
        return Inventory(
            inventory_status="incomplete",
            incomplete_reason="timed_out",
        )
    if extractor is None:
        return await extract_inventory(answer, plan, extractor=None)

    state = _ExtractionState()

    async def _wrapped(
        segment: ExtractionSegment, frozen: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        if state.interrupted_reason is not None:
            raise CallInterruptedError(state.interrupted_reason)
        if cancel_event is not None and cancel_event.is_set():
            state.interrupted_reason = "cancelled"
            raise CallInterruptedError("cancelled")
        try:
            return await await_with_controls(
                extractor(segment, frozen), cancel_event, deadline
            )
        except CallInterruptedError as exc:
            state.interrupted_reason = exc.reason
            raise

    inventory = await extract_inventory(answer, plan, extractor=_wrapped)
    if state.interrupted_reason is not None:
        return _normalize_interrupted_inventory(
            inventory, state.interrupted_reason
        )
    return inventory


def _read_candidate_passages(
    corpus: Corpus,
    access: MaterialAccess | None,
    cancel_event: asyncio.Event | None,
) -> tuple[
    list[PassageContext], dict[tuple[str, str | None, str], CandidateLocator]
]:
    if access is None or not corpus.records:
        return [], {}
    passages: list[PassageContext] = []
    locators: dict[tuple[str, str | None, str], CandidateLocator] = {}
    for rec in corpus.records:
        if cancel_event is not None and cancel_event.is_set():
            break
        if not is_checkable_record(rec):
            continue
        for handle in rec.channel_handles:
            if cancel_event is not None and cancel_event.is_set():
                break
            try:
                if not access.can_access(handle):
                    continue
                segments = read_handle_segments(handle, access)
            except (
                MaterialInaccessibleError,
                PermissionError,
                SegmentIntegrityError,
                TimeoutError,
                OSError,
                RuntimeError,
                LookupError,
            ):
                continue
            meta = PassageMetadata(
                version_source=rec.entry.version_source,
                version_byte_length=rec.entry.version_byte_length,
                channel=handle.channel,
                handle_id=handle.handle_id,
                restricted=handle.restricted,
            )
            for seg in segments:
                passages.append(
                    PassageContext(
                        seg.doc_id, seg.version, seg.locator, seg.text, meta
                    )
                )
                locators.setdefault(
                    (seg.doc_id, seg.version, seg.locator),
                    CandidateLocator(
                        doc_id=seg.doc_id,
                        version=rec.entry.version,
                        version_source=rec.entry.version_source,
                        version_byte_length=rec.entry.version_byte_length,
                        locator=seg.locator,
                        status="candidate",
                    ),
                )
    return passages, locators


def _merge_occ_candidates(
    occ: ClaimOccurrence,
    matched: Sequence[CandidateLocator],
) -> ClaimOccurrence:
    if not matched:
        return occ
    seen = {
        (cand.doc_id, cand.version, cand.locator)
        for cand in occ.candidate_locators
    }
    additions = [
        cand
        for cand in matched
        if (cand.doc_id, cand.version, cand.locator) not in seen
    ]
    if not additions:
        return occ
    return occ.model_copy(
        update={"candidate_locators": (*occ.candidate_locators, *additions)}
    )


def attach_candidate_locators(
    inventory: Inventory,
    corpus: Corpus,
    access: MaterialAccess | None,
    cancel_event: asyncio.Event | None,
) -> Inventory:
    """Attach unjudged authorized candidate locators without verifying."""
    passages, cand_map = _read_candidate_passages(corpus, access, cancel_event)
    if not passages:
        return inventory
    updated_claims: list[ClaimInventoryItem] = []
    for claim in inventory.claims:
        screened = screen_passages_for_claim(
            claim.text, claim.qualifiers, passages
        )
        matched_cands = [
            cand_map[(p.doc_id, p.version, p.locator)] for p in screened
        ]
        new_occs = tuple(
            _merge_occ_candidates(occ, matched_cands)
            for occ in claim.occurrences
        )
        updated_claims.append(
            claim.model_copy(update={"occurrences": new_occs})
        )
    return Inventory(
        inventory_status=inventory.inventory_status,
        claims=tuple(updated_claims),
        segment_results=inventory.segment_results,
        incomplete_reason=inventory.incomplete_reason,
        selected_occurrence_ids=inventory.selected_occurrence_ids,
    )


def scope_summary_for(
    plan: VerificationPlan,
    decision: TriggerDecision,
    *,
    parent_verification_id: str | None = None,
    claim_count: int = 0,
) -> str:
    """Format a safe, non-private ``scope_summary`` label for a bundle."""
    if parent_verification_id is not None:
        return (
            f"supplement:parent={parent_verification_id};claims={claim_count}"
        )
    if plan.mode == "all":
        return "all_key_claims"
    if plan.mode == "selected":
        assert plan.targets is not None
        return (
            f"selected:sections={len(plan.targets.section_ids)};"
            f"quotes={len(plan.targets.quotes)};"
            f"claims={len(plan.targets.claim_ids)}"
        )
    if decision.should_verify:
        return f"auto_triggered:{decision.reason}"
    return "auto_not_requested"


def build_evidence_bundle(
    answer: FrozenAnswer,
    corpus: Corpus,
    inventory: Inventory,
    checks: CheckResult,
    header: BundleHeader,
) -> EvidenceBundle:
    """Assemble and validate a closed C3 v2 ``EvidenceBundle``."""
    inv_status = inventory.inventory_status
    ver_status = checks.verification_status
    inc_reason: str | None = None
    if inv_status == "incomplete" or ver_status == "incomplete":
        inc_reason = (
            checks.incomplete_reason
            or inventory.incomplete_reason
            or "verification_incomplete"
        )
    bundle = EvidenceBundle(
        schema_version=2,
        answer_identity=answer.answer_identity,
        verification_id=header.verification_id,
        record_kind=header.record_kind,
        parent_verification_id=header.parent_verification_id,
        scope_summary=header.scope_summary,
        material_summary=corpus_to_material_summary(corpus),
        claim_inventory=checks.claim_outcomes,
        claim_evidence=checks.evidence_rows,
        inventory_status=inv_status,
        verification_status=ver_status,
        incomplete_reason=inc_reason,
        claim_count=len(checks.claim_outcomes),
        row_count=len(checks.evidence_rows),
    )
    validate_against_answer(bundle, answer.text)
    return bundle


def store_if_cacheable(
    cache: VerificationCache | None,
    cache_key: str | None,
    run: VerificationRun,
    *,
    retrievable: bool,
) -> VerificationRun:
    """Store ``run`` in ``cache`` when caching is enabled and eligible."""
    if (
        cache is not None
        and cache_key is not None
        and is_cacheable_run(run, retrievable=retrievable)
    ):
        cache.put(cache_key, run)
    return run

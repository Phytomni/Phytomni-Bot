# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for service statistics and target-side ordering."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TypedDict, Unpack

import pytest

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution.outcomes import (
    DeliveryFacts,
    LinkedLateDelivery,
    TargetReadback,
    classify,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    FormalEntry,
    ResultRevision,
)


class _FactsOverrides(TypedDict, total=False):
    accepted: bool
    business_attempt: int
    manifest_digest: str
    manifest_locked: bool
    owner_id: str
    parent_id: str
    submission_id: str
    target: str
    required_items: tuple[str, ...]
    optional_items: tuple[str, ...]
    promised_code_items: tuple[str, ...]
    reproducibility_materials: tuple[str, ...]
    reproducibility_provided: tuple[str, ...]
    revision: ResultRevision | None
    readbacks: tuple[TargetReadback, ...]
    supplemental_group_ids: tuple[str, ...]
    linked_late_deliveries: tuple[LinkedLateDelivery, ...]
    execution_status: str
    compute_timed_out: bool
    cancel_confirmed: bool
    cancel_confirmed_at: int | None
    cancel_after_effective: bool
    browser_disconnected: bool
    correction_withdrawn: bool
    conflicting_terminals: bool
    original_delivery_closed: bool
    closed_at: int | None
    has_active_formal_retry: bool
    retry_eligible: bool
    eligibility_expires_at: int | None
    service_failure_terminated: bool
    service_timeout_terminated: bool
    terminated_at: int | None
    termination_cause: str | None
    failure_after_effective: bool
    save_failure_events: tuple[str, ...]
    parent_deadline_utc: int | None
    late_delivery_cutoff_utc: int | None
    delivery_index: int | None
    target_ordering_unknown: bool
    frozen_batch_id: str | None


pytestmark = pytest.mark.unit

OWNER = "owner-1"
PARENT = "parent-1"
SUB = "sub-1"
EXEC = "exec-1"
CHILD_A = "child-a"
CHILD_B = "child-b"
ATTEMPT = 1
DEADLINE = 100
LATE_CUTOFF = 120
MANIFEST = canonical_sha256({"req": ["item_a", "item_b"]})


def _dg(tag: str) -> str:
    return canonical_sha256({"tag": tag})


class _EntryOpts(TypedDict, total=False):
    source: int
    required: tuple[str, ...]
    covered: tuple[str, ...]
    missing: tuple[str, ...]


class _RevisionOpts(TypedDict, total=False):
    base_rev: str | None
    attempt: int
    manifest: str


class _ReadbackOpts(TypedDict, total=False):
    attempt: int
    delivery_index: int | None
    effective_at: int | None
    is_supplemental: bool
    manifest: str
    owner_readable: bool
    recorded_at: int | None
    saved: bool
    submission_id: str
    target: str
    verified_items: tuple[str, ...]


def _entry(
    child_id: str, group_id: str, **opts: Unpack[_EntryOpts]
) -> FormalEntry:
    source = opts.get("source", 1)
    return FormalEntry(
        child_id=child_id,
        group_id=group_id,
        group_revision=1,
        source=source,
        source_id=f"src-{child_id}-{source}",
        generation=1,
        dispatch_key=f"disp-{child_id}-{source}",
        required_items=opts.get("required", ("item_a",)),
        covered_required=opts.get("covered", ("item_a",)),
        missing_items=opts.get("missing", ()),
        member_digests=((f"{child_id}.tsv", "v1", _dg(f"{group_id}-file")),),
        ready=True,
        transfer_complete=True,
        visible=True,
    )


def _revision(
    rev_id: str,
    rev_num: int,
    entries: tuple[FormalEntry, ...],
    **opts: Unpack[_RevisionOpts],
) -> ResultRevision:
    formal: Mapping[str, str] = MappingProxyType(
        {entry.child_id: entry.group_id for entry in entries}
    )
    return ResultRevision(
        id=rev_id,
        owner_id=OWNER,
        parent_id=PARENT,
        submission_id=SUB,
        business_attempt=opts.get("attempt", ATTEMPT),
        execution_id=EXEC,
        manifest_digest=opts.get("manifest", MANIFEST),
        contract_version=1,
        revision_number=rev_num,
        base_revision_id=opts.get("base_rev"),
        mapping_digest=_dg(f"map-{rev_id}"),
        formal=formal,
        entries=entries,
        sealed_at=80,
    )


def _readback(
    rev_id: str,
    child_id: str,
    group_id: str,
    **opts: Unpack[_ReadbackOpts],
) -> TargetReadback:
    eff = opts.get("effective_at", 90)
    rec = opts.get("recorded_at")
    target = opts.get("target", "web")
    return TargetReadback(
        owner_id=OWNER,
        parent_id=PARENT,
        submission_id=opts.get("submission_id", SUB),
        business_attempt=opts.get("attempt", ATTEMPT),
        manifest_digest=opts.get("manifest", MANIFEST),
        revision_id=rev_id,
        child_id=child_id,
        group_id=group_id,
        target=target,
        delivery_index=opts.get("delivery_index", 1),
        saved=opts.get("saved", True),
        owner_readable=opts.get("owner_readable", True),
        effective_at=eff,
        recorded_at=eff if rec is None else rec,
        verified_items=opts.get("verified_items", ()),
        receipt_digest=_dg(f"rcpt-{rev_id}-{child_id}-{target}"),
        is_supplemental=opts.get("is_supplemental", False),
    )


def _facts(**overrides: Unpack[_FactsOverrides]) -> DeliveryFacts:
    return DeliveryFacts(
        owner_id=overrides.get("owner_id", OWNER),
        parent_id=overrides.get("parent_id", PARENT),
        submission_id=overrides.get("submission_id", SUB),
        business_attempt=overrides.get("business_attempt", ATTEMPT),
        manifest_digest=overrides.get("manifest_digest", MANIFEST),
        target=overrides.get("target", "web"),
        accepted=overrides.get("accepted", True),
        manifest_locked=overrides.get("manifest_locked", True),
        required_items=overrides.get("required_items", ("item_a", "item_b")),
        optional_items=overrides.get("optional_items", ()),
        promised_code_items=overrides.get("promised_code_items", ()),
        reproducibility_materials=overrides.get(
            "reproducibility_materials", ()
        ),
        reproducibility_provided=overrides.get("reproducibility_provided", ()),
        revision=overrides.get("revision"),
        readbacks=overrides.get("readbacks", ()),
        supplemental_group_ids=overrides.get("supplemental_group_ids", ()),
        linked_late_deliveries=overrides.get("linked_late_deliveries", ()),
        execution_status=overrides.get("execution_status", "running"),
        compute_timed_out=overrides.get("compute_timed_out", False),
        cancel_confirmed=overrides.get("cancel_confirmed", False),
        cancel_confirmed_at=overrides.get("cancel_confirmed_at"),
        cancel_after_effective=overrides.get("cancel_after_effective", False),
        browser_disconnected=overrides.get("browser_disconnected", False),
        correction_withdrawn=overrides.get("correction_withdrawn", False),
        conflicting_terminals=overrides.get("conflicting_terminals", False),
        original_delivery_closed=overrides.get(
            "original_delivery_closed", False
        ),
        closed_at=overrides.get("closed_at"),
        has_active_formal_retry=overrides.get(
            "has_active_formal_retry", False
        ),
        retry_eligible=overrides.get("retry_eligible", False),
        eligibility_expires_at=overrides.get("eligibility_expires_at"),
        service_failure_terminated=overrides.get(
            "service_failure_terminated", False
        ),
        service_timeout_terminated=overrides.get(
            "service_timeout_terminated", False
        ),
        terminated_at=overrides.get("terminated_at"),
        termination_cause=overrides.get("termination_cause"),
        failure_after_effective=overrides.get(
            "failure_after_effective", False
        ),
        save_failure_events=overrides.get("save_failure_events", ()),
        parent_deadline_utc=overrides.get("parent_deadline_utc", DEADLINE),
        late_delivery_cutoff_utc=overrides.get(
            "late_delivery_cutoff_utc", LATE_CUTOFF
        ),
        delivery_index=overrides.get("delivery_index"),
        target_ordering_unknown=overrides.get(
            "target_ordering_unknown", False
        ),
        frozen_batch_id=overrides.get("frozen_batch_id"),
    )


def test_outcomes_boundary() -> None:
    """Verify F4 revision isolation, retry expiry, late close, and causes."""
    entry_a = _entry(
        CHILD_A, "grp-a1", required=("item_a",), covered=("item_a",)
    )
    entry_b = _entry(
        CHILD_B, "grp-b1", required=("item_b",), covered=("item_b",)
    )
    rev_v1 = _revision("rev-v1", 1, (entry_a, entry_b))
    rev_v2 = _revision("rev-v2", 2, (entry_a, entry_b), base_rev="rev-v1")

    # Compute timed out, original delivery still open, valid retry active.
    active = classify(
        _facts(
            revision=rev_v2,
            compute_timed_out=True,
            execution_status="timed_out",
            original_delivery_closed=False,
            has_active_formal_retry=True,
            retry_eligible=True,
            eligibility_expires_at=LATE_CUTOFF,
            delivery_index=2,
        ),
        cutoff=110,
    )
    # Eligibility expired with no confirmed service failure termination.
    expired = classify(
        _facts(
            revision=rev_v2,
            compute_timed_out=True,
            execution_status="timed_out",
            original_delivery_closed=False,
            has_active_formal_retry=True,
            retry_eligible=True,
            eligibility_expires_at=LATE_CUTOFF,
            delivery_index=2,
        ),
        cutoff=120,
    )
    assert active.service == "running" and expired.service == "unknown"

    # Original delivery closed first; linked late delivery does not alter it.
    closed_then_late = classify(
        _facts(
            revision=rev_v1,
            original_delivery_closed=True,
            closed_at=105,
            service_failure_terminated=True,
            terminated_at=105,
            termination_cause="delivery_failure",
            frozen_batch_id="batch-before",
            linked_late_deliveries=(
                LinkedLateDelivery(
                    delivery_id="late-1",
                    group_id="grp-a1",
                    revision_id="rev-v1",
                    delivered_at=115,
                    proven_non_effective_before_link=True,
                    target="web",
                ),
            ),
            readbacks=(
                _readback("rev-v1", CHILD_A, "grp-a1", effective_at=115),
                _readback("rev-v1", CHILD_B, "grp-b1", effective_at=115),
            ),
        ),
        cutoff=120,
    )
    assert closed_then_late.original_unchanged
    assert closed_then_late.accepted_count == 1
    assert closed_then_late.service == "failed"
    assert not closed_then_late.complete

    # F4: V1 only read back child A, V2 only read back child B; stale V1 ack
    # must not be applied to V2, keeping split_revisions incomplete.
    split_revisions = classify(
        _facts(
            revision=rev_v2,
            readbacks=(
                _readback("rev-v1", CHILD_A, "grp-a1", effective_at=108),
                _readback("rev-v2", CHILD_B, "grp-b1", effective_at=95),
            ),
        ),
        cutoff=115,
    )
    accepted_count = split_revisions.accepted_count
    v1_ack_applied_to_v2 = any(
        "rev-v1" in item for item in split_revisions.matched_readbacks
    )
    assert not split_revisions.complete and accepted_count == 1
    assert any("rev-v1" in item for item in split_revisions.ignored_readbacks)

    both_verified_v2 = classify(
        _facts(
            revision=rev_v2,
            readbacks=(
                _readback("rev-v1", CHILD_A, "grp-a1", effective_at=85),
                _readback("rev-v2", CHILD_A, "grp-a1", effective_at=94),
                _readback("rev-v2", CHILD_B, "grp-b1", effective_at=95),
            ),
        ),
        cutoff=115,
    )
    assert not v1_ack_applied_to_v2 and both_verified_v2.complete
    assert both_verified_v2.service == "succeeded"

    # Compute timed out, but formal retry closed due to save failure.
    save_failure = classify(
        _facts(
            revision=rev_v2,
            compute_timed_out=True,
            execution_status="timed_out",
            original_delivery_closed=True,
            closed_at=108,
            service_failure_terminated=True,
            terminated_at=108,
            termination_cause="save_failure",
            save_failure_events=("save-fail-1",),
        ),
        cutoff=115,
    )
    assert save_failure.service == "failed" and not save_failure.timeout
    assert save_failure.save_failure_events == ("save-fail-1",)

    # Service explicitly terminated due to timeout (no valid active path).
    service_timeout = classify(
        _facts(
            revision=rev_v2,
            compute_timed_out=True,
            execution_status="timed_out",
            original_delivery_closed=True,
            closed_at=120,
            service_failure_terminated=True,
            service_timeout_terminated=True,
            terminated_at=120,
            termination_cause="service_timeout",
        ),
        cutoff=125,
    )
    assert service_timeout.timeout and service_timeout.service == "failed"


def test_optional_missing_reproducibility_and_promised_code() -> None:
    """Optional gaps degrade success; promised code is required."""
    entry_a = _entry(
        CHILD_A, "grp-a1", required=("item_a",), covered=("item_a",)
    )
    entry_b = _entry(
        CHILD_B, "grp-b1", required=("item_b",), covered=("item_b",)
    )
    rev = _revision("rev-opt", 1, (entry_a, entry_b))
    rbs = (
        _readback("rev-opt", CHILD_A, "grp-a1", effective_at=90),
        _readback("rev-opt", CHILD_B, "grp-b1", effective_at=92),
    )

    degraded = classify(
        _facts(
            revision=rev,
            optional_items=("extra_plot",),
            reproducibility_materials=("env_lock", "random_seed"),
            reproducibility_provided=("random_seed",),
            readbacks=rbs,
        ),
        cutoff=100,
    )
    assert degraded.service == "succeeded"
    assert degraded.complete
    assert degraded.degraded
    assert degraded.optional_missing == ("extra_plot",)
    assert degraded.reproducibility_incomplete
    assert degraded.reproducibility_missing == ("env_lock",)
    assert not degraded.late

    missing_code = classify(
        _facts(
            revision=rev,
            promised_code_items=("analysis_script",),
            readbacks=rbs,
        ),
        cutoff=100,
    )
    assert not missing_code.complete
    assert missing_code.service == "unknown"
    assert "analysis_script" in missing_code.required_missing


def test_missing_manifest_save_failure_silence_and_cancel_rules() -> None:
    """Verify missing manifest, save failure, silence, cancel, conflicts."""
    no_manifest = classify(
        _facts(manifest_locked=False, required_items=()),
        cutoff=100,
    )
    assert not no_manifest.complete
    assert no_manifest.service == "unknown"
    assert no_manifest.failure_reason == "missing_manifest"

    single_save_fail = classify(
        _facts(
            save_failure_events=("put-err-1",),
            has_active_formal_retry=False,
            service_failure_terminated=False,
        ),
        cutoff=105,
    )
    assert single_save_fail.service == "unknown"
    assert single_save_fail.save_failure_events == ("put-err-1",)
    assert not single_save_fail.timeout

    silence = classify(
        _facts(
            has_active_formal_retry=False,
            service_failure_terminated=False,
            service_timeout_terminated=False,
        ),
        cutoff=200,
    )
    assert silence.service == "unknown" and not silence.timeout

    cancelled = classify(
        _facts(cancel_confirmed=True, cancel_confirmed_at=70),
        cutoff=100,
    )
    assert cancelled.service == "cancelled"
    assert cancelled.accepted_count == 1
    assert not cancelled.complete

    not_cancel = classify(
        _facts(
            browser_disconnected=True,
            correction_withdrawn=True,
            cancel_confirmed=False,
            has_active_formal_retry=True,
            retry_eligible=True,
            eligibility_expires_at=LATE_CUTOFF,
        ),
        cutoff=105,
    )
    assert not_cancel.service == "running"

    conflict = classify(
        _facts(
            cancel_confirmed=True,
            cancel_confirmed_at=70,
            service_failure_terminated=True,
            terminated_at=75,
            conflicting_terminals=True,
        ),
        cutoff=100,
    )
    assert conflict.service == "unknown"
    assert conflict.conflicting_terminals
    assert conflict.reconciliation_required


def test_intra_child_splice_and_bot_cannot_impersonate_web() -> None:
    """Reject intra-child splices and cross-target Bot readback for Web."""
    e1 = _entry(
        CHILD_A, "grp-a1", source=1, required=("item_a",), covered=("item_a",)
    )
    e2 = _entry(
        CHILD_A, "grp-a2", source=2, required=("item_b",), covered=("item_b",)
    )
    spliced_rev = _revision("rev-splice", 1, (e1, e2))
    spliced = classify(
        _facts(
            revision=spliced_rev,
            readbacks=(
                _readback("rev-splice", CHILD_A, "grp-a1", effective_at=90),
                _readback("rev-splice", CHILD_A, "grp-a2", effective_at=91),
            ),
        ),
        cutoff=100,
    )
    assert not spliced.complete
    assert "intra_child_splice_detected" in spliced.reasons

    entry_a = _entry(
        CHILD_A, "grp-a1", required=("item_a",), covered=("item_a",)
    )
    entry_b = _entry(
        CHILD_B, "grp-b1", required=("item_b",), covered=("item_b",)
    )
    rev = _revision("rev-tgt", 1, (entry_a, entry_b))
    web_view = classify(
        _facts(
            target="web",
            revision=rev,
            readbacks=(
                _readback(
                    "rev-tgt", CHILD_A, "grp-a1", target="bot", effective_at=90
                ),
                _readback(
                    "rev-tgt", CHILD_B, "grp-b1", target="bot", effective_at=91
                ),
            ),
        ),
        cutoff=100,
    )
    assert not web_view.complete
    assert web_view.service != "succeeded"
    assert not web_view.bot_standalone
    assert len(web_view.ignored_readbacks) == 2

    bot_view = classify(
        _facts(
            target="bot",
            revision=rev,
            readbacks=(
                _readback(
                    "rev-tgt", CHILD_A, "grp-a1", target="bot", effective_at=90
                ),
                _readback(
                    "rev-tgt", CHILD_B, "grp-b1", target="bot", effective_at=91
                ),
            ),
        ),
        cutoff=100,
    )
    assert bot_view.complete
    assert bot_view.service == "succeeded"
    assert bot_view.bot_standalone

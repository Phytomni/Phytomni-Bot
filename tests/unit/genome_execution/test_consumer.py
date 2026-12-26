# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary and consumer-contract tests for GenomeAgent delivery views."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CONTRACT_VERSION,
    FORBIDDEN_MCP_SCHEMA_FIELDS,
    Actor,
    CandidateEntry,
    ConsumerNegotiation,
    FileEntry,
    GroupProvenance,
    ReproductionDiff,
    RunView,
    assert_no_consumer_conflation,
    find_transport_private_fields,
    negotiate_consumer,
    parse_control_request,
    project,
    strip_transport_private_fields,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
DELIVERY_DOC_PATH = (
    REPO_ROOT / "docs" / "contracts" / "genome-execution" / "delivery.json"
)
_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64
_DIGEST_C = "c" * 64
_DEADLINE = 1_766_538_000


def _v2_consumer(consumer_id: str = "web-v2") -> ConsumerNegotiation:
    """Return a confirmed compatible generation-1 delivery consumer."""
    return ConsumerNegotiation(
        consumer_id=consumer_id,
        contract_version=DELIVERY_CONTRACT_VERSION,
        confirmed_compatible=True,
        supports_separated_groups=True,
        supports_independent_axes=True,
        supports_late_delivery_link=True,
        supports_correction_invalidation=True,
    )


def _owner_actor(
    surface: str = "polling",
    consumer: ConsumerNegotiation | None = None,
) -> Actor:
    return Actor(
        actor_id="owner-1",
        role="owner",
        surface=surface,
        consumer=consumer if consumer is not None else _v2_consumer(),
    )


def _outsider_actor(surface: str = "polling") -> Actor:
    return Actor(
        actor_id="outsider-9",
        role="outsider",
        surface=surface,
        consumer=_v2_consumer("outsider-client"),
    )


def _partial_late_run_view() -> RunView:
    """Formal group has table+figure; supplemental late group has report."""
    table_file = FileEntry(
        file_id="f-table",
        name="table.tsv",
        item="table",
        category="formal",
        group_id="grp-formal-1",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_A,
        effective_at=_DEADLINE - 60,
        delivered_late=False,
        target="web",
    )
    figure_file = FileEntry(
        file_id="f-figure",
        name="figure.png",
        item="figure",
        category="formal",
        group_id="grp-formal-1",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_B,
        effective_at=_DEADLINE - 60,
        delivered_late=False,
        target="web",
    )
    report_file = FileEntry(
        file_id="f-report",
        name="report.md",
        item="report",
        category="supplemental",
        group_id="grp-supp-1",
        source_execution_id="exec-3",
        source_attempt_seq=3,
        content_digest=_DIGEST_C,
        effective_at=_DEADLINE + 300,
        delivered_late=True,
        target="web",
        compatibility_note="independent_execution_unverified",
    )
    formal = GroupProvenance(
        group_id="grp-formal-1",
        category="formal",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        group_revision=1,
        target="web",
        effective_at=_DEADLINE - 60,
        delivered_late=False,
        files=(table_file, figure_file),
        compatibility_note="formal_selected",
    )
    supplemental = GroupProvenance(
        group_id="grp-supp-1",
        category="supplemental",
        source_execution_id="exec-3",
        source_attempt_seq=3,
        group_revision=1,
        target="web",
        effective_at=_DEADLINE + 300,
        delivered_late=True,
        linked_late=True,
        files=(report_file,),
        compatibility_note="independent_execution_unverified",
        scope_note="does_not_fill_formal_gap",
    )
    return RunView(
        run_id="run-partial-1",
        owner_id="owner-1",
        original_run_status="failed",
        execution_status="failed",
        required_items=frozenset({"table", "figure", "report"}),
        optional_items=frozenset({"notebook"}),
        formal_groups=(formal,),
        supplemental_groups=(supplemental,),
        candidates=(
            CandidateEntry(
                candidate_id="cand-1",
                item="report",
                source_execution_id="exec-3",
                status="staged",
                reason="not_formal_source",
            ),
        ),
        parent_deadline_utc=_DEADLINE,
        bot_ready=True,
        web_effective_at=_DEADLINE - 60,
        web_owner_readable=True,
        web_delivery_closed=True,
        historical_service="failed",
        goal_met=False,
        reusable=False,
        reusable_reason="formal_missing_required",
        historical_basis=("exec-2:formal", "exec-3:supplemental"),
        reproduction_diff=ReproductionDiff(
            promised_items=frozenset({"code", "env"}),
            provided_items=frozenset({"code"}),
            missing_items=frozenset({"env"}),
            substitutions=("python-patch-alt",),
            incomplete=True,
        ),
        current_work_report_version=4,
        single_run_report_revision=2,
        private_metadata={
            "__parent_id": "secret-parent",
            "capability_token": "tok-secret",
            "delivery_internal": {"inventory_ref": "/private/inv.json"},
        },
    )


def _corrected_run_view() -> RunView:
    """Previously successful formal run after key evidence correction."""
    files = tuple(
        FileEntry(
            file_id=f"f-{item}",
            name=f"{item}.dat",
            item=item,
            category="formal",
            group_id="grp-ok-1",
            source_execution_id="exec-1",
            source_attempt_seq=1,
            content_digest=digest,
            effective_at=_DEADLINE - 120,
            delivered_late=False,
            target="web",
            invalidated=True,
            historical_basis=True,
        )
        for item, digest in (
            ("table", _DIGEST_A),
            ("figure", _DIGEST_B),
            ("report", _DIGEST_C),
        )
    )
    formal = GroupProvenance(
        group_id="grp-ok-1",
        category="formal",
        source_execution_id="exec-1",
        source_attempt_seq=1,
        group_revision=1,
        target="web",
        effective_at=_DEADLINE - 120,
        files=files,
        compatibility_note="historical_formal_basis",
    )
    return RunView(
        run_id="run-corrected-1",
        owner_id="owner-1",
        original_run_status="succeeded",
        execution_status="completed",
        required_items=frozenset({"table", "figure", "report"}),
        formal_groups=(formal,),
        parent_deadline_utc=_DEADLINE,
        bot_ready=True,
        web_effective_at=_DEADLINE - 120,
        web_owner_readable=True,
        web_delivery_closed=True,
        historical_service="success",
        goal_met=True,
        reusable=True,
        key_evidence_corrected=True,
        correction_refs=("corr-2026-01",),
        historical_basis=("exec-1:formal:v1",),
        current_work_report_version=7,
        single_run_report_revision=3,
    )


def test_consumer_boundary() -> None:
    """Enforce outsider redaction, separated lists, and correction axes."""
    partial = _partial_late_run_view()
    outsider = project(partial, _outsider_actor())
    owner = project(partial, _owner_actor())
    corrected = project(_corrected_run_view(), _owner_actor())

    assert not outsider.files and not outsider.candidates
    assert owner.formal_missing == {"report"}
    assert owner.supplements and owner.late and not owner.complete
    assert corrected.historical_service == "success"
    assert not corrected.current_goal_met and not corrected.reusable

    assert owner.original_run_status == "failed"
    assert owner.current_work_report_version == 4
    assert owner.historical_basis == ("exec-2:formal", "exec-3:supplemental")
    assert owner.reproduction_diff.missing_items == frozenset({"env"})
    assert owner.actual_delivery_times == {
        "grp-formal-1": _DEADLINE - 60,
        "grp-supp-1": _DEADLINE + 300,
    }
    assert {f.item for f in owner.files} == {"table", "figure"}
    assert {g.category for g in owner.supplements} == {"supplemental"}
    assert corrected.axes.service == "success"
    assert corrected.axes.goal == "unmet"
    assert corrected.axes.reuse == "invalidated"
    assert corrected.axes.execution == "completed"
    assert owner.axes.execution == "failed"
    assert owner.axes.delivery == "late_supplemented"
    assert owner.axes.service == "failed"
    assert owner.axes.reproduction == "incomplete"
    assert owner.axes.reuse == "ineligible"

    # Legacy consumer conflating formal + supplemental or Bot -> Web fails.
    merged_payload = {
        "files": [
            {"file_id": "f-table", "category": "formal"},
            {"file_id": "f-report", "category": "supplemental"},
        ],
        "formal_groups": [{"group_id": "g1", "category": "formal"}],
        "supplements": [{"group_id": "g2", "category": "supplemental"}],
    }
    assert "merged_formal_and_supplemental" in assert_no_consumer_conflation(
        merged_payload
    )

    bot_mapped_payload = {
        "bot_ready": True,
        "web_owner_readable": False,
        "service": "success",
        "axes": {"service": "success"},
    }
    assert "bot_completion_mapped_to_web_success" in (
        assert_no_consumer_conflation(bot_mapped_payload)
    )


def test_bot_ready_never_becomes_web_success() -> None:
    """Bot-side readiness without Web readback stays incomplete and non-ok."""
    base = _partial_late_run_view()
    report = FileEntry(
        file_id="f-report-formal",
        name="report.md",
        item="report",
        category="formal",
        group_id="grp-formal-all",
        source_execution_id="exec-4",
        source_attempt_seq=4,
        content_digest=_DIGEST_C,
        effective_at=None,
        target="bot",
        owner_readable=False,
    )
    formal = GroupProvenance(
        group_id="grp-formal-all",
        category="formal",
        source_execution_id="exec-4",
        source_attempt_seq=4,
        target="bot",
        effective_at=None,
        files=(
            base.formal_groups[0]
            .files[0]
            ._replace(
                group_id="grp-formal-all",
                target="bot",
                owner_readable=False,
            ),
            base.formal_groups[0]
            .files[1]
            ._replace(
                group_id="grp-formal-all",
                target="bot",
                owner_readable=False,
            ),
            report,
        ),
    )
    view = base._replace(
        original_run_status="succeeded",
        execution_status="completed",
        formal_groups=(formal,),
        supplemental_groups=(),
        bot_ready=True,
        web_owner_readable=False,
        web_delivery_closed=False,
        historical_service="unknown",
        goal_met=True,
        reusable=False,
    )
    projected = project(view, _owner_actor())
    assert not projected.complete
    assert projected.axes.service != "success"
    assert projected.historical_service != "success"
    assert not projected.current_goal_met


def test_incompatible_unconfirmed_consumer_blocked_from_v2() -> None:
    """Legacy or unconfirmed consumers cannot receive v2 delivery payloads."""
    unconfirmed = _v2_consumer("old-web")._replace(confirmed_compatible=False)
    decision = negotiate_consumer(unconfirmed)
    assert not decision.allowed_v2
    assert decision.mode == "legacy_readonly"
    assert "consumer_unconfirmed" in decision.rejection_reasons

    missing_caps = ConsumerNegotiation(
        consumer_id="flat-web",
        contract_version=DELIVERY_CONTRACT_VERSION,
        confirmed_compatible=True,
        supports_separated_groups=False,
        supports_independent_axes=True,
        supports_late_delivery_link=True,
        supports_correction_invalidation=True,
    )
    bad = negotiate_consumer(missing_caps)
    assert not bad.allowed_v2
    assert "missing_separated_groups_support" in bad.rejection_reasons

    wrong_gen = _v2_consumer("v9-web")._replace(contract_version="9.0.0")
    assert negotiate_consumer(wrong_gen).mode == "rejected"

    projected = project(
        _partial_late_run_view(),
        _owner_actor(consumer=unconfirmed),
    )
    assert projected.contract_mode == "legacy_readonly"
    wire = projected.to_wire_dict()
    assert "supplements" not in wire
    assert "formal_groups" not in wire
    assert "axes" not in wire
    assert wire["contract_mode"] == "legacy_readonly"
    assert wire["service"] != "success"
    assert not find_transport_private_fields(wire)


def test_independent_control_parameter_and_nl_semantics() -> None:
    """Recompute, reference, confirm, and stop-late remain independent."""
    intents = parse_control_request(
        params={
            "recompute": True,
            "reference_ids": ["art-1", "art-2"],
            "confirmation_id": "conf-7",
            "stop_pending_late_delivery": True,
        }
    )
    by_action = {intent.action: intent for intent in intents}
    assert set(by_action) == {
        "recompute",
        "reference",
        "confirm",
        "stop_pending_late_delivery",
    }
    assert by_action["recompute"].force_recompute is True
    assert by_action["recompute"].reference_ids == ()
    assert by_action["recompute"].stop_late_delivery is False
    assert by_action["reference"].reference_ids == ("art-1", "art-2")
    assert by_action["reference"].force_recompute is False
    assert by_action["confirm"].confirmation_id == "conf-7"
    assert by_action["confirm"].force_recompute is False
    assert by_action["stop_pending_late_delivery"].stop_late_delivery is True
    assert by_action["stop_pending_late_delivery"].force_recompute is False

    nl_zh = parse_control_request(query="请重新计算并停止待补交")
    assert {i.action for i in nl_zh} == {
        "recompute",
        "stop_pending_late_delivery",
    }
    assert all(i.source == "natural_language" for i in nl_zh)

    ambiguous = parse_control_request(query="请引用刚才那个文件")
    assert len(ambiguous) == 1
    assert ambiguous[0].action == "reference"
    assert ambiguous[0].ambiguous is True
    assert ambiguous[0].clarification_required is True

    conflict = parse_control_request(
        params={"recompute": False},
        query="Please recompute from scratch",
    )
    recomp = next(i for i in conflict if i.action == "recompute")
    assert "parameter_nl_conflict" in recomp.raw_conflicts
    assert recomp.force_recompute is False


def test_delivery_json_contract_and_no_private_field_leaks() -> None:
    """Published delivery.json matches runtime constants and stays honest."""
    doc = json.loads(DELIVERY_DOC_PATH.read_text(encoding="utf-8"))
    assert doc["contract_name"] == "genome-delivery"
    assert doc["contract_version"] == DELIVERY_CONTRACT_VERSION
    assert doc["evidence_scope"] == "synthetic_bot_local_shape"
    signoff = doc["sign_off_status"]
    assert signoff["web_consumer"] == "signed"
    assert signoff["manuscript_consumer"] == "signed"
    assert signoff["platform_enforcement"] == "unverified"
    assert signoff["release_owner"] == "pending_signoff"
    assert set(doc["forbidden_public_schema_fields"]) == set(
        FORBIDDEN_MCP_SCHEMA_FIELDS
    )
    raw_text = DELIVERY_DOC_PATH.read_text(encoding="utf-8")
    for banned in ("Task 29", "Phase ", "Step ", "Stage ", "B5", "P1c"):
        assert banned not in raw_text

    leaked = {
        "ok": True,
        "__parent_id": "p-1",
        "nested": {"delivery_internal": {"a": 1}, "keep": "yes"},
    }
    cleaned = strip_transport_private_fields(leaked)
    assert cleaned == {"ok": True, "nested": {"keep": "yes"}}
    assert not find_transport_private_fields(cleaned)
    assert set(find_transport_private_fields(leaked)) == {
        "__parent_id",
        "delivery_internal",
    }

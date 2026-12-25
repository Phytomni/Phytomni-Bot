# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Scenarios 07-11 for the deterministic R5 x R6 cross-scenario pack."""

from __future__ import annotations

from typing import Any

from mcp_server_phytomni.contracts.genome_delivery import (
    CandidateEntry,
    ControlIntent,
)

from . import _r5_r6_helpers as _core

__all__ = ["build_tail_scenarios"]

_DEADLINE = _core.R5_R6_DEADLINE
_DIGEST_B = _core.R5_R6_DIGEST_B
_DIGEST_C = _core.R5_R6_DIGEST_C


def _scenario_07_equal_tie_and_report_isolation() -> dict[str, Any]:
    formal_tbl = _core.make_file(
        "f-s7-tbl",
        "table.tsv",
        "table",
        group_id="g-s7-formal",
        effective_at=_DEADLINE - 35,
    )
    return {
        "id": "r5_r6_07_equal_coverage_tie_and_report_conflict_isolation",
        "acceptance_refs": ["A11", "A15"],
        "summary": (
            "Equal-coverage ties await explicit choice without extending "
            "parent deadline; supplemental failure never retracts formal "
            "outputs and older reports never overwrite newer versions."
        ),
        "expected": {
            "primary_candidates": 2,
            "primary_current_work_report_version": 3,
            "primary_complete": False,
            "supp_failure_retracted": False,
            "supp_failure_can_download": True,
        },
        "delivery_view": _core.project_owner_wire(
            _core.make_base_view(
                "run-r5r6-07-tie",
                original_run_status="failed",
                execution_status="failed",
                required_items=frozenset({"table", "figure"}),
                formal_groups=(
                    _core.make_group(
                        "g-s7-formal",
                        (formal_tbl,),
                        effective_at=_DEADLINE - 35,
                    ),
                ),
                candidates=(
                    CandidateEntry(
                        candidate_id="cand-s7-a",
                        item="figure",
                        source_execution_id="exec-2",
                        status="awaiting_choice",
                        reason="equal_coverage_tie",
                    ),
                    CandidateEntry(
                        candidate_id="cand-s7-b",
                        item="figure",
                        source_execution_id="exec-3",
                        status="awaiting_choice",
                        reason="equal_coverage_tie",
                    ),
                ),
                current_work_report_version=3,
                single_run_report_revision=2,
                historical_service="failed",
                goal_met=False,
                reusable=False,
            )
        ),
        "companions": {
            "supplemental_failure_keeps_formal": _core.project_owner_wire(
                _core.make_base_view(
                    "run-r5r6-07-supp-fail",
                    original_run_status="failed",
                    execution_status="failed",
                    required_items=frozenset({"table", "figure"}),
                    formal_groups=(
                        _core.make_group(
                            "g-s7-formal",
                            (formal_tbl,),
                            effective_at=_DEADLINE - 35,
                        ),
                    ),
                    supplemental_groups=(),
                    current_work_report_version=3,
                    single_run_report_revision=2,
                    historical_service="failed",
                    goal_met=False,
                    reusable=False,
                )
            ),
        },
    }


def _scenario_08_entry_close_and_retry_stats() -> dict[str, Any]:
    formal_files = (
        _core.make_file("f-s8-tbl", "table.tsv", "table", group_id="g-s8-f"),
        _core.make_file(
            "f-s8-rep",
            "report.md",
            "report",
            group_id="g-s8-f",
            content_digest=_DIGEST_B,
        ),
    )
    return {
        "id": "r5_r6_08_entry_close_order_and_in_progress_stats",
        "acceptance_refs": ["A12"],
        "summary": (
            "Web close before publication fails service even when Bot is "
            "ready; valid formal retries remain running; expiry without "
            "terminal proof records unknown."
        ),
        "expected": {
            "primary_service_axis": "failed",
            "primary_complete": False,
            "retry_execution_axis": "running",
            "expired_service_axis": "unknown",
        },
        "delivery_view": _core.project_owner_wire(
            _core.make_base_view(
                "run-r5r6-08-closed-first",
                formal_groups=(_core.make_group("g-s8-f", formal_files),),
                bot_ready=True,
                web_effective_at=None,
                web_owner_readable=False,
                web_delivery_closed=True,
                historical_service="success",
            )
        ),
        "companions": {
            "formal_retry_in_progress": _core.project_owner_wire(
                _core.make_unready_view(
                    "run-r5r6-08-retrying",
                    original_run_status="running",
                    execution_status="running",
                )
            ),
            "expired_without_terminal_evidence": _core.project_owner_wire(
                _core.make_unready_view(
                    "run-r5r6-08-unknown-expired",
                    original_run_status="unknown",
                    execution_status="unknown",
                    web_delivery_closed=True,
                )
            ),
        },
    }


def _scenario_09_expired_confirm_and_supp_reuse() -> dict[str, Any]:
    formal_tbl = _core.make_file(
        "f-s9-tbl", "table.tsv", "table", group_id="g-s9-f"
    )
    supp_rep = _core.make_file(
        "f-s9-rep",
        "report.md",
        "report",
        "supplemental",
        group_id="g-s9-s",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_B,
        effective_at=_DEADLINE + 60,
        delivered_late=True,
    )
    standalone_rep = _core.make_file(
        "f-s9-rep",
        "report.md",
        "report",
        group_id="g-s9-standalone",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_B,
        effective_at=_DEADLINE - 10,
    )
    return {
        "id": "r5_r6_09_expired_confirmation_and_supplemental_reuse",
        "acceptance_refs": ["A10", "A14"],
        "summary": (
            "Expired confirmation never dispatches; delivered supplements "
            "cannot be cross-execution spliced for reuse, but may auto-reuse "
            "only when independently satisfying a new single-group request."
        ),
        "expected": {
            "primary_reusable": False,
            "primary_reuse_axis": "ineligible",
            "standalone_reusable": True,
            "standalone_reuse_axis": "eligible",
        },
        "delivery_view": _core.project_owner_wire(
            _core.make_base_view(
                "run-r5r6-09-no-splice-reuse",
                original_run_status="failed",
                execution_status="failed",
                formal_groups=(_core.make_group("g-s9-f", (formal_tbl,)),),
                supplemental_groups=(
                    _core.make_group(
                        "g-s9-s",
                        (supp_rep,),
                        "supplemental",
                        source_execution_id="exec-2",
                        source_attempt_seq=2,
                        effective_at=_DEADLINE + 60,
                        delivered_late=True,
                        linked_late=True,
                    ),
                ),
                historical_service="failed",
                goal_met=False,
                reusable=False,
                reusable_reason="cross_execution_splice_forbidden",
            )
        ),
        "companions": {
            "supplemental_standalone_reuse_eligible": _core.project_owner_wire(
                _core.make_base_view(
                    "run-r5r6-09-standalone-reuse",
                    required_items=frozenset({"report"}),
                    formal_groups=(
                        _core.make_group(
                            "g-s9-standalone",
                            (standalone_rep,),
                            source_execution_id="exec-2",
                            source_attempt_seq=2,
                            effective_at=_DEADLINE - 10,
                        ),
                    ),
                    web_effective_at=_DEADLINE - 10,
                    reusable=True,
                )
            ),
        },
    }


def _scenario_10_explicit_reference_and_correction() -> dict[str, Any]:
    formal_files = (
        _core.make_file("f-s10-tbl", "table.tsv", "table", group_id="g-s10-f"),
        _core.make_file(
            "f-s10-rep",
            "report.md",
            "report",
            group_id="g-s10-f",
            content_digest=_DIGEST_B,
        ),
    )
    supp_ref = _core.make_file(
        "f-supp-report",
        "supp_report.md",
        "report",
        "supplemental",
        group_id="g-s10-s",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_C,
        effective_at=_DEADLINE + 70,
        delivered_late=True,
    )
    ref_intent = ControlIntent(
        action="reference",
        source="parameter",
        reference_ids=("f-supp-report",),
    )
    return {
        "id": "r5_r6_10_supplemental_explicit_reference_and_exact_correction",
        "acceptance_refs": ["A13", "A16"],
        "summary": (
            "Supplemental files may be explicitly referenced without auto-"
            "filling prior gaps; exact-version correction or retraction "
            "invalidates current goal/reuse while preserving historical "
            "service."
        ),
        "expected": {
            "primary_historical_service": "success",
            "primary_current_goal_met": False,
            "primary_reuse_axis": "invalidated",
            "retracted_can_download": False,
        },
        "delivery_view": _core.project_owner_wire(
            _core.make_base_view(
                "run-r5r6-10-ref-corrected",
                formal_groups=(_core.make_group("g-s10-f", formal_files),),
                supplemental_groups=(
                    _core.make_group(
                        "g-s10-s",
                        (supp_ref,),
                        "supplemental",
                        source_execution_id="exec-2",
                        source_attempt_seq=2,
                        effective_at=_DEADLINE + 70,
                        delivered_late=True,
                        linked_late=True,
                    ),
                ),
                key_evidence_corrected=True,
                correction_refs=("corr-exact-v1",),
                control_intents=(ref_intent,),
            )
        ),
        "companions": {
            "retracted_exact_version_blocked": _core.project_owner_wire(
                _core.make_base_view(
                    "run-r5r6-10-retracted",
                    formal_groups=(_core.make_group("g-s10-f", formal_files),),
                    retracted=True,
                    retraction_reason="exact_version_retracted",
                )
            ),
        },
    }


def _scenario_11_post_close_identity_and_frozen_batch() -> dict[str, Any]:
    formal_tbl = _core.make_file(
        "f-s11-tbl", "table.tsv", "table", group_id="g-s11-f"
    )
    post_close_supp = _core.make_file(
        "f-s11-supp",
        "report.md",
        "report",
        "supplemental",
        group_id="g-s11-s",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_B,
        effective_at=_DEADLINE + 240,
        delivered_late=True,
    )
    complete_files = (
        _core.make_file(
            "f-s11-ok-tbl", "table.tsv", "table", group_id="g-s11-ok"
        ),
        _core.make_file(
            "f-s11-ok-rep",
            "report.md",
            "report",
            group_id="g-s11-ok",
            content_digest=_DIGEST_B,
        ),
    )
    return {
        "id": "r5_r6_11_post_close_late_delivery_identity_and_frozen_batch",
        "acceptance_refs": ["A12"],
        "summary": (
            "Independent late delivery after Web close never reopens the "
            "original service verdict or rewrites frozen batches; unclosed "
            "deliveries verify once on real owner readback."
        ),
        "expected": {
            "primary_historical_service": "failed",
            "primary_delivery_axis": "late_supplemented",
            "primary_complete": False,
            "open_delivery_complete": True,
            "open_delivery_service": "success",
        },
        "delivery_view": _core.project_owner_wire(
            _core.make_base_view(
                "run-r5r6-11-post-close",
                original_run_status="failed",
                execution_status="failed",
                formal_groups=(_core.make_group("g-s11-f", (formal_tbl,)),),
                supplemental_groups=(
                    _core.make_group(
                        "g-s11-s",
                        (post_close_supp,),
                        "supplemental",
                        source_execution_id="exec-2",
                        source_attempt_seq=2,
                        effective_at=_DEADLINE + 240,
                        delivered_late=True,
                        linked_late=True,
                    ),
                ),
                web_delivery_closed=True,
                historical_service="failed",
                goal_met=False,
                reusable=False,
            )
        ),
        "companions": {
            "open_delivery_verified_once": _core.project_owner_wire(
                _core.make_base_view(
                    "run-r5r6-11-open-ok",
                    formal_groups=(
                        _core.make_group("g-s11-ok", complete_files),
                    ),
                    web_delivery_closed=False,
                    web_owner_readable=True,
                )
            ),
        },
    }


def build_tail_scenarios() -> list[dict[str, Any]]:
    """Return scenarios 07-11 of the R5 x R6 cross-scenario pack."""
    return [
        _scenario_07_equal_tie_and_report_isolation(),
        _scenario_08_entry_close_and_retry_stats(),
        _scenario_09_expired_confirm_and_supp_reuse(),
        _scenario_10_explicit_reference_and_correction(),
        _scenario_11_post_close_identity_and_frozen_batch(),
    ]

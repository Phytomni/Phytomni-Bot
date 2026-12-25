# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Deterministic builder for the 11 R5 x R6 cross-scenario wire fixtures."""

from __future__ import annotations

from typing import Any

from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CONTRACT_NAME,
    DELIVERY_CONTRACT_VERSION,
    CandidateEntry,
)

from ._r5_r6_cross_cases_tail import build_tail_scenarios
from ._r5_r6_helpers import (
    R5_R6_DEADLINE,
    R5_R6_DIGEST_A,
    R5_R6_DIGEST_B,
    R5_R6_DIGEST_C,
    R5_R6_DIGEST_D,
    bot_ready_run_view,
    make_base_view,
    make_file,
    make_group,
    make_unready_view,
    project_owner_wire,
)

__all__ = [
    "R5_R6_DEADLINE",
    "bot_ready_run_view",
    "build_r5_r6_cross_cases_pack",
]

_DIGEST_D = R5_R6_DIGEST_D


def _scenario_01_late_receipt_vs_first_late() -> dict[str, Any]:
    late_files = (
        make_file(
            "f-s1-tbl",
            "table.tsv",
            "table",
            group_id="g-s1-late",
            effective_at=R5_R6_DEADLINE + 120,
            delivered_late=True,
        ),
        make_file(
            "f-s1-rep",
            "report.md",
            "report",
            group_id="g-s1-late",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE + 120,
            delivered_late=True,
        ),
    )
    ontime_files = (
        make_file(
            "f-s1-on-tbl",
            "table.tsv",
            "table",
            group_id="g-s1-ontime",
            effective_at=R5_R6_DEADLINE - 30,
        ),
        make_file(
            "f-s1-on-rep",
            "report.md",
            "report",
            group_id="g-s1-ontime",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE - 30,
        ),
    )
    return {
        "id": "r5_r6_01_late_receipt_and_first_late_delivery",
        "acceptance_refs": ["A07"],
        "summary": (
            "Pre-deadline finalized undelivered output uses bounded late "
            "delivery; pre-deadline published late receipts stay on-time; "
            "post-deadline or unproven output is never delivered."
        ),
        "expected": {
            "primary_delivery_axis": "late",
            "primary_late": True,
            "primary_complete": True,
            "on_time_late": False,
            "unproven_complete": False,
        },
        "delivery_view": project_owner_wire(
            make_base_view(
                "run-r5r6-01-late",
                formal_groups=(
                    make_group(
                        "g-s1-late",
                        late_files,
                        effective_at=R5_R6_DEADLINE + 120,
                        delivered_late=True,
                    ),
                ),
                web_effective_at=R5_R6_DEADLINE + 120,
            )
        ),
        "companions": {
            "on_time_late_receipt": project_owner_wire(
                make_base_view(
                    "run-r5r6-01-ontime",
                    formal_groups=(
                        make_group(
                            "g-s1-ontime",
                            ontime_files,
                            effective_at=R5_R6_DEADLINE - 30,
                        ),
                    ),
                    web_effective_at=R5_R6_DEADLINE - 30,
                )
            ),
            "post_deadline_unproven_blocked": project_owner_wire(
                make_base_view(
                    "run-r5r6-01-unproven",
                    original_run_status="failed",
                    execution_status="failed",
                    formal_groups=(),
                    candidates=(
                        CandidateEntry(
                            candidate_id="cand-s1-unproven",
                            item="report",
                            source_execution_id="exec-1",
                            status="rejected_unproven_finalization",
                            reason="finalized_at_or_after_deadline",
                        ),
                    ),
                    bot_ready=False,
                    web_effective_at=None,
                    web_owner_readable=False,
                    web_delivery_closed=True,
                    historical_service="failed",
                    goal_met=False,
                    reusable=False,
                    late_delivery_eligible=False,
                )
            ),
        },
    }


def _scenario_02_budget_and_stop_races() -> dict[str, Any]:
    last_grant_files = (
        make_file(
            "f-s2-tbl",
            "table.tsv",
            "table",
            group_id="g-s2-last",
            effective_at=R5_R6_DEADLINE + 90,
            delivered_late=True,
        ),
        make_file(
            "f-s2-rep",
            "report.md",
            "report",
            group_id="g-s2-last",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE + 90,
            delivered_late=True,
        ),
    )
    partial_tbl = make_file(
        "f-s2-part",
        "table.tsv",
        "table",
        group_id="g-s2-part",
        effective_at=R5_R6_DEADLINE - 15,
    )
    return {
        "id": "r5_r6_02_budget_and_stop_races",
        "acceptance_refs": ["A07", "A09"],
        "summary": (
            "The last debited late-delivery grant may become effective while "
            "exhausting further eligibility; hold or stop-pending-late wins "
            "when established first."
        ),
        "expected": {
            "primary_complete": True,
            "primary_late_delivery_eligible": False,
            "hold_can_download": False,
            "stopped_delivery_axis": "stopped",
        },
        "delivery_view": project_owner_wire(
            make_base_view(
                "run-r5r6-02-last-grant",
                formal_groups=(
                    make_group(
                        "g-s2-last",
                        last_grant_files,
                        effective_at=R5_R6_DEADLINE + 90,
                        delivered_late=True,
                    ),
                ),
                web_effective_at=R5_R6_DEADLINE + 90,
                late_delivery_eligible=False,
            )
        ),
        "companions": {
            "isolation_hold_wins": project_owner_wire(
                make_base_view(
                    "run-r5r6-02-hold",
                    formal_groups=(make_group("g-s2-part", (partial_tbl,)),),
                    isolated_hold=True,
                    late_delivery_eligible=False,
                )
            ),
            "stop_pending_blocks_unsent": project_owner_wire(
                make_base_view(
                    "run-r5r6-02-stopped",
                    original_run_status="failed",
                    execution_status="failed",
                    formal_groups=(make_group("g-s2-part", (partial_tbl,)),),
                    historical_service="failed",
                    goal_met=False,
                    reusable=False,
                    pending_late_delivery_stopped=True,
                    late_delivery_eligible=False,
                )
            ),
        },
    }


def _scenario_03_parent_terminal_and_third_block() -> dict[str, Any]:
    clean_tbl = make_file(
        "f-s3-clean",
        "table.tsv",
        "table",
        group_id="g-s3-clean",
        effective_at=R5_R6_DEADLINE - 60,
    )
    return {
        "id": "r5_r6_03_parent_terminal_and_third_block_boundary",
        "acceptance_refs": ["A04", "A05"],
        "summary": (
            "Unsettled parent terminal stays staged only; third proven block "
            "halts compute and evaluates only clean pre-stop independent "
            "outputs."
        ),
        "expected": {
            "primary_delivery_axis": "partial",
            "primary_formal_missing": ["report"],
            "primary_complete": False,
            "pending_can_download": False,
        },
        "delivery_view": project_owner_wire(
            make_base_view(
                "run-r5r6-03-third-block",
                original_run_status="failed",
                execution_status="failed",
                formal_groups=(make_group("g-s3-clean", (clean_tbl,)),),
                historical_service="failed",
                goal_met=False,
                reusable=False,
                late_delivery_eligible=False,
            )
        ),
        "companions": {
            "parent_terminal_pending_staged": project_owner_wire(
                make_unready_view(
                    "run-r5r6-03-pending",
                    original_run_status="running",
                    execution_status="running",
                    candidates=(
                        CandidateEntry(
                            candidate_id="cand-s3-staged",
                            item="table",
                            source_execution_id="exec-1",
                            status="staged_pending_terminal",
                        ),
                    ),
                    late_delivery_eligible=False,
                )
            ),
        },
    }


def _scenario_04_late_evidence_selection_lock() -> dict[str, Any]:
    src_a_files = (
        make_file(
            "f-s4-a-tbl",
            "table.tsv",
            "table",
            group_id="g-s4-src-a",
            source_execution_id="exec-a",
            effective_at=R5_R6_DEADLINE - 40,
        ),
        make_file(
            "f-s4-a-fig",
            "figure.png",
            "figure",
            group_id="g-s4-src-a",
            source_execution_id="exec-a",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE - 40,
        ),
    )
    src_b_supp_files = (
        make_file(
            "f-s4-b-tbl",
            "table.tsv",
            "table",
            "supplemental",
            group_id="g-s4-src-b-supp",
            source_execution_id="exec-b",
            source_attempt_seq=2,
            content_digest=R5_R6_DIGEST_C,
            effective_at=R5_R6_DEADLINE + 80,
            delivered_late=True,
        ),
        make_file(
            "f-s4-b-fig",
            "figure.png",
            "figure",
            "supplemental",
            group_id="g-s4-src-b-supp",
            source_execution_id="exec-b",
            source_attempt_seq=2,
            content_digest=_DIGEST_D,
            effective_at=R5_R6_DEADLINE + 80,
            delivered_late=True,
        ),
        make_file(
            "f-s4-b-rep",
            "report.md",
            "report",
            "supplemental",
            group_id="g-s4-src-b-supp",
            source_execution_id="exec-b",
            source_attempt_seq=2,
            content_digest=R5_R6_DIGEST_A,
            effective_at=R5_R6_DEADLINE + 80,
            delivered_late=True,
        ),
    )
    src_b_prelock_files = (
        make_file(
            "f-s4-b-pre-tbl",
            "table.tsv",
            "table",
            group_id="g-s4-src-b-formal",
            source_execution_id="exec-b",
            source_attempt_seq=2,
            content_digest=R5_R6_DIGEST_C,
            effective_at=R5_R6_DEADLINE - 10,
        ),
        make_file(
            "f-s4-b-pre-fig",
            "figure.png",
            "figure",
            group_id="g-s4-src-b-formal",
            source_execution_id="exec-b",
            source_attempt_seq=2,
            content_digest=_DIGEST_D,
            effective_at=R5_R6_DEADLINE - 10,
        ),
        make_file(
            "f-s4-b-pre-rep",
            "report.md",
            "report",
            group_id="g-s4-src-b-formal",
            source_execution_id="exec-b",
            source_attempt_seq=2,
            content_digest=R5_R6_DIGEST_A,
            effective_at=R5_R6_DEADLINE - 10,
        ),
    )
    return {
        "id": "r5_r6_04_late_evidence_selection_lock",
        "acceptance_refs": ["A07", "A11"],
        "summary": (
            "Before selection lock, late-verified source B rising from 1/3 to "
            "3/3 wins formal selection; after lock, locked 2/3 source A is "
            "never replaced and source B remains a separate supplement."
        ),
        "expected": {
            "primary_formal_missing": ["report"],
            "primary_delivery_axis": "late_supplemented",
            "primary_complete": False,
            "pre_lock_complete": True,
        },
        "delivery_view": project_owner_wire(
            make_base_view(
                "run-r5r6-04-postlock",
                original_run_status="failed",
                execution_status="failed",
                required_items=frozenset({"table", "figure", "report"}),
                formal_groups=(
                    make_group(
                        "g-s4-src-a",
                        src_a_files,
                        source_execution_id="exec-a",
                        effective_at=R5_R6_DEADLINE - 40,
                    ),
                ),
                supplemental_groups=(
                    make_group(
                        "g-s4-src-b-supp",
                        src_b_supp_files,
                        "supplemental",
                        source_execution_id="exec-b",
                        source_attempt_seq=2,
                        effective_at=R5_R6_DEADLINE + 80,
                        delivered_late=True,
                        linked_late=True,
                        compatibility_note="post_lock_supplemental_only",
                    ),
                ),
                historical_service="failed",
                goal_met=False,
                reusable=False,
            )
        ),
        "companions": {
            "pre_lock_source_b_wins": project_owner_wire(
                make_base_view(
                    "run-r5r6-04-prelock",
                    required_items=frozenset({"table", "figure", "report"}),
                    formal_groups=(
                        make_group(
                            "g-s4-src-b-formal",
                            src_b_prelock_files,
                            source_execution_id="exec-b",
                            source_attempt_seq=2,
                            effective_at=R5_R6_DEADLINE - 10,
                        ),
                    ),
                    web_effective_at=R5_R6_DEADLINE - 10,
                )
            ),
        },
    }


def _scenario_05_same_source_revision_and_transfer() -> dict[str, Any]:
    rev2_files = (
        make_file(
            "f-s5-tbl",
            "table.tsv",
            "table",
            group_id="g-s5-rev2",
            effective_at=R5_R6_DEADLINE + 45,
            delivered_late=True,
        ),
        make_file(
            "f-s5-fig",
            "figure.png",
            "figure",
            group_id="g-s5-rev2",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE + 45,
            delivered_late=True,
        ),
        make_file(
            "f-s5-rep",
            "report.md",
            "report",
            group_id="g-s5-rev2",
            content_digest=R5_R6_DIGEST_C,
            effective_at=R5_R6_DEADLINE + 45,
            delivered_late=True,
        ),
    )
    return {
        "id": "r5_r6_05_same_source_late_evidence_and_transfer_atomicity",
        "acceptance_refs": ["A11"],
        "summary": (
            "Same-source late evidence emits a complete new group revision; "
            "if a bound figure fails transfer, the sibling table is never "
            "released alone or spliced across revisions."
        ),
        "expected": {
            "primary_group_revision": 2,
            "primary_complete": True,
            "transfer_failed_formal_files": 0,
            "transfer_failed_can_download": False,
        },
        "delivery_view": project_owner_wire(
            make_base_view(
                "run-r5r6-05-rev2",
                required_items=frozenset({"table", "figure", "report"}),
                formal_groups=(
                    make_group(
                        "g-s5-rev2",
                        rev2_files,
                        group_revision=2,
                        effective_at=R5_R6_DEADLINE + 45,
                        delivered_late=True,
                    ),
                ),
                single_run_report_revision=2,
                web_effective_at=R5_R6_DEADLINE + 45,
            )
        ),
        "companions": {
            "group_transfer_failed_atomic": project_owner_wire(
                make_base_view(
                    "run-r5r6-05-transfer-fail",
                    original_run_status="failed",
                    execution_status="failed",
                    required_items=frozenset({"table", "figure"}),
                    formal_groups=(),
                    candidates=(
                        CandidateEntry(
                            candidate_id="cand-s5-tbl",
                            item="table",
                            source_execution_id="exec-1",
                            status="held_atomic_group_transfer_failed",
                        ),
                    ),
                    bot_ready=False,
                    web_effective_at=None,
                    web_owner_readable=False,
                    historical_service="failed",
                    goal_met=False,
                    reusable=False,
                )
            ),
        },
    }


def _scenario_06_multi_failure_formal_vs_supplemental() -> dict[str, Any]:
    formal_files = (
        make_file(
            "f-s6-tbl",
            "table.tsv",
            "table",
            group_id="g-s6-formal",
            effective_at=R5_R6_DEADLINE - 50,
        ),
        make_file(
            "f-s6-fig",
            "figure.png",
            "figure",
            group_id="g-s6-formal",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE - 50,
        ),
    )
    supp_report = make_file(
        "f-s6-rep",
        "report.md",
        "report",
        "supplemental",
        group_id="g-s6-supp",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=R5_R6_DIGEST_C,
        effective_at=R5_R6_DEADLINE + 150,
        delivered_late=True,
    )
    return {
        "id": "r5_r6_06_multi_failure_formal_vs_supplemental_invariance",
        "acceptance_refs": ["A11", "A12"],
        "summary": (
            "Across repeated child failures, formal 2/3 table+figure stays "
            "separate from late supplemental report regardless of arrival "
            "order or duplicates."
        ),
        "expected": {
            "primary_formal_files": 2,
            "primary_formal_missing": ["report"],
            "primary_supplements": 1,
            "primary_complete": False,
            "primary_delivery_axis": "late_supplemented",
        },
        "delivery_view": project_owner_wire(
            make_base_view(
                "run-r5r6-06-invariance",
                original_run_status="failed",
                execution_status="failed",
                required_items=frozenset({"table", "figure", "report"}),
                formal_groups=(
                    make_group(
                        "g-s6-formal",
                        formal_files,
                        effective_at=R5_R6_DEADLINE - 50,
                    ),
                ),
                supplemental_groups=(
                    make_group(
                        "g-s6-supp",
                        (supp_report,),
                        "supplemental",
                        source_execution_id="exec-2",
                        source_attempt_seq=2,
                        effective_at=R5_R6_DEADLINE + 150,
                        delivered_late=True,
                        linked_late=True,
                        compatibility_note="independent_execution_unverified",
                    ),
                ),
                historical_service="failed",
                goal_met=False,
                reusable=False,
            )
        ),
        "companions": {},
    }


def build_r5_r6_cross_cases_pack() -> dict[str, Any]:
    """Build all 11 deterministic R5 x R6 cross-scenario wire fixtures."""
    scenarios = [
        _scenario_01_late_receipt_vs_first_late(),
        _scenario_02_budget_and_stop_races(),
        _scenario_03_parent_terminal_and_third_block(),
        _scenario_04_late_evidence_selection_lock(),
        _scenario_05_same_source_revision_and_transfer(),
        _scenario_06_multi_failure_formal_vs_supplemental(),
        *build_tail_scenarios(),
    ]
    return {
        "contract_name": DELIVERY_CONTRACT_NAME,
        "contract_version": DELIVERY_CONTRACT_VERSION,
        "suite": "r5_r6_cross_cases",
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }

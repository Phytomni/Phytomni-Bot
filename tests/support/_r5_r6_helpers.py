# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared RunView and GroupProvenance helpers for R5 x R6 contract fixtures."""

from __future__ import annotations

from typing import Any, Literal

from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CONTRACT_VERSION,
    Actor,
    FileEntry,
    GroupProvenance,
    ReproductionDiff,
    RunView,
    build_consumer_negotiation,
    project,
)

__all__ = [
    "R5_R6_DEADLINE",
    "R5_R6_DIGEST_A",
    "R5_R6_DIGEST_B",
    "R5_R6_DIGEST_C",
    "R5_R6_DIGEST_D",
    "bot_ready_run_view",
    "make_base_view",
    "make_file",
    "make_group",
    "make_unready_view",
    "project_owner_wire",
]

R5_R6_DEADLINE = 1_766_538_000
R5_R6_DIGEST_A = "a" * 64
R5_R6_DIGEST_B = "b" * 64
R5_R6_DIGEST_C = "c" * 64
R5_R6_DIGEST_D = "d" * 64
_Category = Literal["formal", "supplemental"]


def _owner_v2() -> Actor:
    return Actor(
        actor_id="owner-1",
        role="owner",
        surface="polling",
        consumer=build_consumer_negotiation(
            "web-v2", DELIVERY_CONTRACT_VERSION, confirmed=True
        ),
    )


def make_file(
    file_id: str,
    name: str,
    item: str,
    category: _Category = "formal",
    **overrides: Any,
) -> FileEntry:
    """Build a deterministic FileEntry fixture with optional overrides."""
    base = FileEntry(
        file_id=file_id,
        name=name,
        item=item,
        category=category,
        group_id="g-f",
        source_execution_id="exec-1",
        source_attempt_seq=1,
        content_digest=R5_R6_DIGEST_A,
        effective_at=R5_R6_DEADLINE - 20,
        delivered_late=False,
    )
    return base._replace(**overrides)


def make_group(
    group_id: str,
    files: tuple[FileEntry, ...],
    category: _Category = "formal",
    **overrides: Any,
) -> GroupProvenance:
    """Build a deterministic GroupProvenance fixture with overrides."""
    base = GroupProvenance(
        group_id=group_id,
        category=category,
        source_execution_id="exec-1",
        source_attempt_seq=1,
        group_revision=1,
        effective_at=R5_R6_DEADLINE - 20,
        delivered_late=False,
        linked_late=False,
        files=files,
        compatibility_note="verified",
    )
    return base._replace(**overrides)


def project_owner_wire(view: RunView) -> dict[str, Any]:
    """Project a RunView for a confirmed owner v2 consumer."""
    return project(view, _owner_v2()).to_wire_dict()


def make_base_view(run_id: str, **overrides: Any) -> RunView:
    """Build a baseline complete owner RunView for contract fixtures."""
    base = RunView(
        run_id=run_id,
        owner_id="owner-1",
        original_run_status="succeeded",
        execution_status="completed",
        required_items=frozenset({"table", "report"}),
        parent_deadline_utc=R5_R6_DEADLINE,
        bot_ready=True,
        web_effective_at=R5_R6_DEADLINE - 20,
        web_owner_readable=True,
        web_delivery_closed=False,
        historical_service="success",
        goal_met=True,
        reusable=True,
        reproduction_diff=ReproductionDiff(
            promised_items=frozenset({"code"}),
            provided_items=frozenset({"code"}),
        ),
    )
    return base._replace(**overrides)


def make_unready_view(run_id: str, **overrides: Any) -> RunView:
    """Build a non-ready, non-readable RunView for pending/failed cases."""
    return make_base_view(
        run_id,
        formal_groups=(),
        bot_ready=False,
        web_effective_at=None,
        web_owner_readable=False,
        historical_service="unknown",
        goal_met=False,
        reusable=False,
        **overrides,
    )


def bot_ready_run_view(run_id: str, **overrides: Any) -> RunView:
    """Build a Bot-ready run awaiting Web owner readback confirmation."""
    files = (
        make_file("f-tbl", "table.tsv", "table"),
        make_file(
            "f-rep",
            "report.md",
            "report",
            content_digest=R5_R6_DIGEST_B,
            effective_at=R5_R6_DEADLINE - 15,
        ),
    )
    formal = make_group(
        "g-f",
        files,
        effective_at=R5_R6_DEADLINE - 15,
        compatibility_note="unverified",
    )
    return make_base_view(
        run_id,
        owner_id="u1",
        formal_groups=(formal,),
        supplemental_groups=(),
        web_effective_at=None,
        web_owner_readable=False,
        **overrides,
    )

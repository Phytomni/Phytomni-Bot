# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Default versioned stage/node/role catalogs for the four C5 agents."""

from __future__ import annotations

from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, Rows, freeze_row

from . import recording as rec
from .recording import fail

__all__ = [
    "DEFAULT_PROFILE_WF_VERSIONS",
    "DEFAULT_WF_PROFILES",
    "DEFAULT_WF_VERSIONS",
    "WORKFLOW_FAMILIES",
    "default_stage_catalog",
]

WORKFLOW_FAMILIES: Final[tuple[str, ...]] = (
    "chat",
    "knowledge",
    "data",
    "review",
)
DEFAULT_WF_VERSIONS: Final[dict[str, str]] = {
    "chat": "wf-chat-direct-v1",
    "knowledge": "wf-knowledge-hybrid-v1",
    "data": "wf-data-rewrite-v1",
    "review": "wf-review-deep-v1",
}
DEFAULT_WF_PROFILES: Final[dict[str, str]] = {
    "chat": "chat-direct-v1",
    "knowledge": "knowledge-hybrid-v1",
    "data": "data-rewrite-v1",
    "review": "review-deep-v1",
}
DEFAULT_PROFILE_WF_VERSIONS: Final[dict[str, str]] = {
    "chat-direct-v1": "wf-chat-direct-v1",
    "knowledge-hybrid-v1": "wf-knowledge-hybrid-v1",
    "review-deep-v1": "wf-review-deep-v1",
}

_MW: Final[tuple[str, ...]] = ("model", "workflow")
# (stage_key, order, node, role, kind, dims, gran, reentry, opt, coupled)
_FAMILY_STAGE_SPECS: Final[dict[str, tuple[tuple[Any, ...], ...]]] = {
    "chat": (
        (
            "prepare",
            0,
            "prepare_context_node",
            "context_preparer",
            "deterministic",
            (),
            "single",
            False,
            False,
            (),
        ),
        (
            "generate",
            1,
            "generate_node",
            "generator",
            "model_stage",
            _MW,
            "single",
            False,
            False,
            (),
        ),
        (
            "follow_up",
            2,
            "follow_up_node",
            "follow_up_generator",
            "model_stage",
            _MW,
            "single",
            True,
            True,
            (),
        ),
    ),
    "knowledge": (
        (
            "prepare",
            0,
            "process_files_node",
            "context_preparer",
            "deterministic",
            (),
            "single",
            False,
            False,
            (),
        ),
        (
            "retrieve",
            1,
            "retrieve_node",
            "retriever",
            "retrieval",
            (),
            "single",
            False,
            False,
            (),
        ),
        (
            "external_rerank",
            2,
            "retrieve_node",
            "reranker",
            "rerank",
            (),
            "single",
            False,
            True,
            ("external_rerank",),
        ),
        (
            "generate",
            3,
            "generate_prep_node",
            "generator",
            "model_stage",
            _MW,
            "single",
            False,
            False,
            (),
        ),
        (
            "follow_up",
            4,
            "follow_up_prep_node",
            "follow_up_generator",
            "model_stage",
            _MW,
            "single",
            True,
            True,
            (),
        ),
    ),
    "data": (
        (
            "prepare",
            0,
            "retrieve_prep_node",
            "context_preparer",
            "deterministic",
            (),
            "single",
            False,
            False,
            (),
        ),
        (
            "retrieve",
            1,
            "retrieve_post_node",
            "retriever",
            "retrieval",
            (),
            "single",
            False,
            True,
            (),
        ),
        (
            "external_rerank",
            2,
            "retrieve_post_node",
            "reranker",
            "rerank",
            (),
            "single",
            False,
            True,
            ("external_rerank",),
        ),
        (
            "rewrite",
            3,
            "rewrite_prep_node",
            "rewriter",
            "model_stage",
            _MW,
            "single",
            False,
            False,
            (),
        ),
        (
            "nl2sql",
            4,
            "search_node",
            "nl2sql_service",
            "external_service",
            (),
            "single",
            False,
            False,
            ("nl2sql_service",),
        ),
    ),
    "review": (
        (
            "prepare",
            0,
            "plan_query_prep_node",
            "context_preparer",
            "deterministic",
            (),
            "single",
            False,
            False,
            (),
        ),
        (
            "plan",
            1,
            "plan_query_post_node",
            "planner",
            "model_stage",
            _MW,
            "single",
            False,
            False,
            (),
        ),
        (
            "evidence",
            2,
            "retrieve_worker_node",
            "retriever",
            "retrieval",
            (),
            "per_unit",
            False,
            False,
            (),
        ),
        (
            "external_rerank",
            3,
            "retrieve_worker_node",
            "reranker",
            "rerank",
            (),
            "per_unit",
            False,
            True,
            ("external_rerank",),
        ),
        (
            "draft",
            4,
            "draft_worker_node",
            "drafter",
            "model_stage",
            _MW,
            "per_unit",
            False,
            False,
            (),
        ),
        (
            "critique",
            5,
            "review_results_worker_node",
            "critic",
            "model_stage",
            _MW,
            "per_unit",
            False,
            False,
            (),
        ),
        (
            "revise",
            6,
            "revised_worker_node",
            "reviser",
            "model_stage",
            _MW,
            "per_unit",
            False,
            False,
            (),
        ),
        (
            "revise",
            6,
            "revised_worker_node",
            "supplementary_retriever",
            "retrieval",
            (),
            "per_unit",
            False,
            True,
            (),
        ),
        (
            "revise",
            6,
            "revised_worker_node",
            "citation_auditor",
            "model_stage",
            _MW,
            "per_unit",
            False,
            True,
            (),
        ),
        (
            "summary",
            7,
            "summary_post_node",
            "synthesizer",
            "model_stage",
            _MW,
            "single",
            True,
            False,
            (),
        ),
        (
            "summary",
            7,
            "summary_post_node",
            "claim_verifier",
            "model_stage",
            _MW,
            "single",
            True,
            True,
            (),
        ),
        (
            "approve",
            8,
            "approval_node",
            "approver",
            "deterministic",
            (),
            "single",
            True,
            False,
            (),
        ),
        (
            "follow_up",
            9,
            "follow_up_post_node",
            "follow_up_generator",
            "model_stage",
            _MW,
            "single",
            True,
            True,
            (),
        ),
    ),
}


def _catalog_row(
    family: str, cat_ver: str, wf_ver: str, spec: tuple[Any, ...]
) -> Row:
    st_key, order, node, role, kind, dims, gran, reentry, opt, coupled = spec
    return freeze_row(
        {
            "catalog_version": cat_ver,
            "workflow_family": family,
            "workflow_profile": DEFAULT_WF_PROFILES[family],
            "workflow_version": wf_ver,
            "stage_key": st_key,
            "stage_order": order,
            "node_name": node,
            "role": role,
            "component_kind": kind,
            "swappable_dimensions": dims,
            "unit_granularity": gran,
            "supports_reentry": reentry,
            "optional_branch": opt,
            "coupled_external_services": coupled,
            "required_for_whole_chain": bool(dims) and not opt,
        }
    )


def default_stage_catalog(
    workflow_family: str | None = None,
    *,
    catalog_version: str = "cat-v1",
    workflow_version: str | None = None,
) -> Rows:
    """Return canonical versioned logical stage/node/role catalog rows."""
    cat_ver = rec.require_token(catalog_version, "id", "catalog_version")
    if workflow_family is None:
        if workflow_version is not None:
            fail("invalid_value", "workflow_version")
        families: tuple[str, ...] = WORKFLOW_FAMILIES
    else:
        if workflow_family not in WORKFLOW_FAMILIES:
            fail("unknown_workflow_family", "workflow_family")
        families = (workflow_family,)
    wf_override = (
        None
        if workflow_version is None
        else rec.require_token(workflow_version, "id", "workflow_version")
    )
    rows: list[Row] = []
    for fam in families:
        wf_ver = wf_override or DEFAULT_WF_VERSIONS[fam]
        for spec in _FAMILY_STAGE_SPECS[fam]:
            rows.append(_catalog_row(fam, cat_ver, wf_ver, spec))
    return tuple(rows)

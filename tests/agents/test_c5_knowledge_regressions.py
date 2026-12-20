# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial regressions for C5 Knowledge evidence boundaries and reranks."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from httpx import TimeoutException
from langgraph.errors import NodeCancelledError
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.knowledge._c5_evidence import (
    record_knowledge_retrieve_stage,
)
from mcp_server_phytomni.agents.knowledge.agent import KnowledgeAgent
from mcp_server_phytomni.agents.knowledge.css_retrieval import (
    resolve_css_retrieve_options,
)
from mcp_server_phytomni.agents.knowledge.retrieval import (
    rerank_frozen_candidates,
    retrieve,
)
from mcp_server_phytomni.agents.knowledge.state import KnowledgeState
from mcp_server_phytomni.agents.shared.profiles import (
    current_controlled_evidence,
    current_controlled_hook,
    current_private_external_rerank_policy,
)
from mcp_server_phytomni.contracts.bot_run_config import freeze_row
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    cell_scope,
    classify_rerank,
    compute_documents_digest,
    resolve_evidence,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from tests.support.c5_cases import SECRET_PROMPT_CANARY, make_budget_policy
from tests.support.c5_knowledge_fakes import (
    KnowledgeArmSpec,
    KnowledgeRerankScript,
    build_knowledge_context,
    configure_knowledge_env,
    css_cache_key_digest,
    default_knowledge_docs,
    default_knowledge_question,
    invoke_knowledge,
    isolated_knowledge_caches,
    knowledge_config_for_test,
    observer_rerank_attempts,
    open_knowledge_runtime,
)

pytestmark = pytest.mark.agent

_DOC_BODY_CANARY = "DOC_BODY_CANARY_49271"


def _stages_by_key(snap: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    """Return recorded stage dicts matching ``stage_key`` in order."""
    return [
        dict(st)
        for st in snap.get("stages", ())
        if isinstance(st, Mapping) and st.get("stage_key") == key
    ]


def _retrieval_attempts(obs: CellObserver) -> list[Mapping[str, Any]]:
    """Return recorded CSS search attempts from ``obs``."""
    return [
        att
        for att in obs.snapshot()["attempts"]
        if att.get("call_category") == "retrieval"
    ]


@pytest.fixture(autouse=True)
def _isolated_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    citation_db_path: Path,
) -> Iterator[None]:
    """Isolate CSS/Chat caches and clear agent registry around every test."""
    del citation_db_path
    clear_agent_registry()
    with isolated_knowledge_caches(tmp_path, monkeypatch, "c5_know_reg"):
        yield
    clear_agent_registry()


async def _run_relay_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: KnowledgeArmSpec,
    script: KnowledgeRerankScript,
    *,
    extra_kb_ids: list[str] | None = None,
) -> CellObserver:
    """Run one relay KnowledgeAgent search under ``cell_scope``."""
    kb_ids = ",".join(["kb-alpha", *(extra_kb_ids or ())])
    configure_knowledge_env(
        monkeypatch, tmp_path, relay_mode=True, kb_ids=kb_ids
    )
    ctx, cell = build_knowledge_context(spec)
    obs = CellObserver()
    async with open_knowledge_runtime(with_relay=True, script=script):
        with cell_scope(ctx, cell=cell, observer=obs):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test(
                    kb_id="kb-alpha", extra_kb_ids=extra_kb_ids
                )
            )
            await agent.arun("b1 relay probe", is_generate=False)
    return obs


async def test_b1_relay_never_forges_disabled_and_detects_violations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: Relay unverified stays unknown; upstream violation & multi-KB."""
    for internal_pol in (False, True):
        obs = await _run_relay_search(
            tmp_path,
            monkeypatch,
            {
                "experiment_id": f"exp:b1-echo-{internal_pol}",
                "internal_rerank_policy": internal_pol,
                "external_rerank_policy": "off",
                "bypass_cache": True,
            },
            KnowledgeRerankScript(echo_internal_rerank=False),
        )
        cls = classify_rerank(freeze_row(_retrieval_attempts(obs)[0]))
        assert cls["internal_rerank"]["effective"] == "unknown"
        assert cls["internal_rerank"]["raw_status"] == "unknown"
        assert "internal_rerank_unverified" in cls["missing_evidence_reasons"]

    for label, extra in (("single", None), ("multi", ["kb-beta"])):
        obs_v = await _run_relay_search(
            tmp_path,
            monkeypatch,
            {
                "experiment_id": f"exp:b1-viol-{label}",
                "internal_rerank_policy": False,
                "external_rerank_policy": "off",
                "bypass_cache": True,
            },
            KnowledgeRerankScript(override_internal_applied=True),
            extra_kb_ids=extra,
        )
        cls_v = classify_rerank(freeze_row(_retrieval_attempts(obs_v)[-1]))
        assert cls_v["internal_rerank"]["effective"] == "enabled"
        assert "internal_rerank_policy_mismatch" in (
            cls_v["policy_deviation_codes"]
        )

    obs_m = await _run_relay_search(
        tmp_path,
        monkeypatch,
        {
            "experiment_id": "exp:b1-conflict",
            "internal_rerank_policy": True,
            "external_rerank_policy": "off",
            "bypass_cache": True,
        },
        KnowledgeRerankScript(
            override_internal_applied={"kb-alpha": True, "kb-beta": False}
        ),
        extra_kb_ids=["kb-beta"],
    )
    assert _retrieval_attempts(obs_m)[-1]["internal_rerank_observed"] == (
        "unknown"
    )


async def test_b1_m4_relay_auto_degraded_and_on_unmet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M4: Relay auto-degraded and on-unmet (with & without fail-closed)."""
    obs_deg = await _run_relay_search(
        tmp_path,
        monkeypatch,
        {
            "experiment_id": "exp:relay-auto-deg",
            "external_rerank_policy": "auto",
            "bypass_cache": True,
        },
        KnowledgeRerankScript(rerank_status=503),
    )
    deg_cls = classify_rerank(
        freeze_row(observer_rerank_attempts(obs_deg)[-1])
    )
    assert deg_cls["external_rerank"]["raw_status"] == "degraded_off"
    assert deg_cls["external_rerank"]["effective"] == "disabled"
    assert deg_cls["external_explicit_off"] is False

    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=True)
    ctx_unmet, cell_unmet = build_knowledge_context(
        {
            "experiment_id": "exp:relay-on-unmet",
            "external_rerank_policy": "on",
            "bypass_cache": True,
            "hard_constraints": {"require_external_rerank_satisfied": True},
        }
    )
    async with open_knowledge_runtime(
        with_relay=True, script=KnowledgeRerankScript(rerank_status=503)
    ):
        with cell_scope(ctx_unmet, cell=cell_unmet):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            )
            with pytest.raises(ExperimentError) as exc:
                await agent.arun("relay on unmet", is_generate=False)
    assert exc.value.code == "unsatisfiable_constraint"


def _long_big_content_docs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return two big_content + subtitle docs without a ``content`` key."""
    return (
        {
            "chunk_id": "c-1",
            "doc_id": "d-1",
            "title": "Doc One",
            "subtitle": "Sub One",
            "big_content": f"First body {_DOC_BODY_CANARY} " + ("x" * 120),
            "score": 0.9,
        },
        {
            "chunk_id": "c-2",
            "doc_id": "d-2",
            "title": "Doc Two",
            "subtitle": "Sub Two",
            "big_content": "Second body " + ("y" * 200),
            "score": 0.8,
        },
    )


async def _assert_fixed_truncation_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    long_docs: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    """Verify fixed_final enforces tight max_context_chars and records True."""
    resolved_trunc = resolve_evidence(
        freeze_row({"evidence_mode": "fixed_final"}),
        freeze_row(
            {
                "documents": long_docs,
                "truncation_boundary": {
                    "max_context_chars": 210,
                    "top_n": 2,
                    "doc_count": 2,
                    "truncated": False,
                },
            }
        ),
    )
    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx_tr, cell_tr = build_knowledge_context(
        {
            "experiment_id": "exp:b2-trunc",
            "evidence_mode": "fixed_evidence",
            "external_rerank_policy": "off",
        }
    )
    obs_tr = CellObserver()
    async with open_knowledge_runtime(with_relay=False) as (transport, _):
        with cell_scope(
            ctx_tr, cell=cell_tr, observer=obs_tr, evidence=resolved_trunc
        ):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            )
            out = await agent.arun(
                default_knowledge_question(), is_generate=False
            )
    assert len(transport.search_requests) == 0
    assert isinstance(out, list) and len(out) == 1
    ret_stage = _stages_by_key(obs_tr.snapshot(), "retrieve")[-1]
    assert ret_stage["truncation_boundary"]["truncated"] is True
    assert ret_stage["truncation_boundary"]["doc_count"] == 1
    assert ret_stage["final_evidence_snapshot_identical"] is False
    assert ret_stage["evidence_digest"] == compute_documents_digest(
        out, truncation_boundary=ret_stage["truncation_boundary"]
    )
    assert ret_stage["evidence_digest"] != resolved_trunc["evidence_digest"]
    assert "fixed_evidence_runtime_truncated" in (
        ret_stage["non_attributable_reasons"]
    )

    # Upstream truncated=True with ample budget keeps truncated & identical.
    resolved_prior = resolve_evidence(
        freeze_row({"evidence_mode": "fixed_final"}),
        freeze_row(
            {
                "documents": long_docs,
                "truncation_boundary": {
                    "max_context_chars": 8000,
                    "top_n": 2,
                    "doc_count": 2,
                    "truncated": True,
                },
            }
        ),
    )
    obs_prior = CellObserver()
    async with open_knowledge_runtime(with_relay=False):
        with cell_scope(
            ctx_tr, cell=cell_tr, observer=obs_prior, evidence=resolved_prior
        ):
            out_prior = await KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            ).arun(default_knowledge_question(), is_generate=False)
    assert isinstance(out_prior, list) and len(out_prior) == 2
    st_prior = _stages_by_key(obs_prior.snapshot(), "retrieve")[-1]
    assert st_prior["truncation_boundary"]["truncated"] is True
    assert st_prior["final_evidence_snapshot_identical"] is True
    assert st_prior["evidence_digest"] == resolved_prior["evidence_digest"]
    assert st_prior["non_attributable_reasons"] == ()


async def test_b2_m3_fixed_evidence_scope_truncation_and_frozen_rerank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2 & M3: missing evidence fails closed; real truncation; big_content."""
    ctx_miss, cell_miss = build_knowledge_context(
        {
            "experiment_id": "exp:b2-miss",
            "evidence_mode": "fixed_evidence",
        }
    )
    with (
        pytest.raises(ExperimentError) as exc_miss,
        cell_scope(ctx_miss, cell=cell_miss),
    ):
        pass
    assert exc_miss.value.code == "missing_evidence"

    long_docs = _long_big_content_docs()
    await _assert_fixed_truncation_case(tmp_path, monkeypatch, long_docs)

    cand_res = resolve_evidence(
        freeze_row({"evidence_mode": "frozen_candidates"}),
        freeze_row({"candidates": long_docs}),
    )
    ctx_fc, cell_fc = build_knowledge_context(
        {
            "experiment_id": "exp:b2-big-content",
            "evidence_mode": "fixed_evidence",
            "external_rerank_policy": "on",
            "bypass_cache": True,
        }
    )
    obs_fc = CellObserver()
    async with open_knowledge_runtime(
        with_relay=False,
        script=KnowledgeRerankScript(rerank_scores=(0.2, 0.95)),
    ):
        with cell_scope(
            ctx_fc, cell=cell_fc, observer=obs_fc, evidence=cand_res
        ):
            out_fc = await KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            ).arun(default_knowledge_question(), is_generate=False)
    assert isinstance(out_fc, list)
    assert [d["chunk_id"] for d in out_fc] == ["c-2", "c-1"]
    assert _stages_by_key(obs_fc.snapshot(), "retrieve")[-1][
        "post_rerank_evidence_digest"
    ] == compute_documents_digest(out_fc)

    snap_json = json.dumps(obs_fc.snapshot(), default=str)
    assert SECRET_PROMPT_CANARY not in snap_json
    assert _DOC_BODY_CANARY not in snap_json
    assert SECRET_PROMPT_CANARY not in str(exc_miss.value)

    async with open_knowledge_runtime(
        with_relay=False, script=KnowledgeRerankScript(rerank_status=503)
    ):
        res_partial = await rerank_frozen_candidates(
            "threshold fallback",
            list(default_knowledge_docs()),
            config=knowledge_config_for_test(),
            external_rerank_policy="on",
            score_threshold=99.0,
        )
    assert res_partial["outcome"] == "partial"
    assert len(res_partial["failures"]) == 1
    assert len(res_partial["doc_list"]) == 2


async def test_b4_observed_retrieve_stage_and_corpus_comparability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B4: no back-inference on retrieve stage; corpus comparability active."""
    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx_blk, cell_blk = build_knowledge_context(
        {
            "experiment_id": "exp:b4-corpus-block",
            "evidence_mode": "matched_retrieval_autonomous",
            "hard_constraints": {"require_corpus_comparability": True},
        }
    )
    with (
        pytest.raises(ExperimentError) as exc_blk,
        cell_scope(ctx_blk, cell=cell_blk),
    ):
        pass
    assert exc_blk.value.code == "unsatisfiable_constraint"

    unverified_ev = resolve_evidence(
        freeze_row({"evidence_mode": "matched_retrieval_autonomous"}),
        freeze_row({}),
    )
    assert unverified_ev["corpus_comparable"] is False
    with (
        pytest.raises(ExperimentError) as exc_unv,
        cell_scope(ctx_blk, cell=cell_blk, evidence=unverified_ev),
    ):
        pass
    assert exc_unv.value.code == "unsatisfiable_constraint"

    verified_ev = resolve_evidence(
        freeze_row(
            {
                "evidence_mode": "matched_retrieval_autonomous",
                "corpus_window": {"start": "2020-01", "end": "2026-12"},
                "corpus_version": "css-v2026.12",
                "access_rules": "role:general",
                "tool_permissions": ["knowledge_search"],
                "network_access": "none",
                "budget_policy": make_budget_policy(turn_tool_cap=4),
            }
        ),
        freeze_row({}),
    )
    assert verified_ev["corpus_comparable"] is True
    obs_ok = CellObserver()
    async with open_knowledge_runtime(with_relay=False):
        with cell_scope(
            ctx_blk, cell=cell_blk, observer=obs_ok, evidence=verified_ev
        ):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            )
            await agent.arun("corpus verified query", is_generate=False)

    ctx_obs, cell_obs = build_knowledge_context(
        {
            "experiment_id": "exp:b4-stage-obs",
            "query_type": "vector",
            "internal_rerank_policy": False,
        }
    )
    obs_st = CellObserver()
    with cell_scope(ctx_obs, cell=cell_obs, observer=obs_st):
        record_knowledge_retrieve_stage(
            validated_response={
                "doc_list": [],
                "total": 0,
                "outcome": "no_match",
            },
            live_searches=0,
            max_context_chars=2048,
            observed_query_types=(),
            cache_hit=False,
        )
        record_knowledge_retrieve_stage(
            validated_response={
                "doc_list": [],
                "total": 0,
                "outcome": "no_match",
            },
            live_searches=1,
            max_context_chars=2048,
            observed_query_types=("keyword",),
            cache_hit=False,
        )
    stages = _stages_by_key(obs_st.snapshot(), "retrieve")
    assert stages[0]["retrieval_mode"] == "none"
    assert stages[0]["internal_rerank_policy"] == "unknown"
    assert stages[1]["retrieval_mode"] == "lexical"
    assert stages[1]["internal_rerank_policy"] == "unknown"


async def test_m1_failure_and_cancellation_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: multi-KB search failure and cancellation record attempts & stage."""
    configure_knowledge_env(
        monkeypatch, tmp_path, relay_mode=False, kb_ids="kb-alpha,kb-beta"
    )
    ctx_f, cell_f = build_knowledge_context(
        {
            "experiment_id": "exp:m1-multi-fail",
            "external_rerank_policy": "off",
            "bypass_cache": True,
        }
    )
    obs_f = CellObserver()
    script_f = KnowledgeRerankScript(
        search_faults={"kb-beta": TimeoutException("css timed out")}
    )
    async with open_knowledge_runtime(with_relay=False, script=script_f):
        with cell_scope(ctx_f, cell=cell_f, observer=obs_f):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test(
                    kb_id="kb-alpha", extra_kb_ids=["kb-beta"]
                )
            )
            with pytest.raises(McpError):
                await agent.arun("m1 multi kb failure", is_generate=False)
    atts = _retrieval_attempts(obs_f)
    assert [a["kb_id"] for a in atts] == ["kb-alpha", "kb-beta"]
    assert [a["outcome"] for a in atts] == ["succeeded", "failed"]
    assert atts[1]["error_code"] == "timeout"
    ret_f = _stages_by_key(obs_f.snapshot(), "retrieve")[-1]
    assert ret_f["stage_status"] == "failed"
    assert ret_f["error_code"] is not None

    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=True)
    ctx_c, cell_c = build_knowledge_context(
        {
            "experiment_id": "exp:m1-cancel",
            "external_rerank_policy": "off",
            "bypass_cache": True,
        }
    )
    obs_c = CellObserver()
    script_c = KnowledgeRerankScript(
        search_faults={"kb-alpha": asyncio.CancelledError()}
    )
    async with open_knowledge_runtime(with_relay=True, script=script_c):
        with cell_scope(ctx_c, cell=cell_c, observer=obs_c):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            )
            with pytest.raises((asyncio.CancelledError, NodeCancelledError)):
                await agent.arun("m1 cancel", is_generate=False)
    c_atts = _retrieval_attempts(obs_c)
    assert len(c_atts) == 1
    assert c_atts[0]["outcome"] == "cancelled"
    assert c_atts[0]["error_code"] == "cancelled"
    ret_c = _stages_by_key(obs_c.snapshot(), "retrieve")[-1]
    assert ret_c["stage_status"] == "cancelled"
    assert ret_c["error_code"] == "cancelled"


async def test_m2_follow_up_stage_role_isolation_single_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: controlled with_follow_up=True binds follow_up role cleanly."""
    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx, cell = build_knowledge_context(
        {
            "experiment_id": "exp:m2-single-stage",
            "with_follow_up": True,
            "external_rerank_policy": "off",
            "bypass_cache": True,
            "intervention_scope": "single_stage",
            "stage_key": "generate",
            "bound_model": "model-intervene-gen",
            "baseline_bound_model": "model-base-followup",
        }
    )
    obs = CellObserver()
    async with open_knowledge_runtime(with_relay=False) as (_, llm_calls):
        with cell_scope(ctx, cell=cell, observer=obs):
            await invoke_knowledge(
                default_knowledge_question(),
                str(tmp_path / "tasks-m2.db"),
            )
    snap = obs.snapshot()
    assert len(_stages_by_key(snap, "retrieve")) == 1
    assert len(_stages_by_key(snap, "prepare")) == 1
    assert len(_stages_by_key(snap, "generate")) == 1
    assert len(_stages_by_key(snap, "follow_up")) == 1
    assert len(llm_calls) == 2
    assert llm_calls[0]["model"] == "model-intervene-gen"
    assert llm_calls[1]["model"] == "model-base-followup"


async def test_m4_nested_scope_restoration_and_baseline_cache_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M4: nested scopes restore across normal/error/cancel; baseline cache."""
    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx_a, cell_a = build_knowledge_context(
        {
            "experiment_id": "exp:m4-a",
            "external_rerank_policy": "off",
            "query_type": "keyword",
        }
    )
    ctx_b, cell_b = build_knowledge_context(
        {
            "experiment_id": "exp:m4-b",
            "external_rerank_policy": "on",
            "query_type": "vector",
        }
    )
    ctx_base, cell_base = build_knowledge_context(
        {
            "experiment_id": "exp:m4-base",
            "execution_mode": "product_baseline",
            "external_rerank_policy": "off",
        }
    )
    cfg = knowledge_config_for_test()
    hash_out = css_cache_key_digest(
        "same-baseline-q", resolve_css_retrieve_options(cfg)
    )

    with cell_scope(ctx_a, cell=cell_a):
        assert current_private_external_rerank_policy() == "off"
        with cell_scope(ctx_base, cell=cell_base):
            assert current_private_external_rerank_policy() is None
            assert current_controlled_evidence() is None
            hash_in_base = css_cache_key_digest(
                "same-baseline-q", resolve_css_retrieve_options(cfg)
            )
            assert hash_in_base == hash_out
        assert current_private_external_rerank_policy() == "off"

        with pytest.raises(RuntimeError), cell_scope(ctx_b, cell=cell_b):
            assert current_private_external_rerank_policy() == "on"
            raise RuntimeError("boom")
        assert current_private_external_rerank_policy() == "off"

        with (
            pytest.raises(asyncio.CancelledError),
            cell_scope(ctx_b, cell=cell_b),
        ):
            assert current_private_external_rerank_policy() == "on"
            raise asyncio.CancelledError()
        assert current_private_external_rerank_policy() == "off"

    assert current_controlled_hook() is None
    assert current_controlled_evidence() is None
    assert current_private_external_rerank_policy() is None


async def test_r2_3_autonomous_fallback_rerank_obs_and_frozen_empty_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-3 & MINOR 4: autonomous fallback records real docs; empty crop."""
    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx, cell = build_knowledge_context(
        {
            "experiment_id": "exp:r2-3-fallback",
            "external_rerank_policy": "on",
            "bypass_cache": True,
        }
    )
    obs = CellObserver()
    async with open_knowledge_runtime(
        with_relay=False, script=KnowledgeRerankScript(rerank_status=503)
    ):
        with cell_scope(ctx, cell=cell, observer=obs):
            res = await retrieve(
                "autonomous fallback query",
                config=knowledge_config_for_test(),
                score_threshold=99.0,
            )
    assert res["outcome"] == "partial"
    assert len(res["doc_list"]) == 2
    ext_att = observer_rerank_attempts(obs)[-1]
    expected_order = tuple(str(d["chunk_id"]) for d in res["doc_list"])
    assert ext_att["output_doc_order"] == expected_order
    assert ext_att["output_digest"] == compute_documents_digest(
        res["doc_list"]
    )

    # MINOR 4: frozen_candidates cropped empty by tight max_context_chars ->
    # retrieval_outcome is 'no_match' and truncation_boundary records top_n.
    cand_crop = resolve_evidence(
        freeze_row({"evidence_mode": "frozen_candidates"}),
        freeze_row(
            {
                "candidates": default_knowledge_docs(),
                "truncation_boundary": {
                    "max_context_chars": 10,
                    "top_n": 2,
                    "doc_count": 2,
                    "truncated": False,
                },
            }
        ),
    )
    ctx_c, cell_c = build_knowledge_context(
        {
            "experiment_id": "exp:r2-m4-crop",
            "evidence_mode": "fixed_evidence",
            "external_rerank_policy": "off",
            "top_n": 2,
        }
    )
    obs_c = CellObserver()
    async with open_knowledge_runtime(with_relay=False):
        with cell_scope(
            ctx_c, cell=cell_c, observer=obs_c, evidence=cand_crop
        ):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test()
            )
            state_out = await agent.retrieve_node(
                cast(
                    KnowledgeState,
                    {
                        "user_query": "crop empty",
                        "obs_file_list": [],
                        "is_generate": False,
                    },
                )
            )
    assert state_out["retrieved_docs"] == []
    assert state_out["retrieval_outcome"] == "no_match"
    st_crop = _stages_by_key(obs_c.snapshot(), "retrieve")[-1]
    assert st_crop["truncation_boundary"]["top_n"] == 2
    assert st_crop["truncation_boundary"]["truncated"] is True

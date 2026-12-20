# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 Knowledge evidence boundary and two-layer rerank observation tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
from httpx import TimeoutException

from mcp_server_phytomni.agents.knowledge.agent import (
    KnowledgeAgent,
    multi_retrieve_generate,
)
from mcp_server_phytomni.agents.knowledge.css_retrieval import (
    _make_cache_key,
    resolve_css_retrieve_options,
)
from mcp_server_phytomni.agents.knowledge.retrieval_options import (
    build_css_retrieve_options,
)
from mcp_server_phytomni.agents.shared.profiles import (
    current_controlled_evidence,
    current_private_external_rerank_policy,
)
from mcp_server_phytomni.config.defaults import KnowledgeConfig
from mcp_server_phytomni.config.overrides import (
    RETRIEVAL_CONFIG_FIELD_MAP,
    copy_config_with_overrides,
)
from mcp_server_phytomni.contracts.bot_run_config import (
    RerankStateV1,
    Row,
    freeze_row,
)
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    cell_scope,
    classify_rerank,
    compute_documents_digest,
    resolve_evidence,
)
from mcp_server_phytomni.mcp.handlers import handle_knowledge_agent
from mcp_server_phytomni.mcp.result_formatting import ToolResultEnvelope
from mcp_server_phytomni.mcp.schemas import (
    KnowledgeAgent as KnowledgeAgentSchema,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from tests.support.c5_cases import make_budget_policy
from tests.support.c5_knowledge_fakes import (
    KnowledgeRerankScript,
    MatrixCaseSpec,
    RerankLayerSummary,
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


@pytest.fixture(autouse=True)
def _isolated_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    citation_db_path: Path,
) -> Iterator[None]:
    """Isolate CSS/Chat caches and clear agent registry around every test."""
    del citation_db_path
    clear_agent_registry()
    with isolated_knowledge_caches(tmp_path, monkeypatch, "c5_know"):
        yield
    clear_agent_registry()


async def _run_matrix_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: MatrixCaseSpec,
) -> tuple[Row, Any, int, int]:
    """Execute one controlled Knowledge cell and return observed facts."""
    configure_knowledge_env(
        monkeypatch,
        tmp_path,
        relay_mode=spec.relay_mode,
        rerank_url=spec.rerank_url,
    )
    tag = f"{spec.relay_mode}-{spec.internal_policy}-{spec.external_policy}"
    context, cell = build_knowledge_context(
        {
            "experiment_id": f"exp:mat-{tag}",
            "internal_rerank_policy": spec.internal_policy,
            "external_rerank_policy": spec.external_policy,
            "with_follow_up": False,
            "bypass_cache": True,
            "hard_constraints": spec.hard_constraints,
        }
    )
    observer = CellObserver()
    async with open_knowledge_runtime(
        script=spec.script, with_relay=spec.relay_mode
    ) as (transport, _llm_calls):
        with cell_scope(context, cell=cell, observer=observer):
            env = await invoke_knowledge(
                default_knowledge_question(),
                str(tmp_path / f"tasks-{tag}.db"),
            )
    return (
        observer.snapshot(),
        env,
        len(transport.search_requests),
        len(transport.rerank_requests),
    )


def _by_category(snap: Row, category: str) -> list[Row]:
    return [a for a in snap["attempts"] if a.get("call_category") == category]


async def _verify_full_rerank_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> RerankLayerSummary:
    """Verify direct and relay across all 4 internal x external switches."""
    ext_policies: tuple[Literal["off", "on"], ...] = ("off", "on")
    last_off_calls = -1
    for relay_mode in (False, True):
        for int_pol in (False, True):
            for ext_pol in ext_policies:
                snap, env, searches, ext_calls = await _run_matrix_case(
                    tmp_path,
                    monkeypatch,
                    MatrixCaseSpec(relay_mode, int_pol, ext_pol),
                )
                assert isinstance(env, ToolResultEnvelope)
                assert searches == 1
                cls_int = classify_rerank(_by_category(snap, "retrieval")[0])
                cls_ext = classify_rerank(
                    _by_category(snap, "external_rerank")[0]
                )
                exp_int = (
                    ("enabled", "applied")
                    if int_pol
                    else (
                        "disabled",
                        "explicit_off",
                    )
                )
                assert (
                    cls_int["internal_rerank"]["effective"],
                    cls_int["internal_rerank"]["raw_status"],
                ) == exp_int
                if ext_pol == "off":
                    assert ext_calls == 0
                    last_off_calls = ext_calls
                    assert (
                        cls_ext["external_rerank"]["effective"] == "disabled"
                    )
                    assert cls_ext["external_explicit_off"] is True
                else:
                    assert ext_calls == 1
                    assert cls_ext["external_rerank"]["effective"] == "enabled"
                    assert cls_ext["external_explicit_off"] is False
    return RerankLayerSummary(external_calls=last_off_calls)


async def _run_fixed_final_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> RerankLayerSummary:
    """Verify fixed final evidence injects cleanly with zero live searches."""
    docs = default_knowledge_docs()
    trunc = {
        "max_context_chars": 8000,
        "top_n": 2,
        "score_threshold": None,
        "doc_count": 2,
        "truncated": False,
    }
    expected_dig = compute_documents_digest(
        docs, evidence_version="ev-v1", truncation_boundary=trunc
    )
    resolved = resolve_evidence(
        freeze_row(
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "fixed_final",
                "evidence_version": "ev-v1",
                "expected_evidence_digest": expected_dig,
                "expected_truncation_boundary": trunc,
            }
        ),
        freeze_row(
            {
                "documents": docs,
                "truncation_boundary": trunc,
                "live_searches": 0,
            }
        ),
    )
    assert resolved["allow_live_retrieval"] is False
    assert resolved["final_evidence_snapshot_identical"] is True
    assert resolved["retrieval_mode"] == "fixed"
    assert resolved["evidence_digest"] == expected_dig

    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx, cell = build_knowledge_context(
        {
            "experiment_id": "exp:fixed-final",
            "evidence_mode": "fixed_evidence",
            "external_rerank_policy": "on",
        }
    )
    obs = CellObserver()
    async with open_knowledge_runtime(with_relay=False) as (transport, _):
        with cell_scope(ctx, cell=cell, observer=obs, evidence=resolved):
            env = await invoke_knowledge(
                default_knowledge_question(),
                str(tmp_path / "tasks-fixed.db"),
            )
    assert isinstance(env, ToolResultEnvelope)
    stages = [
        s for s in obs.snapshot()["stages"] if s["stage_key"] == "retrieve"
    ]
    assert len(stages) == 1
    assert stages[0]["live_searches"] == 0
    assert stages[0]["retrieval_mode"] == "fixed"
    assert stages[0]["final_evidence_snapshot_identical"] is True
    return RerankLayerSummary(
        live_searches=len(transport.search_requests),
        external_calls=len(transport.rerank_requests),
    )


async def _run_degraded_and_unmet_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> RerankLayerSummary:
    """Verify auto degradation and requested 'on' unmet fail-closed paths."""
    deg_snap, _, _, deg_calls = await _run_matrix_case(
        tmp_path,
        monkeypatch,
        MatrixCaseSpec(
            relay_mode=False,
            internal_policy=True,
            external_policy="auto",
            script=KnowledgeRerankScript(
                rerank_error=TimeoutException("rerank timeout")
            ),
        ),
    )
    assert deg_calls == 1
    deg_cls = classify_rerank(_by_category(deg_snap, "external_rerank")[0])
    assert deg_cls["external_rerank"]["raw_status"] == "degraded_off"
    assert deg_cls["external_rerank"]["degraded_reason"] is not None
    assert (
        "external_rerank_degraded_off" in deg_cls["non_attributable_reasons"]
    )
    assert "not_explicit_off" in deg_cls["non_attributable_reasons"]
    assert any(
        ev.get("event_type") == "rerank_degraded" for ev in deg_snap["events"]
    )

    unmet_snap, _, _, unmet_calls = await _run_matrix_case(
        tmp_path,
        monkeypatch,
        MatrixCaseSpec(
            relay_mode=False,
            internal_policy=True,
            external_policy="on",
            rerank_url="",
        ),
    )
    assert unmet_calls == 0
    unmet_cls = classify_rerank(_by_category(unmet_snap, "external_rerank")[0])
    assert unmet_cls["external_rerank"]["raw_status"] == "unmet_unavailable"
    assert unmet_cls["external_rerank"]["effective"] == "disabled"
    assert not unmet_cls["external_explicit_off"]
    assert (
        "external_rerank_policy_unmet" in unmet_cls["policy_deviation_codes"]
    )

    with pytest.raises(ExperimentError) as exc_unmet:
        await _run_matrix_case(
            tmp_path,
            monkeypatch,
            MatrixCaseSpec(
                relay_mode=False,
                internal_policy=True,
                external_policy="on",
                rerank_url="",
                hard_constraints={"require_external_rerank_satisfied": True},
            ),
        )
    assert exc_unmet.value.code == "unsatisfiable_constraint"
    return RerankLayerSummary(
        effective=deg_cls["external_rerank"]["effective"],
        explicit_off=bool(deg_cls["external_explicit_off"]),
    )


async def _run_empty_and_unknown_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[RerankLayerSummary, RerankLayerSummary]:
    """Verify skipped_empty and unverified internal rerank observations."""
    empty_snap, _, _, empty_calls = await _run_matrix_case(
        tmp_path,
        monkeypatch,
        MatrixCaseSpec(
            relay_mode=False,
            internal_policy=True,
            external_policy="on",
            script=KnowledgeRerankScript(hits=()),
        ),
    )
    assert empty_calls == 0
    empty_cls = classify_rerank(_by_category(empty_snap, "external_rerank")[0])
    assert empty_cls["external_rerank"]["raw_status"] == "skipped_empty"
    assert empty_cls["external_rerank"]["effective"] == "unknown"
    assert not empty_cls["external_explicit_off"]

    unk_snap, _, _, _ = await _run_matrix_case(
        tmp_path,
        monkeypatch,
        MatrixCaseSpec(
            relay_mode=False,
            internal_policy=True,
            external_policy="off",
            script=KnowledgeRerankScript(echo_internal_rerank=False),
        ),
    )
    unk_cls = classify_rerank(_by_category(unk_snap, "retrieval")[0])
    assert unk_cls["internal_rerank"]["raw_status"] == "unknown"
    assert "internal_rerank_unverified" in unk_cls["missing_evidence_reasons"]
    assert "internal_rerank_unverified" in unk_cls["non_attributable_reasons"]

    unk_off_snap, _, _, _ = await _run_matrix_case(
        tmp_path,
        monkeypatch,
        MatrixCaseSpec(
            relay_mode=False,
            internal_policy=False,
            external_policy="off",
            script=KnowledgeRerankScript(echo_internal_rerank=False),
        ),
    )
    unk_off_cls = classify_rerank(_by_category(unk_off_snap, "retrieval")[0])
    assert unk_off_cls["internal_rerank"]["effective"] == "unknown"
    return (
        RerankLayerSummary(skipped=bool(empty_cls["external_skipped"])),
        RerankLayerSummary(internal=unk_cls["internal_rerank"]["effective"]),
    )


async def test_two_rerank_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify two rerank layers, degradation, empty/unknown, and boundaries."""
    off = await _verify_full_rerank_matrix(tmp_path, monkeypatch)
    fixed = await _run_fixed_final_case(tmp_path, monkeypatch)
    degraded = await _run_degraded_and_unmet_cases(tmp_path, monkeypatch)
    empty, unknown = await _run_empty_and_unknown_cases(tmp_path, monkeypatch)

    assert fixed.live_searches == 0 and off.external_calls == 0
    assert degraded.effective == "disabled" and not degraded.explicit_off
    assert empty.skipped and unknown.internal == "unknown"


def _assert_fixed_evidence_rejections(
    docs: tuple[dict[str, Any], ...], cand_dig: str
) -> None:
    """Verify tampered order, truncation mismatch, and invalid claims fail."""
    with pytest.raises(ExperimentError) as exc_order:
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "fixed_evidence",
                    "evidence_boundary": "fixed_final",
                    "evidence_version": "cand-v1",
                    "expected_evidence_digest": cand_dig,
                }
            ),
            freeze_row({"documents": tuple(reversed(docs))}),
        )
    assert exc_order.value.code == "evidence_digest_mismatch"

    with pytest.raises(ExperimentError) as exc_trunc:
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "fixed_evidence",
                    "evidence_boundary": "fixed_final",
                    "expected_truncation_boundary": {
                        "max_context_chars": 4000,
                        "top_n": 2,
                        "score_threshold": None,
                        "doc_count": 2,
                        "truncated": False,
                    },
                }
            ),
            freeze_row(
                {
                    "documents": docs,
                    "truncation_boundary": {
                        "max_context_chars": 8000,
                        "top_n": 2,
                        "score_threshold": None,
                        "doc_count": 2,
                        "truncated": False,
                    },
                }
            ),
        )
    assert exc_trunc.value.code == "truncation_boundary_mismatch"

    with pytest.raises(ExperimentError) as exc_claim:
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "fixed_evidence",
                    "evidence_boundary": "frozen_candidates",
                    "claim_final_snapshot_identical": True,
                }
            ),
            freeze_row({"candidates": docs}),
        )
    assert exc_claim.value.code == "invalid_evidence_claim"


async def test_frozen_candidates_and_autonomous_evidence_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify frozen pre-rerank candidates and matched autonomous retrieval."""
    docs = default_knowledge_docs()
    cand_dig = compute_documents_digest(docs, evidence_version="cand-v1")
    _assert_fixed_evidence_rejections(docs, cand_dig)

    resolved_cand = resolve_evidence(
        freeze_row(
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "frozen_candidates",
                "evidence_version": "cand-v1",
                "expected_candidates_digest": cand_dig,
            }
        ),
        freeze_row({"candidates": docs}),
    )
    assert resolved_cand["pre_rerank_candidates_fixed"] is True
    assert resolved_cand["final_evidence_fixed"] is False
    assert resolved_cand["final_evidence_snapshot_identical"] is False
    assert resolved_cand["allow_live_retrieval"] is False
    assert resolved_cand["allow_external_rerank"] is True
    assert resolved_cand["evidence_digest"] is None
    assert resolved_cand["candidates_digest"] == cand_dig

    for relay_mode in (False, True):
        configure_knowledge_env(monkeypatch, tmp_path, relay_mode=relay_mode)
        ctx_c, cell_c = build_knowledge_context(
            {
                "experiment_id": f"exp:frozen-cand-{relay_mode}",
                "evidence_mode": "fixed_evidence",
                "external_rerank_policy": "on",
            }
        )
        obs_c = CellObserver()
        async with open_knowledge_runtime(
            script=KnowledgeRerankScript(rerank_scores=(0.99, 0.11)),
            with_relay=relay_mode,
        ) as (tr_c, _):
            with cell_scope(
                ctx_c, cell=cell_c, observer=obs_c, evidence=resolved_cand
            ):
                await invoke_knowledge(
                    default_knowledge_question(),
                    str(tmp_path / f"tasks-cand-{relay_mode}.db"),
                )
        assert len(tr_c.search_requests) == 0
        assert len(tr_c.rerank_requests) == 1
        st = [
            s
            for s in obs_c.snapshot()["stages"]
            if s["stage_key"] == "retrieve"
        ][0]
        assert st["live_searches"] == 0
        assert st["pre_rerank_candidates_fixed"] is True
        assert st["final_evidence_snapshot_identical"] is False
        assert st["doc_order"] == ("chk-alpha", "chk-beta")

    auto_ok = resolve_evidence(
        freeze_row(
            {
                "evidence_mode": "matched_retrieval_autonomous",
                "corpus_window": "2026-12-01..2026-12-19",
                "corpus_version": "css-idx-2026.12",
                "access_rules": {"role": "general", "kb_ids": ["kb-alpha"]},
                "tool_permissions": ["css_search", "css_rerank"],
                "network_access": "allowlisted",
                "budget_policy": make_budget_policy(),
            }
        ),
        freeze_row({"query_type": "keyword", "live_searches": 1}),
    )
    assert auto_ok["corpus_comparable"] is True
    assert auto_ok["evidence_access_digest"] is not None
    assert auto_ok["evidence_digest"] is None
    assert auto_ok["require_identical_hits"] is False
    assert auto_ok["retrieval_mode"] == "lexical"

    auto_missing = resolve_evidence(
        freeze_row({"evidence_mode": "matched_retrieval_autonomous"}),
        freeze_row({"query_type": "vector", "live_searches": 1}),
    )
    assert auto_missing["corpus_comparable"] is False
    assert auto_missing["evidence_access_digest"] is None
    assert (
        "corpus_window_unverified" in auto_missing["missing_evidence_reasons"]
    )
    assert (
        "corpus_comparability_unverified"
        in auto_missing["non_attributable_reasons"]
    )
    assert auto_missing["retrieval_mode"] == "semantic"


def _policy_cache_key(
    policy: Literal["auto", "on", "off"], *, relay_mode: bool
) -> object:
    """Compute a CSS cache key under a single private external policy."""
    ctx, cell = build_knowledge_context(
        {
            "experiment_id": f"exp:handler-{policy}-{relay_mode}",
            "internal_rerank_policy": True,
            "external_rerank_policy": policy,
        }
    )
    with cell_scope(ctx, cell=cell):
        opts = resolve_css_retrieve_options(knowledge_config_for_test())
        assert opts.behavior.external_rerank_policy == policy
        return _make_cache_key(
            "same-query",
            opts,
            is_relay=relay_mode,
            resolved_kb_ids=("kb-alpha",),
        )


async def _assert_handler_off_for_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, relay_mode: bool
) -> None:
    """Verify handler-entry external='off' across direct or relay transport."""
    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=relay_mode)
    ctx_off, cell_off = build_knowledge_context(
        {
            "experiment_id": f"exp:handler-off-{relay_mode}",
            "internal_rerank_policy": True,
            "external_rerank_policy": "off",
            "with_follow_up": False,
        }
    )
    obs_off = CellObserver()
    async with open_knowledge_runtime(with_relay=relay_mode) as (
        transport,
        llm_calls,
    ):
        with cell_scope(ctx_off, cell=cell_off, observer=obs_off):
            assert current_private_external_rerank_policy() == "off"
            assert current_controlled_evidence() is not None
            opts_off = build_css_retrieve_options(
                config=knowledge_config_for_test()
            )
            assert opts_off.behavior.external_rerank_policy == "off"
            key_off = _make_cache_key(
                "same-query",
                opts_off,
                is_relay=relay_mode,
                resolved_kb_ids=("kb-alpha",),
            )
            env = await invoke_knowledge(
                "Handler off enveloped query",
                str(tmp_path / f"tasks-hoff-{relay_mode}.db"),
            )
            raw = await handle_knowledge_agent(
                KnowledgeAgentSchema(
                    user_query="Handler off direct query",
                    obs_file_list=[],
                )
            )
    assert isinstance(env, ToolResultEnvelope)
    assert isinstance(raw, dict)
    assert len(transport.rerank_requests) == 0
    assert len(transport.relay_rerank_requests) == 0
    assert len(transport.search_requests) == 2
    assert len(llm_calls) == 2
    if relay_mode:
        assert all(
            req.get("external_rerank_policy") == "off"
            for req in transport.relay_search_requests
        )
    assert key_off != _policy_cache_key("on", relay_mode=relay_mode)


async def test_external_off_from_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Private cell external_rerank_policy='off' reaches direct & relay."""
    assert "external_rerank_policy" not in RETRIEVAL_CONFIG_FIELD_MAP
    assert "css_external_rerank_policy" not in RETRIEVAL_CONFIG_FIELD_MAP
    copied = copy_config_with_overrides(
        KnowledgeConfig(),
        {"external_rerank_policy": "off", "css_rerank_enable": False},
        RETRIEVAL_CONFIG_FIELD_MAP,
    )
    assert copied.CSS_RERANK_ENABLE is False
    assert not hasattr(copied, "CSS_EXTERNAL_RERANK_POLICY")

    for relay_mode in (False, True):
        await _assert_handler_off_for_mode(
            tmp_path, monkeypatch, relay_mode=relay_mode
        )

    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    async with open_knowledge_runtime(with_relay=False) as (tr_ext, _):
        await invoke_knowledge(
            "Ordinary smuggled arg query",
            str(tmp_path / "tasks-smuggle-arg.db"),
            extra_args={"external_rerank_policy": "off"},
        )
        assert len(tr_ext.rerank_requests) == 1

        with pytest.raises(TypeError, match="server-owned"):
            await invoke_knowledge(
                "Ordinary smuggled state query",
                str(tmp_path / "tasks-smuggle-state.db"),
                private_agent_state={"external_rerank_policy": "off"},
            )

        ctx_on2, cell_on2 = build_knowledge_context(
            {
                "experiment_id": "exp:no-downgrade",
                "external_rerank_policy": "on",
                "bypass_cache": True,
            }
        )
        with cell_scope(ctx_on2, cell=cell_on2):
            await invoke_knowledge(
                "Controlled cannot downgrade",
                str(tmp_path / "tasks-no-downgrade.db"),
                extra_args={"external_rerank_policy": "off"},
            )
            await multi_retrieve_generate(
                "Direct wrapper cannot downgrade",
                css_url="https://css.upstream.test",
                css_username="css-user",
                css_general_kb_id="kb-alpha",
                css_rerank_url="https://rerank.upstream.test",
                external_rerank_policy="off",
                is_generate=False,
            )
        assert len(tr_ext.rerank_requests) == 3


async def test_multi_kb_per_call_observations_and_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-KB and sequential searches record per-call facts intact."""
    configure_knowledge_env(
        monkeypatch,
        tmp_path,
        relay_mode=False,
        kb_ids="kb-alpha,kb-beta",
    )
    ctx, cell = build_knowledge_context(
        {
            "experiment_id": "exp:multi-kb",
            "query_type": "keyword",
            "internal_rerank_policy": True,
            "external_rerank_policy": "off",
            "bypass_cache": True,
        }
    )
    obs = CellObserver()
    async with open_knowledge_runtime(with_relay=False):
        with cell_scope(ctx, cell=cell, observer=obs):
            agent = KnowledgeAgent(
                knowledge_config=knowledge_config_for_test(
                    kb_id="kb-alpha",
                    extra_kb_ids=["kb-beta"],
                )
            )
            await agent.arun("first query", is_generate=False)
            await agent.arun("second query", is_generate=False)

    snap = obs.snapshot()
    search_atts = _by_category(snap, "retrieval")
    rerank_atts = observer_rerank_attempts(obs)
    assert len(search_atts) == 4
    assert [a["kb_id"] for a in search_atts] == [
        "kb-alpha",
        "kb-beta",
        "kb-alpha",
        "kb-beta",
    ]
    assert all(a["retrieval_mode"] == "lexical" for a in search_atts)
    assert len(rerank_atts) == 2
    assert search_atts[0]["query_digest"] != search_atts[2]["query_digest"]

    chat_cls = classify_rerank(
        freeze_row({"evidence_mode": "none", "retrieval_occurred": False})
    )
    assert chat_cls["retrieval_mode"] == "none"
    assert chat_cls["internal_rerank"]["applicable"] is False
    assert chat_cls["external_rerank"]["applicable"] is False
    assert chat_cls["non_attributable_reasons"] == ()
    RerankStateV1.model_validate(dict(chat_cls["internal_rerank"]))
    RerankStateV1.model_validate(dict(chat_cls["external_rerank"]))


async def test_s9_counterexample_and_ordinary_cache_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S9 contradictions never report enabled; ordinary path & cache intact."""
    s9_cls = classify_rerank(
        freeze_row(
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": "unknown",
                "external_rerank_policy": "auto",
                "external_rerank_observed": "degraded_off",
                "claimed_external_effective": "enabled",
                "rerank_degraded_reason": "reranker_timeout",
                "external_rerank_calls": 1,
                "candidate_count": 2,
            }
        )
    )
    assert s9_cls["external_rerank"]["effective"] == "disabled"
    assert s9_cls["external_rerank"]["raw_status"] == "degraded_off"
    assert s9_cls["external_explicit_off"] is False
    assert "s9_degraded_marked_enabled" in s9_cls["policy_deviation_codes"]
    assert "external_rerank_degraded_off" in s9_cls["non_attributable_reasons"]
    assert "internal_rerank_unverified" in s9_cls["non_attributable_reasons"]
    RerankStateV1.model_validate(dict(s9_cls["internal_rerank"]))
    RerankStateV1.model_validate(dict(s9_cls["external_rerank"]))

    cfg = knowledge_config_for_test()
    opts = resolve_css_retrieve_options(cfg)
    assert opts.behavior.external_rerank_policy == "auto"
    hash_before = css_cache_key_digest("ordinary-invariance", opts)

    configure_knowledge_env(monkeypatch, tmp_path, relay_mode=False)
    ctx_b, cell_b = build_knowledge_context(
        {
            "experiment_id": "exp:baseline-check",
            "execution_mode": "product_baseline",
            "external_rerank_policy": "off",
        }
    )
    async with open_knowledge_runtime(with_relay=False) as (tr_ord, llm_ord):
        with cell_scope(ctx_b, cell=cell_b):
            assert current_private_external_rerank_policy() is None
            opts_base = resolve_css_retrieve_options(cfg)
            assert opts_base.behavior.external_rerank_policy == "auto"
            await invoke_knowledge(
                "Product baseline ordinary query",
                str(tmp_path / "tasks-baseline.db"),
            )
        env_ord = await invoke_knowledge(
            "Ordinary non-experiment query",
            str(tmp_path / "tasks-ordinary.db"),
        )
    assert isinstance(env_ord, ToolResultEnvelope)
    assert len(tr_ord.search_requests) == 2
    assert len(tr_ord.rerank_requests) == 2
    assert len(llm_ord) == 4

    hash_after = css_cache_key_digest("ordinary-invariance", opts)
    assert hash_before == hash_after

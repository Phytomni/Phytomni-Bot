# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for C3 primary-path isolation, binding, and guards."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from mcp_server_phytomni.agents.brief_gene.core import (
    BriefGeneAgent,
    initial_brief_gene_state,
)
from mcp_server_phytomni.agents.knowledge import agent as knowledge_agent
from mcp_server_phytomni.agents.knowledge.agent import KnowledgeAgent
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    ChannelMaterialHandle,
    ClarificationRequiredError,
    ContentFingerprint,
    HandleAccessPolicy,
    VerificationCache,
    VerificationRun,
    freeze_corpus,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as hooks,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    service as cv_service,
)
from mcp_server_phytomni.common.responses import message_content
from mcp_server_phytomni.config.defaults import (
    BriefGeneConfig,
    KnowledgeConfig,
)
from mcp_server_phytomni.config.settings import (
    SensitiveConfig,
    get_sensitive_config,
)
from mcp_server_phytomni.runtime.langgraph_runner import (
    build_runnable_config,
    stream_graph,
)
from tests.agents._c3_service_fixtures import (
    RecordingVerifier,
    make_answer,
    make_plan,
)
from tests.agents._network_escape import install_network_escape_guard

pytestmark = pytest.mark.agent

_EMPTY_BI: dict[str, Any] = {"message": "ok", "data": []}
_FOUND_ID_BI: dict[str, Any] = {
    "message": "ok",
    "data": [
        {"gene_id": "Os01g0177400", "species_code": "osa", "id_type": "rap"}
    ],
}
_SPECIES_BI: dict[str, Any] = {
    "message": "ok",
    "data": [
        {
            "species_code": "osa",
            "species_scientific_name": "Oryza sativa",
            "species_name_eng": "rice",
        }
    ],
}
_KNOW_TEXT = (
    "Rice has a diploid genome [1]. "
    "OsNAC1 overexpression increased grain yield by 28% (p < 0.01) [2]."
)
_INTRO = "Os01g0177400 encodes a chlorophyll binding protein on chromosome 1."
_QUANT = (
    "OsNAC1 overexpression lines showed 28% higher grain yield than "
    "wild-type plants (p < 0.01) [1]."
)


def _sensitive() -> SensitiveConfig:
    return get_sensitive_config().model_copy(
        update={
            "BASE_URL": "http://localhost:0/v1",
            "MODEL_ID": "offline-test-model",
        }
    )


def _lit_docs() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "doc-a",
            "chunk_id": "chk-a",
            "doc_version": "v1",
            "material_type": "paper",
            "source_channel": "retrieval",
            "title": "Rice Genome",
            "content": "Rice has a diploid genome.",
            "score": 0.9,
        },
        {
            "doc_id": "doc-b",
            "chunk_id": "chk-b",
            "doc_version": "v1",
            "material_type": "paper",
            "source_channel": "retrieval",
            "title": "OsNAC1 Yield",
            "content": (
                "OsNAC1 overexpression increased grain yield by 28% "
                "(p < 0.01)."
            ),
            "score": 0.85,
        },
    ]


def _claim_sig(run: VerificationRun) -> list[tuple[str, tuple[str, ...]]]:
    assert run.bundle is not None
    return sorted(
        (c.text, tuple(sorted(o.quote for o in c.occurrences)))
        for c in run.bundle.claim_inventory
    )


def test_content_hash_promotion_never_leaks_private_segments() -> None:
    """Private and public unversioned docs sharing content_hash stay split."""
    shared_bytes = b"shared full version payload bytes for hash promotion"
    digest = hashlib.sha256(shared_bytes).hexdigest()
    priv_doc: dict[str, Any] = {
        "doc_id": "doc-shared",
        "material_type": "paper",
        "source_channel": "retrieval",
        "acquisition_scope": "full_text",
        "restricted": True,
        "permission_scope": "private_lab",
        "full_version_bytes": shared_bytes,
        "segments": [{"locator": "priv-1", "text": "SECRET lab assay value."}],
    }
    pub_doc: dict[str, Any] = {
        "doc_id": "doc-shared",
        "material_type": "paper",
        "source_channel": "retrieval",
        "acquisition_scope": "full_text",
        "restricted": False,
        "permission_scope": "retrieval",
        "full_version_bytes": shared_bytes,
        "segments": [{"locator": "pub-1", "text": "PUBLIC overview text."}],
    }
    ctx = AccessContext(
        owner_id="owner-1",
        tenant_id="tenant-a",
        material_permissions=frozenset(),
    )
    access = hooks.DocumentMaterialAccess(
        [priv_doc, pub_doc], access_context=ctx
    )
    ans = make_answer("PUBLIC overview text.", agent="knowledge")
    corpus = freeze_corpus(ans, [priv_doc, pub_doc], access, access_scope=ctx)
    handles = tuple(h for rec in corpus.records for h in rec.channel_handles)
    assert len(handles) == 2
    by_perm = {h.permission_scope: h for h in handles}
    assert by_perm["private_lab"].locator_ids == ()
    assert by_perm["retrieval"].locator_ids == ("pub-1",)

    synthetic_pub = ChannelMaterialHandle(
        handle_id="hdl-unindexed-fallback",
        doc_id="doc-shared",
        version=digest,
        channel="retrieval",
        policy=HandleAccessPolicy(
            permission_scope="retrieval",
            restricted=False,
            acquisition_scope="full_text",
        ),
        fingerprint=ContentFingerprint(
            content_hash=digest, version_byte_length=len(shared_bytes)
        ),
    )
    segs = list(access.iter_segments(synthetic_pub))
    assert [(s.locator, s.text) for s in segs] == [
        ("pub-1", "PUBLIC overview text.")
    ]
    assert all("SECRET" not in s.text for s in segs)


@pytest.mark.parametrize("scope", ["tenant_a", "owner_1_docs"])
def test_custom_permission_scope_fails_closed_even_when_unrestricted(
    scope: str,
) -> None:
    """Custom permission scopes require explicit grant despite restricted=0."""
    doc: dict[str, Any] = {
        "doc_id": "doc-scoped",
        "doc_version": "v1",
        "material_type": "paper",
        "source_channel": "retrieval",
        "acquisition_scope": "excerpt",
        "restricted": False,
        "permission_scope": scope,
        "segments": [{"locator": "p1", "text": "Scoped document finding."}],
    }
    ans = make_answer("Scoped document finding.", agent="knowledge")

    for bad_ctx in (
        None,
        AccessContext(owner_id="o1", material_permissions=frozenset()),
        AccessContext(
            owner_id="o1", material_permissions=frozenset({"other_scope"})
        ),
    ):
        denied_access = hooks.DocumentMaterialAccess(
            [doc], access_context=bad_ctx
        )
        corp = freeze_corpus(ans, [doc], denied_access, access_scope=bad_ctx)
        assert corp.records[0].entry.acquisition_scope == "metadata_only"
        assert corp.records[0].channel_handles[0].locator_ids == ()

    good_ctx = AccessContext(
        owner_id="o1", material_permissions=frozenset({scope})
    )
    allowed_access = hooks.DocumentMaterialAccess(
        [doc], access_context=good_ctx
    )
    corp_ok = freeze_corpus(ans, [doc], allowed_access, access_scope=good_ctx)
    assert corp_ok.records[0].channel_handles[0].locator_ids == ("p1",)


@pytest.mark.parametrize(
    "scope", ["public", "retrieval", "database", "supplement"]
)
def test_default_public_scopes_remain_accessible(scope: str) -> None:
    """Explicit public/default scopes stay readable when unrestricted."""
    doc: dict[str, Any] = {
        "doc_id": "doc-pub",
        "doc_version": "v1",
        "material_type": "paper",
        "source_channel": "retrieval",
        "acquisition_scope": "excerpt",
        "restricted": False,
        "permission_scope": scope,
        "segments": [{"locator": "p1", "text": "Public text."}],
    }
    ans = make_answer("Public text.", agent="knowledge")
    access = hooks.DocumentMaterialAccess([doc])
    corp = freeze_corpus(ans, [doc], access)
    assert corp.records[0].channel_handles[0].locator_ids == ("p1",)


def test_positional_citation_fallback_skips_database_annotations() -> None:
    """Positional [n] fallback never auto-binds to database_annotation."""
    db_only: list[dict[str, Any]] = [
        {
            "doc_id": "db-ann-1",
            "material_type": "database_annotation",
            "source_channel": "database",
            "acquisition_scope": "excerpt",
            "content": "GO:0009522 photosystem I",
        }
    ]
    ans_db = make_answer("Gene acts in photosystem I [1].", agent="brief_gene")
    acc_db = hooks.DocumentMaterialAccess(db_only)
    corp_db = freeze_corpus(ans_db, db_only, acc_db)
    assert not corp_db.raw_citation_bindings
    assert not corp_db.citation_mappings

    mixed: list[dict[str, Any]] = [
        {
            "doc_id": "doc-lit-1",
            "doc_version": "v1",
            "material_type": "paper",
            "source_channel": "retrieval",
            "content": "Paper one evidence.",
        },
        *db_only,
    ]
    ans_mix = make_answer(
        "Claim one [1] and claim two [2].", agent="knowledge"
    )
    acc_mix = hooks.DocumentMaterialAccess(mixed)
    corp_mix = freeze_corpus(ans_mix, mixed, acc_mix)
    assert corp_mix.raw_citation_bindings == (("[1]", "doc-lit-1"),)

    ans_explicit = make_answer(
        "Explicit ref [1].",
        agent="brief_gene",
        raw_citation_map=(("[1]", "db-ann-1"),),
    )
    corp_exp = freeze_corpus(ans_explicit, mixed, acc_mix)
    assert corp_exp.raw_citation_bindings == (("[1]", "db-ann-1"),)


@pytest.mark.asyncio
async def test_positional_slots_preserved_around_database_annotations() -> (
    None
):
    """Database annotations hold their 1-based slots without shifting refs."""
    db_doc: dict[str, Any] = {
        "doc_id": "db-ann-1",
        "material_type": "database_annotation",
        "source_channel": "database",
        "acquisition_scope": "excerpt",
        "content": "GO:0009522 photosystem I",
    }
    lit_one: dict[str, Any] = {
        "doc_id": "doc-lit-1",
        "doc_version": "v1",
        "material_type": "paper",
        "source_channel": "retrieval",
        "content": "Paper one supports diploid genome.",
    }
    lit_two: dict[str, Any] = {
        "doc_id": "doc-lit-2",
        "doc_version": "v1",
        "material_type": "paper",
        "source_channel": "retrieval",
        "content": "Paper two reports yield comparison.",
    }
    leading_db = [db_doc, lit_one]
    ans_lead = make_answer("Note [1] and paper [2].", agent="knowledge")
    corp_lead = freeze_corpus(
        ans_lead, leading_db, hooks.DocumentMaterialAccess(leading_db)
    )
    assert corp_lead.raw_citation_bindings == (("[2]", "doc-lit-1"),)

    run = await hooks.run_primary_verification(
        hooks.PrimaryRunRequest(
            agent="knowledge",
            user_query="Check leading DB slot",
            answer_text="Note [1] and paper [2].",
            docs=leading_db,
            raw_citation_bindings=(),
        )
    )
    assert run.corpus is not None
    assert run.corpus.raw_citation_bindings == (("[2]", "doc-lit-1"),)

    interleaved = [lit_one, db_doc, lit_two]
    ans_mid = make_answer("One [1], DB [2], two [3].", agent="knowledge")
    corp_mid = freeze_corpus(
        ans_mid, interleaved, hooks.DocumentMaterialAccess(interleaved)
    )
    assert corp_mid.raw_citation_bindings == (
        ("[1]", "doc-lit-1"),
        ("[3]", "doc-lit-2"),
    )


@pytest.mark.asyncio
async def test_brief_gene_dirty_identifier_fails_before_bi_or_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit plan rejects dirty gene ID before BI, retrieve, or LLM."""
    install_network_escape_guard(monkeypatch, label="c3-dirty-id")
    calls: dict[str, list[str]] = {
        "bi": [],
        "homology": [],
        "retrieve": [],
        "llm": [],
        "verify": [],
    }
    orig_verify = cv_service.verify_primary_answer

    async def _bi(sql: str, **_kw: Any) -> dict[str, Any]:
        calls["bi"].append(sql)
        return _EMPTY_BI

    async def _hom(sql: str, **_kw: Any) -> dict[str, Any]:
        calls["homology"].append(sql)
        return _EMPTY_BI

    async def _ret(**_kw: Any) -> dict[str, Any]:
        calls["retrieve"].append("ret")
        return {
            "doc_list": [],
            "total": 0,
            "outcome": "no_match",
            "failures": [],
        }

    async def _llm(*_a: Any, **_kw: Any) -> dict[str, Any]:
        calls["llm"].append("llm")
        return {"choices": [{"message": {"content": "noop"}}]}

    async def _spy(*a: Any, **kw: Any) -> VerificationRun:
        calls["verify"].append("verify")
        return await orig_verify(*a, **kw)

    for target, replacement in (
        (
            "mcp_server_phytomni.agents.brief_gene.core.run_bi_api",
            AsyncMock(side_effect=_bi),
        ),
        (
            "mcp_server_phytomni.agents.brief_gene.homology.run_bi_api",
            AsyncMock(side_effect=_hom),
        ),
        (
            "mcp_server_phytomni.agents.brief_gene.analytical_sections."
            "phyto_chat",
            AsyncMock(side_effect=_llm),
        ),
        (
            "mcp_server_phytomni.agents.brief_gene.introduction.phyto_chat",
            AsyncMock(side_effect=_llm),
        ),
    ):
        monkeypatch.setattr(target, replacement)
    monkeypatch.setattr(knowledge_agent, "retrieve", _ret)
    monkeypatch.setattr(cv_service, "verify_primary_answer", _spy)

    bg = BriefGeneAgent(
        brief_config=BriefGeneConfig(),
        sensitive_config=_sensitive(),
    )
    ctx = hooks.PrimaryVerificationContext(
        plan=make_plan("brief_gene", "all"),
        verify_kwargs={"verifier": RecordingVerifier()},
    )
    with (
        hooks.primary_verification_scope(ctx),
        pytest.raises(ClarificationRequiredError) as exc_block,
    ):
        await bg.arun("Os01g0177400--verify")
    assert exc_block.value.reason_code == "invalid_brief_gene_identifier"

    with (
        hooks.primary_verification_scope(ctx),
        pytest.raises(ClarificationRequiredError) as exc_stream,
    ):
        async for _ in stream_graph(
            bg.app,
            initial_brief_gene_state("Os01g0177400--verify"),
            stream_mode=["values"],
            subgraphs=True,
            config=build_runnable_config("c3-dirty-stream"),
        ):
            pass
    assert exc_stream.value.reason_code == "invalid_brief_gene_identifier"
    assert all(not items for items in calls.values())


@pytest.mark.asyncio
async def test_followup_before_after_and_tenant_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow-up preserves text/binding; tenant_id isolates cache."""
    install_network_escape_guard(monkeypatch, label="c3-followup-tenant")
    docs = _lit_docs()
    verify_calls = 0
    orig_verify = cv_service.verify_primary_answer

    async def _spy(*a: Any, **kw: Any) -> VerificationRun:
        nonlocal verify_calls
        verify_calls += 1
        return await orig_verify(*a, **kw)

    async def _fake_retrieve(**_kw: Any) -> dict[str, Any]:
        return {
            "doc_list": [dict(d) for d in docs],
            "total": len(docs),
            "outcome": "complete",
            "failures": [],
        }

    async def _fake_chat(
        payload: Mapping[str, Any], *_a: Any, **_kw: Any
    ) -> dict[str, Any]:
        q = str(payload.get("user_query", "")).lower()
        is_fu = "follow-up" in q or "follow_up" in q
        body = '["Follow-up Q1?"]' if is_fu else _KNOW_TEXT
        return {"response": {"choices": [{"message": {"content": body}}]}}

    monkeypatch.setattr(cv_service, "verify_primary_answer", _spy)
    monkeypatch.setattr(knowledge_agent, "retrieve", _fake_retrieve)
    monkeypatch.setattr(
        chat_subgraph, "CHAT_APP", SimpleNamespace(ainvoke=_fake_chat)
    )
    monkeypatch.setattr(
        KnowledgeAgent,
        "_enrich_answer_dual_ids",
        AsyncMock(side_effect=lambda text: text),
    )

    agent = KnowledgeAgent(
        knowledge_config=KnowledgeConfig(), sensitive_config=_sensitive()
    )
    k_runs: list[tuple[dict[str, Any], VerificationRun]] = []
    for follow_up in (False, True):
        ctx = hooks.PrimaryVerificationContext(
            verify_kwargs={
                "verifier": RecordingVerifier(default_relation="supports")
            }
        )
        with hooks.primary_verification_scope(ctx):
            res = await agent.arun("Compare yield", is_follow_up=follow_up)
        k_runs.append((res, ctx.recorded_runs[0]))
    assert verify_calls == 2
    assert message_content(k_runs[0][0]) == message_content(k_runs[1][0])
    assert k_runs[0][1].answer is not None and k_runs[1][1].answer is not None
    assert (
        k_runs[0][1].answer.answer_sha256 == k_runs[1][1].answer.answer_sha256
    )
    assert _claim_sig(k_runs[0][1]) == _claim_sig(k_runs[1][1])
    assert k_runs[1][0]["choices"][0]["message"]["follow_up_questions"]

    _verify_brief_gene_followup_pair(monkeypatch)
    await _run_brief_gene_followup_and_tenant_checks(monkeypatch, agent)


def _verify_brief_gene_followup_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _bi(sql: str, **_kw: Any) -> dict[str, Any]:
        if "FROM id2multispecies" in sql:
            return _FOUND_ID_BI
        if "FROM species" in sql:
            return _SPECIES_BI
        return _EMPTY_BI

    async def _sec(user_query: str = "", **_kw: Any) -> dict[str, Any]:
        text = _QUANT if "func" in user_query.lower() else "OsCAB1 gene."
        return {"choices": [{"message": {"content": text}}]}

    for target, replacement in (
        (
            "mcp_server_phytomni.agents.brief_gene.core.run_bi_api",
            AsyncMock(side_effect=_bi),
        ),
        (
            "mcp_server_phytomni.agents.brief_gene.homology.run_bi_api",
            AsyncMock(return_value=_EMPTY_BI),
        ),
        (
            "mcp_server_phytomni.agents.brief_gene.analytical_sections."
            "phyto_chat",
            AsyncMock(side_effect=_sec),
        ),
        (
            "mcp_server_phytomni.agents.brief_gene.introduction.phyto_chat",
            AsyncMock(
                return_value={"choices": [{"message": {"content": _INTRO}}]}
            ),
        ),
    ):
        monkeypatch.setattr(target, replacement)


async def _run_brief_gene_followup_and_tenant_checks(
    monkeypatch: pytest.MonkeyPatch,
    k_agent: KnowledgeAgent,
) -> None:
    bg = BriefGeneAgent(
        brief_config=BriefGeneConfig(), sensitive_config=_sensitive()
    )
    bg_runs: list[tuple[dict[str, Any], VerificationRun]] = []
    for follow_up in (False, True):
        seed: Any = initial_brief_gene_state("Os01g0177400")
        seed["is_follow_up"] = follow_up
        ctx = hooks.PrimaryVerificationContext(
            verify_kwargs={
                "verifier": RecordingVerifier(default_relation="supports")
            }
        )
        with hooks.primary_verification_scope(ctx):
            res = await bg.app.ainvoke(
                seed, config=build_runnable_config(f"bg-fu-{follow_up}")
            )
        bg_runs.append((res, ctx.recorded_runs[0]))
    assert message_content(bg_runs[0][0]["final_response"]) == message_content(
        bg_runs[1][0]["final_response"]
    )
    assert (
        bg_runs[0][1].answer is not None and bg_runs[1][1].answer is not None
    )
    assert (
        bg_runs[0][1].answer.answer_sha256
        == bg_runs[1][1].answer.answer_sha256
    )
    assert _claim_sig(bg_runs[0][1]) == _claim_sig(bg_runs[1][1])
    assert not bg_runs[0][0].get("follow_up_questions")
    assert bg_runs[1][0].get("follow_up_questions")

    del monkeypatch
    cache = VerificationCache()
    calls: list[int] = []
    for tenant in ("tenant-a", "tenant-a", "tenant-b"):
        access_ctx = AccessContext(
            owner_id="owner-1",
            tenant_id=tenant,
            material_permissions=frozenset({"perm-public"}),
        )
        verifier = RecordingVerifier(default_relation="supports")
        plan = make_plan(
            "knowledge", "all", options=AdmissionOptions(access=access_ctx)
        )
        ctx = hooks.PrimaryVerificationContext(
            plan=plan,
            answer_id="ans-tenant-cache",
            verify_kwargs={
                "access_context": access_ctx,
                "cache": cache,
                "verifier": verifier,
            },
        )
        with hooks.primary_verification_scope(ctx):
            await k_agent.arun("Tenant cache check", is_follow_up=False)
        calls.append(verifier.calls)
    assert calls[0] > 0 and calls[1] == 0 and calls[2] > 0

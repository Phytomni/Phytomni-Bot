# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline tests for Knowledge and BriefGene primary C3 verification paths."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock

import pytest
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from mcp_server_phytomni.agents.brief_gene.core import (
    BriefGeneAgent,
    initial_brief_gene_state,
)
from mcp_server_phytomni.agents.deep_genome.brief_gene_mount import (
    make_brief_gene_mount_node,
)
from mcp_server_phytomni.agents.knowledge import agent as knowledge_agent
from mcp_server_phytomni.agents.knowledge.agent import KnowledgeAgent
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    CheckExecutionOptions,
    ClarificationRequiredError,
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
from mcp_server_phytomni.agents.shared.intermediate_state import (
    merge_intermediate_state,
)
from mcp_server_phytomni.agents.shared.knowledge_subgraph import (
    build_knowledge_app,
    make_knowledge_node_wrapper,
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
from mcp_server_phytomni.contracts.claim_evidence import (
    VerificationTargets,
    validate_against_answer,
)
from mcp_server_phytomni.runtime.langgraph_runner import (
    build_runnable_config,
    stream_graph,
)
from tests.agents._c3_service_fixtures import (
    RecordingVerifier,
    make_answer,
    make_plan,
    raw_doc,
    two_doc_corpus,
)
from tests.agents._network_escape import install_network_escape_guard

pytestmark = pytest.mark.agent


def _bi_ok(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"message": "ok", "data": list(rows)}


_EMPTY_BI: dict[str, Any] = _bi_ok()
_FOUND_ID_BI: dict[str, Any] = _bi_ok(
    {"gene_id": "Os01g0177400", "species_code": "osa", "id_type": "rap"}
)
_SPECIES_BI: dict[str, Any] = _bi_ok(
    {
        "species_code": "osa",
        "species_scientific_name": "Oryza sativa",
        "species_name_eng": "rice",
    }
)
_SYMBOL_BI: dict[str, Any] = _bi_ok({"symbol": "OsCAB1|CAB1"})
_STRUCT_BI: dict[str, Any] = _bi_ok(
    {
        "chromosome": "1",
        "start": "100",
        "end": "900",
        "strand": "+",
        "exon_count": 3,
    }
)
_GO_BI: dict[str, Any] = _bi_ok(
    {
        "go_id": "GO:0009522",
        "go_name": "photosystem I",
        "is_propagated_from_child_term": "0",
    }
)
_DESC_BI: dict[str, Any] = _bi_ok(
    {"description": "chlorophyll a/b-binding protein"}
)

_ORDINARY_INTRO = (
    "Os01g0177400 encodes a chlorophyll a/b-binding protein on chromosome 1."
)
_ORDINARY_SECTION = (
    "OsCAB1 belongs to the light-harvesting protein family [1]."
)
_QUANT_SECTION = (
    "OsNAC1 overexpression lines showed 28% higher grain yield than "
    "wild-type plants (p < 0.01) [1]."
)
_KNOW_ORDINARY_TEXT = (
    "OsNAC1 belongs to the NAC transcription factor family located on "
    "chromosome 3 [1]."
)
_KNOW_QUANT_TEXT = (
    "Rice has a diploid genome [1]. "
    "OsNAC1 overexpression lines showed 28% higher grain yield than "
    "wild-type plants (p < 0.01) [2]."
)
_KNOW_REORDERED_TEXT = (
    "OsNAC1 overexpression lines showed 28% higher grain yield than "
    "wild-type plants (p < 0.01) [2]. "
    "Rice has a diploid genome [1]."
)


def _lit_docs(
    *, version: str = "v1", extra_contradict: bool = False
) -> list[dict[str, Any]]:
    docs = [
        {
            "doc_id": "doc-first",
            "chunk_id": "chk-1",
            "doc_version": version,
            "material_type": "paper",
            "source_channel": "retrieval",
            "title": "Rice Genome Reference",
            "content": "Rice has a diploid genome and basic chromosome set.",
            "score": 0.9,
        },
        {
            "doc_id": "doc-second",
            "chunk_id": "chk-2",
            "doc_version": version,
            "material_type": "paper",
            "source_channel": "retrieval",
            "title": "OsNAC1 Yield Trial",
            "content": (
                "OsNAC1 overexpression lines showed 28% higher grain yield "
                "than wild-type plants (p < 0.01)."
            ),
            "score": 0.85,
        },
    ]
    if extra_contradict:
        docs.append(
            {
                "doc_id": "doc-third",
                "chunk_id": "chk-3",
                "doc_version": version,
                "material_type": "paper",
                "source_channel": "retrieval",
                "title": "OsNAC1 Replicate Trial",
                "content": (
                    "OsNAC1 overexpression lines did not show higher grain "
                    "yield than wild-type plants under the same field trial."
                ),
                "score": 0.8,
            }
        )
    return docs


def _test_sensitive() -> SensitiveConfig:
    return get_sensitive_config().model_copy(
        update={
            "BASE_URL": "http://localhost:0/v1",
            "MODEL_ID": "offline-test-model",
        }
    )


def _make_knowledge_agent(*, is_primary: bool = True) -> KnowledgeAgent:
    return KnowledgeAgent(
        knowledge_config=KnowledgeConfig(),
        sensitive_config=_test_sensitive(),
        is_primary=is_primary,
    )


def _make_brief_gene_agent(*, is_primary: bool = True) -> BriefGeneAgent:
    return BriefGeneAgent(
        brief_config=BriefGeneConfig(),
        sensitive_config=_test_sensitive(),
        is_primary=is_primary,
    )


_BI_RESPONSES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("FROM id2multispecies", _FOUND_ID_BI),
    ("FROM species", _SPECIES_BI),
    ("FROM id_table", _SYMBOL_BI),
    ("FROM annotation_gene_structure_col", _STRUCT_BI),
    ("FROM annotation_gene_ontology", _GO_BI),
    ("FROM annotation_gene_description", _DESC_BI),
)


def _bi_router(sql_calls: list[str]) -> AsyncMock:
    async def _dispatch(sql: str, **_kwargs: Any) -> dict[str, Any]:
        sql_calls.append(sql)
        return next(
            (resp for marker, resp in _BI_RESPONSES if marker in sql),
            _EMPTY_BI,
        )

    return AsyncMock(side_effect=_dispatch)


@dataclass(slots=True)
class _VerifySpy:
    calls: int = 0
    seen_agents: list[str] = field(default_factory=list)
    seen_runs: list[VerificationRun] = field(default_factory=list)


def _install_verify_spy(monkeypatch: pytest.MonkeyPatch) -> _VerifySpy:
    spy = _VerifySpy()
    orig = getattr(cv_service, "verify_primary_answer", None)
    assert callable(orig), "verify_primary_answer is missing on V/service.py"
    orig_fn = cast(Any, orig)

    async def _wrapped(
        answer: Any,
        corpus: Any,
        plan: Any,
        **kwargs: Any,
    ) -> VerificationRun:
        spy.calls += 1
        spy.seen_agents.append(answer.agent)
        run = await orig_fn(answer, corpus, plan, **kwargs)
        spy.seen_runs.append(run)
        return run

    monkeypatch.setattr(cv_service, "verify_primary_answer", _wrapped)
    return spy


def _chat_reply(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}]
    }


def _install_knowledge_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    docs: Sequence[Mapping[str, Any]],
    answer_text: str,
    follow_up_text: str = '["Follow-up Q1?"]',
) -> None:
    install_network_escape_guard(monkeypatch, label="c3-answer-paths")

    async def _fake_retrieve(**_kwargs: Any) -> dict[str, Any]:
        copied = [dict(d) for d in docs]
        outcome = "complete" if copied else "no_match"
        return {
            "doc_list": copied,
            "total": len(copied),
            "outcome": outcome,
            "failures": [],
        }

    async def _fake_chat_ainvoke(
        payload: Mapping[str, Any], *_args: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        query = str(payload.get("user_query", ""))
        if "follow_up" in query.lower() or "follow-up" in query.lower():
            return {"response": _chat_reply(follow_up_text)}
        return {"response": _chat_reply(answer_text)}

    monkeypatch.setattr(knowledge_agent, "retrieve", _fake_retrieve)
    monkeypatch.setattr(
        chat_subgraph,
        "CHAT_APP",
        SimpleNamespace(ainvoke=_fake_chat_ainvoke),
    )
    monkeypatch.setattr(
        KnowledgeAgent,
        "_enrich_answer_dual_ids",
        AsyncMock(side_effect=lambda text: text),
    )


def _install_brief_gene_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    docs: Sequence[Mapping[str, Any]],
    intro_text: str,
    section_texts: dict[str, str],
    follow_up_text: str = '["Next gene question?"]',
) -> list[str]:
    install_network_escape_guard(monkeypatch, label="c3-answer-paths")
    sql_calls: list[str] = []
    bi_mock = _bi_router(sql_calls)

    async def _fake_retrieve(**_kwargs: Any) -> dict[str, Any]:
        copied = [dict(d) for d in docs]
        outcome = "complete" if copied else "no_match"
        return {
            "doc_list": copied,
            "total": len(copied),
            "outcome": outcome,
            "failures": [],
        }

    async def _fake_section_chat(
        user_query: str = "", **_kwargs: Any
    ) -> dict[str, Any]:
        lowered = user_query.lower()
        for key, text in section_texts.items():
            if key in lowered:
                return _chat_reply(text)
        return _chat_reply(section_texts.get("default", _ORDINARY_SECTION))

    async def _fake_intro_chat(**_kwargs: Any) -> dict[str, Any]:
        return _chat_reply(intro_text)

    async def _fake_followup_ainvoke(
        *_args: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        return {"response": _chat_reply(follow_up_text)}

    monkeypatch.setattr(knowledge_agent, "retrieve", _fake_retrieve)
    monkeypatch.setattr(
        "mcp_server_phytomni.agents.brief_gene.core.run_bi_api", bi_mock
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.agents.brief_gene.homology.run_bi_api",
        AsyncMock(return_value=_EMPTY_BI),
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.agents.brief_gene.analytical_sections.phyto_chat",
        AsyncMock(side_effect=_fake_section_chat),
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.agents.brief_gene.introduction.phyto_chat",
        AsyncMock(side_effect=_fake_intro_chat),
    )
    monkeypatch.setattr(
        chat_subgraph,
        "CHAT_APP",
        SimpleNamespace(ainvoke=_fake_followup_ainvoke),
    )
    return sql_calls


async def _run_streaming(
    app: Any, init_state: Mapping[str, Any], run_id: str
) -> dict[str, Any]:
    final_values: dict[str, Any] = {}
    async for ns, mode, chunk in stream_graph(
        app,
        init_state,
        stream_mode=["custom", "updates", "values"],
        subgraphs=True,
        config=build_runnable_config(run_id),
    ):
        if mode == "values" and ns == ():
            final_values = dict(chunk)
    return final_values


def _claim_signature(
    run: VerificationRun,
) -> list[tuple[str, tuple[str, ...]]]:
    assert run.bundle is not None
    return sorted(
        (c.text, tuple(sorted(o.quote for o in c.occurrences)))
        for c in run.bundle.claim_inventory
    )


def _assert_no_unwired_outputs(payload: Mapping[str, Any]) -> None:
    assert "claim_inventory" not in payload
    assert "claim_evidence_ref" not in payload
    choices = payload.get("choices") or ()
    if choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message") or {}
        assert "claim_inventory" not in msg
        assert "claim_evidence_ref" not in msg
    state_block = payload.get("phytomni_state") or {}
    if isinstance(state_block, Mapping):
        assert not any(k.startswith("_c3_") for k in state_block)


def _make_ctx(verifier: RecordingVerifier | None = None, **kwargs: Any) -> Any:
    ver = verifier or RecordingVerifier(default_relation="supports")
    return hooks.PrimaryVerificationContext(
        verify_kwargs={"verifier": ver}, **kwargs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_kind", ["knowledge", "brief_gene"])
async def test_primary_only(
    monkeypatch: pytest.MonkeyPatch,
    agent_kind: str,
) -> None:
    """Both compiled graphs invoke verify_primary_answer exactly once."""
    spy = _install_verify_spy(monkeypatch)
    docs = _lit_docs()
    if agent_kind == "knowledge":
        _install_knowledge_stubs(
            monkeypatch, docs=docs, answer_text=_KNOW_QUANT_TEXT
        )
        agent = _make_knowledge_agent()
        block_ctx = _make_ctx()
        with hooks.primary_verification_scope(block_ctx):
            block_res = await agent.arun(
                "How does OsNAC1 affect rice yield?", is_follow_up=False
            )
        assert spy.calls == 1
        assert len(block_ctx.recorded_runs) == 1
        _assert_no_unwired_outputs(block_res)

        stream_ctx = _make_ctx()
        seed = agent.initial_state(
            "How does OsNAC1 affect rice yield?", is_follow_up=False
        )
        with hooks.primary_verification_scope(stream_ctx):
            stream_res = await _run_streaming(agent.app, seed, "c3-know-str")
        assert spy.calls == 2
        assert len(stream_ctx.recorded_runs) == 1
        _assert_no_unwired_outputs(merge_intermediate_state(stream_res))
        block_run = block_ctx.recorded_runs[0]
        stream_run = stream_ctx.recorded_runs[0]
    else:
        _install_brief_gene_stubs(
            monkeypatch,
            docs=docs[:1],
            intro_text=_ORDINARY_INTRO,
            section_texts={
                "default": _ORDINARY_SECTION,
                "func": _QUANT_SECTION,
            },
        )
        bg = _make_brief_gene_agent()
        block_ctx = _make_ctx()
        with hooks.primary_verification_scope(block_ctx):
            block_res = await bg.arun("Os01g0177400")
        assert spy.calls == 1
        assert spy.seen_agents == ["brief_gene"]
        assert len(block_ctx.recorded_runs) == 1
        _assert_no_unwired_outputs(block_res)

        stream_ctx = _make_ctx()
        bg_seed = initial_brief_gene_state("Os01g0177400")
        with hooks.primary_verification_scope(stream_ctx):
            stream_res = await _run_streaming(bg.app, bg_seed, "c3-bg-str")
        assert spy.calls == 2
        assert spy.seen_agents == ["brief_gene", "brief_gene"]
        assert len(stream_ctx.recorded_runs) == 1
        _assert_no_unwired_outputs(merge_intermediate_state(stream_res))
        block_run = block_ctx.recorded_runs[0]
        stream_run = stream_ctx.recorded_runs[0]

    assert block_run.answer is not None and stream_run.answer is not None
    assert block_run.answer.answer_sha256 == stream_run.answer.answer_sha256
    assert _claim_signature(block_run) == _claim_signature(stream_run)
    assert block_run.checks is not None and stream_run.checks is not None
    assert (
        block_run.checks.verification_status
        == stream_run.checks.verification_status
    )
    assert block_run.bundle is not None
    validate_against_answer(block_run.bundle, block_run.answer.text)


@pytest.mark.asyncio
async def test_knowledge_preserves_pre_renumbering_and_followup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Knowledge keeps pre-renumbering bindings and same follow-up digest."""
    spy = _install_verify_spy(monkeypatch)
    docs = _lit_docs(extra_contradict=True)
    _install_knowledge_stubs(
        monkeypatch,
        docs=docs,
        answer_text=_KNOW_REORDERED_TEXT,
        follow_up_text='["What about field stress?"]',
    )
    verifier = RecordingVerifier(
        by_doc={
            "doc-first": "supports",
            "doc-second": "supports",
            "doc-third": "contradicts",
        }
    )
    ctx = _make_ctx(verifier)
    agent = _make_knowledge_agent()
    with hooks.primary_verification_scope(ctx):
        res = await agent.arun("Compare OsNAC1 yield", is_follow_up=True)

    assert spy.calls == 1
    assert len(ctx.recorded_runs) == 1
    run = ctx.recorded_runs[0]
    assert run.answer is not None and run.corpus is not None
    final_content = message_content(res)
    actual_sha = hashlib.sha256(final_content.encode("utf-8")).hexdigest()
    assert run.answer.text == final_content
    assert run.answer.answer_sha256 == actual_sha
    assert res["choices"][0]["message"]["follow_up_questions"]
    assert dict(run.corpus.raw_citation_bindings) == {
        "[1]": "doc-first",
        "[2]": "doc-second",
    }
    assert any(r.entry.doc_id == "doc-third" for r in run.corpus.records)
    assert run.checks is not None
    assert run.checks.verification_status == "complete"
    assert any(
        row.doc_id == "doc-third" and row.relation == "contradicts"
        for row in run.checks.evidence_rows
    )


@pytest.mark.asyncio
async def test_knowledge_ordinary_vs_triggered_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary concept gives unjudged inventory; quant checks all claims."""
    _install_verify_spy(monkeypatch)
    docs = _lit_docs()
    _install_knowledge_stubs(
        monkeypatch, docs=docs, answer_text=_KNOW_ORDINARY_TEXT
    )
    ord_verifier = RecordingVerifier()
    ord_ctx = _make_ctx(ord_verifier)
    agent = _make_knowledge_agent()
    with hooks.primary_verification_scope(ord_ctx):
        await agent.arun("What family is OsNAC1 in?", is_follow_up=False)

    ord_run = ord_ctx.recorded_runs[0]
    assert ord_run.checks is not None and ord_run.bundle is not None
    assert ord_run.checks.verification_status == "not_requested"
    assert ord_verifier.calls == 0
    assert ord_run.bundle.claim_evidence == ()
    assert len(ord_run.bundle.claim_inventory) >= 1

    _install_knowledge_stubs(
        monkeypatch, docs=docs, answer_text=_KNOW_QUANT_TEXT
    )
    trg_verifier = RecordingVerifier(default_relation="supports")
    trg_ctx = _make_ctx(trg_verifier)
    with hooks.primary_verification_scope(trg_ctx):
        await agent.arun("Does OsNAC1 raise yield?", is_follow_up=False)

    trg_run = trg_ctx.recorded_runs[0]
    assert trg_run.checks is not None and trg_run.inventory is not None
    assert trg_run.checks.verification_status == "complete"
    assert trg_verifier.calls > 0
    assert {c.claim_id for c in trg_run.inventory.claims}.issubset(
        set(trg_verifier.seen_claim_ids)
    )


@pytest.mark.asyncio
async def test_brief_gene_verifies_full_report_and_followup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BriefGene triggers on section body, not only conceptual preface."""
    spy = _install_verify_spy(monkeypatch)
    mixed_docs = [
        {
            "doc_id": "doc-cab",
            "chunk_id": "chk-cab",
            "doc_version": "v1",
            "material_type": "paper",
            "source_channel": "retrieval",
            "title": "OsCAB1 Chromosome Mapping",
            "content": (
                "OsCAB1 encodes a chlorophyll a/b-binding protein located on "
                "rice chromosome 1."
            ),
            "score": 0.9,
        },
        *_lit_docs(),
    ]
    _install_brief_gene_stubs(
        monkeypatch,
        docs=mixed_docs,
        intro_text=_ORDINARY_INTRO,
        section_texts={
            "discovery": "### 1. Discovery\n\nOsCAB1 was found in rice.",
            "cloning": "### 2. Cloning\n\nOsCAB1 sits on chromosome 1.",
            "functional": f"### 3. Functional\n\n{_QUANT_SECTION}",
            "application": "### 4. Application\n\nUsed as a marker locus.",
        },
        follow_up_text='["Which promoter drives OsCAB1?"]',
    )
    verifier = RecordingVerifier(default_relation="supports")
    ctx = _make_ctx(verifier)
    bg = _make_brief_gene_agent()
    with hooks.primary_verification_scope(ctx):
        res = await bg.arun("Os01g0177400")

    assert spy.calls == 1
    run = ctx.recorded_runs[0]
    assert run.answer is not None and run.inventory is not None
    assert run.checks is not None and run.corpus is not None
    final_content = message_content(res)
    assert run.answer.text == final_content
    assert run.answer.answer_sha256 == (
        hashlib.sha256(final_content.encode("utf-8")).hexdigest()
    )
    assert "### 3. Functional" in run.answer.text
    assert {s[0] for s in run.answer.section_spans} >= {
        "introduction",
        "basic_info",
        "section_1",
        "section_2",
        "section_3",
        "section_4",
    }
    assert any(
        r.entry.material_type == "database_annotation"
        and not r.is_checkable_literature
        for r in run.corpus.records
    )
    assert all(
        not doc_id.startswith("db-ann-")
        for doc_id in verifier.seen_doc_ids
        if doc_id is not None
    )
    assert run.checks.verification_status == "complete"
    assert verifier.calls > 0
    assert all(c.check_status == "complete" for c in run.checks.claim_outcomes)
    all_quotes = " ".join(
        occ.quote for c in run.inventory.claims for occ in c.occurrences
    )
    assert "chromosome 1" in all_quotes or "chlorophyll" in all_quotes
    assert "28%" in all_quotes
    seen_ids = set(verifier.seen_claim_ids)
    assert any(
        c.claim_id in seen_ids
        and any("28%" in occ.quote for occ in c.occurrences)
        for c in run.inventory.claims
    )
    assert any(
        c.claim_id in seen_ids
        and any(
            "rice" in occ.quote.lower() or "chromosome" in occ.quote.lower()
            for occ in c.occurrences
        )
        for c in run.inventory.claims
    )


@pytest.mark.asyncio
async def test_brief_gene_database_annotation_only_e1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Annotation-only BriefGene marks claims no_checkable_material (E1)."""
    spy = _install_verify_spy(monkeypatch)
    _install_brief_gene_stubs(
        monkeypatch,
        docs=[],
        intro_text=_ORDINARY_INTRO,
        section_texts={
            "default": _ORDINARY_SECTION,
            "functional": f"### 3. Functional\n\n{_QUANT_SECTION}",
        },
    )
    verifier = RecordingVerifier(default_relation="supports")
    ctx = _make_ctx(verifier)
    bg = _make_brief_gene_agent()
    with hooks.primary_verification_scope(ctx):
        await bg.arun("Os01g0177400")

    assert spy.calls == 1
    run = ctx.recorded_runs[0]
    assert run.corpus is not None and run.checks is not None
    assert run.summary is not None and run.bundle is not None
    assert run.corpus.records
    assert not run.corpus.raw_citation_bindings
    assert all(
        r.entry.material_type == "database_annotation"
        and r.entry.source_channels == ("database",)
        and not r.is_checkable_literature
        for r in run.corpus.records
    )
    assert verifier.calls == 0
    assert run.bundle.claim_evidence == ()
    assert len(run.bundle.claim_inventory) >= 1
    assert all(
        c.check_status == "no_checkable_material"
        and c.incomplete_reason == "database_annotation_only"
        for c in run.bundle.claim_inventory
    )
    assert run.checks.verification_status == "incomplete"
    assert run.summary.metrics is not None
    assert run.summary.metrics.coverage.completed_target_claims == 0


@pytest.mark.asyncio
async def test_brief_gene_ordinary_concept_and_clean_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary BriefGene report is not_requested; options stay out-of-band."""
    _install_verify_spy(monkeypatch)
    sql_calls = _install_brief_gene_stubs(
        monkeypatch,
        docs=_lit_docs()[:1],
        intro_text=_ORDINARY_INTRO,
        section_texts={
            "discovery": "### 1. Discovery\n\nOsCAB1 is a rice gene.",
            "cloning": "### 2. Cloning\n\nOsCAB1 maps to chromosome 1.",
            "functional": "### 3. Functional\n\nOsCAB1 binds chlorophyll.",
            "application": "### 4. Application\n\nOsCAB1 is a marker gene.",
        },
    )
    verifier = RecordingVerifier()
    ctx = _make_ctx(verifier)
    bg = _make_brief_gene_agent()
    with hooks.primary_verification_scope(ctx):
        await bg.arun("Os01g0177400")

    run = ctx.recorded_runs[0]
    assert run.checks is not None and run.bundle is not None
    assert run.checks.verification_status == "not_requested"
    assert verifier.calls == 0
    assert run.bundle.claim_evidence == ()
    assert len(run.bundle.claim_inventory) >= 1
    assert all("verify" not in sql.lower() for sql in sql_calls)

    bad_ctx = _make_ctx(plan=make_plan("brief_gene", "all"))
    with (
        hooks.primary_verification_scope(bad_ctx),
        pytest.raises(ClarificationRequiredError) as exc_info,
    ):
        await bg.arun("Os01g0177400--verify")
    assert exc_info.value.reason_code == "invalid_brief_gene_identifier"


class _KnowledgeParentState(TypedDict):
    ki: dict[str, Any]
    ko: dict[str, Any]


class _DgParentState(TypedDict):
    gene_id: str
    preamble: str


async def _run_nested_knowledge_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_knowledge_stubs(
        monkeypatch, docs=_lit_docs(), answer_text=_KNOW_QUANT_TEXT
    )
    k_sub = build_knowledge_app(
        knowledge_config=KnowledgeConfig(),
        sensitive_config=_test_sensitive(),
    )
    node = make_knowledge_node_wrapper(
        knowledge_app=k_sub,
        build_input_fn=lambda s: s["ki"],
        extract_output_fn=lambda ko: ko,
        response_key="ko",
    )
    builder = StateGraph(_KnowledgeParentState)
    builder.add_node("knowledge", node)
    builder.add_edge(START, "knowledge")
    builder.add_edge("knowledge", END)
    await builder.compile().ainvoke(
        {
            "ki": {
                "user_query": "Nested knowledge call",
                "is_generate": True,
                "is_follow_up": False,
            },
            "ko": {},
        },
        config={"configurable": {"thread_id": "c3-nested-parent"}},
    )


async def _run_nested_dg_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_brief_gene_stubs(
        monkeypatch,
        docs=_lit_docs()[:1],
        intro_text=_ORDINARY_INTRO,
        section_texts={"default": _QUANT_SECTION},
    )
    mount = make_brief_gene_mount_node(
        _make_brief_gene_agent(is_primary=True).app
    )
    builder = StateGraph(_DgParentState)
    builder.add_node("brief_gene_node", mount)
    builder.add_edge(START, "brief_gene_node")
    builder.add_edge("brief_gene_node", END)
    await builder.compile().ainvoke(
        {"gene_id": "Os01g0177400", "preamble": ""},
        config={"configurable": {"thread_id": "c3-dg-parent"}},
    )


@pytest.mark.asyncio
async def test_nested_subgraphs_and_non_p3_parents_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nested Knowledge/BriefGene and non-P3 parents emit zero runs."""
    spy = _install_verify_spy(monkeypatch)
    ctx = _make_ctx()
    with hooks.primary_verification_scope(ctx):
        await _run_nested_knowledge_parent(monkeypatch)
        primary_k = _make_knowledge_agent(is_primary=True)
        with hooks.nested_verification_scope():
            await primary_k.arun("Scoped nested call", is_follow_up=False)
    assert spy.calls == 0
    assert not ctx.recorded_runs

    bg_ctx = _make_ctx()
    with hooks.primary_verification_scope(bg_ctx):
        await _run_nested_dg_parent(monkeypatch)
    assert spy.calls == 0
    assert not bg_ctx.recorded_runs

    ans = make_answer(_KNOW_QUANT_TEXT, agent="knowledge")
    corp, _ = two_doc_corpus(ans)
    with (
        hooks.nested_verification_scope(),
        pytest.raises(RuntimeError, match="nested"),
    ):
        await cv_service.verify_primary_answer(
            ans, corp, make_plan("knowledge", "all")
        )
    with pytest.raises(ValueError, match="unsupported verification agent"):
        await cv_service.verify_primary_answer(
            ans, corp, make_plan(cast(Any, "research"), "all")
        )


def _assert_upload_access_isolation(access_denied: AccessContext) -> None:
    upload_doc = raw_doc(
        "doc-up",
        "hdl-up",
        [("p1", "Private upload secret finding about OsNAC1 yield.")],
        material_type="uploaded_document",
        channel="upload",
        restricted=True,
    )
    upload_doc["permission_scope"] = "upload_owner1"
    allowed_ctx = AccessContext(
        owner_id="owner-1",
        tenant_id="tenant-a",
        material_permissions=frozenset({"upload_owner1"}),
    )
    ans = make_answer(_KNOW_QUANT_TEXT, agent="knowledge")
    corp_denied = freeze_corpus(
        ans,
        [upload_doc],
        hooks.DocumentMaterialAccess(
            [upload_doc], access_context=access_denied
        ),
    )
    corp_allowed = freeze_corpus(
        ans,
        [upload_doc],
        hooks.DocumentMaterialAccess([upload_doc], access_context=allowed_ctx),
    )
    assert corp_denied.records[0].entry.acquisition_scope == "metadata_only"
    assert corp_denied.records[0].channel_handles[0].locator_ids == ()
    assert corp_allowed.records[0].channel_handles[0].locator_ids == ("p1",)


@pytest.mark.asyncio
async def test_cache_isolation_across_version_scope_materials_permissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm cache hits only when version, scope, materials, perms match."""
    _install_verify_spy(monkeypatch)
    cache = VerificationCache()
    agent = _make_knowledge_agent()
    docs_v1 = _lit_docs(version="v1")
    base_access = AccessContext(
        owner_id="owner-1",
        tenant_id="tenant-a",
        material_permissions=frozenset({"perm-public"}),
    )

    async def _invoke(
        *,
        docs: Sequence[Mapping[str, Any]],
        rule_version: str = "c3-v2-rule-1",
        mode: Literal["auto", "all", "selected"] = "all",
        access_ctx: AccessContext = base_access,
        redact: bool = True,
    ) -> tuple[VerificationRun, int]:
        _install_knowledge_stubs(
            monkeypatch, docs=docs, answer_text=_KNOW_QUANT_TEXT
        )
        verifier = RecordingVerifier(default_relation="supports")
        targets = (
            VerificationTargets(quotes=("28% higher grain yield",))
            if mode == "selected"
            else None
        )
        plan = make_plan(
            "knowledge",
            mode,
            targets=targets,
            options=AdmissionOptions(
                rule_version=rule_version, access=access_ctx
            ),
        )
        ctx = hooks.PrimaryVerificationContext(
            plan=plan,
            answer_id="ans-cache-1",
            verify_kwargs={
                "access_context": access_ctx,
                "cache": cache,
                "verifier": verifier,
                "options": CheckExecutionOptions(
                    redact_restricted_snippets=redact
                ),
            },
        )
        with hooks.primary_verification_scope(ctx):
            await agent.arun("Cache check", is_follow_up=False)
        return ctx.recorded_runs[0], verifier.calls

    run_cold, calls_cold = await _invoke(docs=docs_v1)
    run_warm, calls_warm = await _invoke(docs=docs_v1)
    assert calls_cold > 0 and calls_warm == 0
    assert run_warm.verification_id == run_cold.verification_id

    variants: list[dict[str, Any]] = [
        {"docs": docs_v1, "rule_version": "c3-v2-rule-2"},
        {"docs": docs_v1, "mode": "selected"},
        {"docs": _lit_docs(version="v2")},
        {
            "docs": docs_v1,
            "access_ctx": AccessContext(
                owner_id="owner-1",
                tenant_id="tenant-a",
                material_permissions=frozenset({"perm-private"}),
            ),
        },
        {
            "docs": docs_v1,
            "access_ctx": AccessContext(
                owner_id="owner-2",
                tenant_id="tenant-a",
                material_permissions=frozenset({"perm-public"}),
            ),
        },
        {"docs": docs_v1, "redact": False},
    ]
    for kwargs in variants:
        _, calls = await _invoke(**kwargs)
        assert calls > 0, f"expected cache miss for {kwargs.keys()}"

    _assert_upload_access_isolation(base_access)

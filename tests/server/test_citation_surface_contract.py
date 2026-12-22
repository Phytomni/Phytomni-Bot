# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""One cited-result contract across blocking and streaming surfaces."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.support.execution_v2_api import execution_v2_headers
from tests.support.resolver_fakes import post_native_run
from tests.support.sqlite import closed_sqlite_connection

from mcp_server_phytomni import server
from mcp_server_phytomni.agents.shared import (
    citation_enrichment,
)
from mcp_server_phytomni.agents.shared import (
    gauss as shared_gauss,
)
from mcp_server_phytomni.agents.shared import (
    sql as shared_sql,
)
from mcp_server_phytomni.agents.shared.citation_database import (
    CitationDatabaseLookupError,
    CitationLookupResult,
)
from mcp_server_phytomni.agents.shared.citation_metadata import (
    CITATION_RECORD_FIELDS,
)
from mcp_server_phytomni.api import app as api_app
from mcp_server_phytomni.api.a2ui_runtime import ReviewExecution
from mcp_server_phytomni.common import relay_client
from mcp_server_phytomni.mcp import app as mcp_app

pytestmark = pytest.mark.server


@dataclass(frozen=True, slots=True)
class _CitedSurfaceCase:
    """One cited agent's tool, model, and native-run identifiers."""

    tool_name: str
    model: str
    slug: str


@dataclass(frozen=True, slots=True)
class _SurfaceTestContext:
    """HTTP and fixture dependencies shared by one surface assertion case."""

    api_client: httpx.AsyncClient
    issued_api_key: str
    chat_completion: Callable[..., Any]
    citation_db_path: Path
    monkeypatch: pytest.MonkeyPatch


CITED_SURFACES = (
    _CitedSurfaceCase("KnowledgeAgent", "phyto-knowledge", "knowledge"),
    _CitedSurfaceCase("ReviewAgent", "phyto-review", "review"),
    _CitedSurfaceCase("BriefGeneAgent", "phyto-brief-gene", "brief_gene"),
)

_ARGUMENTS: dict[str, dict[str, Any]] = {
    "knowledge": {"user_query": "claim", "obs_file_list": []},
    "review": {"user_query": "claim", "obs_file_list": []},
    "brief_gene": {"user_query": "AT1G01010"},
}

_EXPECTED_REFERENCE = {
    "file_id": "f1",
    "title": "Retrieval title",
    "au": "Taylor, NL; Millar, AH",
    "ti": "Plant Proteomics",
    "so": "PLANT SCIENCE",
    "vl": "12",
    "bp": "4",
    "ep": "9",
    "py": "2026",
    "di": "10.1000/citation",
    "formatted_citation": (
        "Taylor, N. L. & Millar, A. H. Plant Proteomics. "
        "*PLANT SCIENCE* **12,** 4–9 (2026). "
        "[https://doi.org/10.1000/citation]"
        "(https://doi.org/10.1000/citation)"
    ),
}


@pytest.fixture(name="surface_context")
def build_surface_context(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    citation_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _SurfaceTestContext:
    """Group the complete-surface test's injected dependencies."""
    return _SurfaceTestContext(
        api_client=api_client,
        issued_api_key=issued_api_key,
        chat_completion=chat_completion,
        citation_db_path=citation_db_path,
        monkeypatch=monkeypatch,
    )


def _canned_result() -> dict[str, Any]:
    """Return one detached cited result for every invocation."""
    return {
        "choices": [
            {
                "message": {
                    "content": "Claim[document:1].",
                    "doc_list": [
                        {
                            "file_id": "f1",
                            "title": "Retrieval title.PDF",
                        }
                    ],
                }
            }
        ]
    }


def _install_record(path: Path) -> None:
    """Insert the one canonical record used by the surface matrix."""
    with closed_sqlite_connection(path) as connection:
        connection.execute(
            """
            INSERT INTO citation_records (
                file_id, au, ti, so, vl, bp, ep, py, di
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "f1",
                "Taylor, NL; Millar, AH",
                "Plant Proteomics",
                "PLANT SCIENCE",
                "12",
                "4",
                "9",
                "2026",
                "10.1000/citation",
            ),
        )


def _install_bounded_lookup(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
) -> None:
    """Read the configured test artifact without a worker-thread hop."""

    async def lookup(file_ids: Any) -> CitationLookupResult:
        columns = ("file_id", *CITATION_RECORD_FIELDS)
        records: dict[str, dict[str, str | None]] = {}
        with closed_sqlite_connection(path) as connection:
            connection.row_factory = sqlite3.Row
            for file_id in dict.fromkeys(file_ids):
                row = connection.execute(
                    f"SELECT {','.join(columns)} FROM citation_records "
                    "WHERE file_id = ?",
                    (file_id,),
                ).fetchone()
                if row is not None:
                    records[str(file_id)] = dict(row)
        return CitationLookupResult(records=records)

    monkeypatch.setattr(citation_enrichment, "lookup_citation_records", lookup)


def _forbid_non_sqlite_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if citation projection reaches any former database seam."""

    async def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("citation enrichment called a non-SQLite seam")

    monkeypatch.setattr(shared_sql, "bi_query", forbidden)
    monkeypatch.setattr(shared_gauss, "gauss_query", forbidden)
    monkeypatch.setattr(relay_client.RelayClient, "post_json", forbidden)


def _install_handler(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
) -> None:
    """Install one handler that returns a fresh cited result."""

    async def handler(_arguments: Any) -> dict[str, Any]:
        return deepcopy(_canned_result())

    monkeypatch.setitem(server.TOOL_HANDLERS, tool_name, handler)


class _TerminalStreamApp:
    """Yield one terminal graph state through the public streaming seam."""

    def __init__(self, payload: Mapping[str, Any] | None = None) -> None:
        """Initialize stream configuration capture."""
        self._config: Mapping[str, Any] | None = None
        self._payload = payload

    def thread_id(self) -> str | None:
        """Return the public stream's configured graph thread identifier."""
        if self._config is None:
            return None
        configurable = self._config.get("configurable") or {}
        return configurable.get("thread_id")

    async def astream(
        self,
        _state: Mapping[str, Any],
        stream_mode: list[str],
        config: Mapping[str, Any] | None = None,
        *,
        subgraphs: bool = False,
    ) -> AsyncIterator[tuple[tuple[str, ...], str, dict[str, Any]]]:
        """Yield the canned final response without external graph work."""
        assert stream_mode == ["custom", "updates", "values"]
        assert config and config["configurable"]["thread_id"]
        assert subgraphs is True
        self._config = config
        yield (
            (),
            "values",
            {
                "final_response": (
                    self._payload
                    if self._payload is not None
                    else _canned_result()
                )
            },
        )


async def _terminal_projection(
    monkeypatch: pytest.MonkeyPatch,
    case: _CitedSurfaceCase,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Collect public terminal answer, reference, and metadata projections."""
    app = _TerminalStreamApp()

    def target(*_args: Any, **_kwargs: Any) -> tuple[Any, dict[str, Any]]:
        return app, {}

    target_name = {
        "knowledge": "knowledge_stream_target",
        "review": "review_stream_target",
        "brief_gene": "brief_gene_stream_seed",
    }[case.slug]
    monkeypatch.setattr(mcp_app, target_name, target)
    run_id = f"citation-stream-{case.slug}"
    events = [
        event
        async for event in mcp_app.invoke_tool_streamed(
            case.tool_name,
            _ARGUMENTS[case.slug],
            run_id=run_id,
            dialogue_id=f"citation-dialogue-{case.slug}",
        )
    ]
    assert app.thread_id() == run_id
    answers = [
        event.data["delta"]
        for event in events
        if event.type == "TextMessageContent"
    ]
    references = [
        event.data["value"]["doc_list"]
        for event in events
        if event.type == "Custom" and event.data["name"] == "phyto.references"
    ]
    metadata = [
        event.data["value"]
        for event in events
        if event.type == "Custom" and event.data["name"] == "phyto.metadata"
    ]
    assert len(answers) == 1
    assert len(references) <= 1
    assert len(metadata) <= 1
    reference: dict[str, Any] = {}
    if references:
        reference = references[0][0]
    return answers[0], reference, metadata[0] if metadata else {}


async def _complete_blocking_projection(
    context: _SurfaceTestContext,
    case: _CitedSurfaceCase,
) -> Any:
    """Prepare fixtures and assert the canonical blocking projection."""
    _install_record(context.citation_db_path)
    _install_bounded_lookup(context.monkeypatch, context.citation_db_path)
    _forbid_non_sqlite_calls(context.monkeypatch)
    _install_handler(context.monkeypatch, case.tool_name)
    envelope = await mcp_app.invoke_tool_enveloped(
        case.tool_name, _ARGUMENTS[case.slug]
    )
    assert envelope.formatted.answer == "Claim<sup>1</sup>."
    assert dict(envelope.formatted.references[0]) == _EXPECTED_REFERENCE
    return envelope


def _install_review_projection(
    context: _SurfaceTestContext,
    case: _CitedSurfaceCase,
    envelope: Any,
) -> None:
    """Install the Review-only HTTP execution projection when applicable."""
    if case.slug != "review":
        return

    review_result = {
        "formatted": asdict(envelope.formatted),
        "execution": asdict(envelope.execution),
        "raw": envelope.raw,
    }
    review_calls = count(1)

    async def run_review(**_kwargs: Any) -> ReviewExecution:
        return ReviewExecution(
            run_id=f"citation-review-{next(review_calls)}",
            status="succeeded",
            result=deepcopy(review_result),
        )

    context.monkeypatch.setattr(
        api_app, "_execute_review_with_run_id", run_review
    )
    context.monkeypatch.setattr(
        api_app, "_run_review_with_interrupt", run_review
    )


async def _assert_chat_projection(
    context: _SurfaceTestContext,
    case: _CitedSurfaceCase,
    envelope: Any,
) -> None:
    """Assert the OpenAI-compatible HTTP cited projection."""
    response = await asyncio.wait_for(
        context.chat_completion(
            context.api_client,
            context.issued_api_key,
            model=case.model,
            content=_ARGUMENTS[case.slug]["user_query"],
        ),
        timeout=5,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == (
        envelope.formatted.answer
    )
    assert "answer" not in body["formatted"]
    assert body["formatted"]["references"] == [_EXPECTED_REFERENCE]


async def _assert_native_projection(
    context: _SurfaceTestContext,
    case: _CitedSurfaceCase,
    envelope: Any,
) -> None:
    """Assert the canonical native-run cited projection."""
    response = await asyncio.wait_for(
        post_native_run(
            context.api_client,
            context.issued_api_key,
            case.slug,
            _ARGUMENTS[case.slug],
        ),
        timeout=5,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    result = body["result"]
    assert result["execution"]["tracking"] == {"degraded": False}
    formatted = result["formatted"]
    assert formatted["answer"] == envelope.formatted.answer
    assert formatted["references"] == [_EXPECTED_REFERENCE]


async def _assert_stream_projection(
    monkeypatch: pytest.MonkeyPatch,
    case: _CitedSurfaceCase,
    envelope: Any,
) -> None:
    """Assert cited terminal fields through the public stream seam."""
    answer, reference, metadata = await _terminal_projection(monkeypatch, case)
    assert answer == envelope.formatted.answer
    assert reference == _EXPECTED_REFERENCE
    assert metadata == {}


@pytest.mark.parametrize("case", CITED_SURFACES, ids=lambda case: case.slug)
async def test_cited_surfaces_share_one_complete_nature_contract(
    surface_context: _SurfaceTestContext,
    case: _CitedSurfaceCase,
) -> None:
    """MCP, OpenAI, native, and graph projections are object-equivalent."""
    envelope = await _complete_blocking_projection(surface_context, case)
    _install_review_projection(surface_context, case, envelope)
    await _assert_chat_projection(surface_context, case, envelope)
    await _assert_native_projection(surface_context, case, envelope)
    await _assert_stream_projection(
        surface_context.monkeypatch, case, envelope
    )


@pytest.mark.parametrize("case", CITED_SURFACES, ids=lambda case: case.slug)
@pytest.mark.parametrize("failure_mode", ("missing", "quarantined", "failed"))
async def test_cited_metadata_failures_degrade_blocking_and_stream(
    citation_db_path: Path,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
    case: _CitedSurfaceCase,
    failure_mode: str,
) -> None:
    """SQLite misses and lookup failures stay title-only under default."""
    _ = tasks_db_path
    _forbid_non_sqlite_calls(monkeypatch)
    _install_handler(monkeypatch, case.tool_name)
    _install_bounded_lookup(monkeypatch, citation_db_path)
    if failure_mode == "quarantined":
        with closed_sqlite_connection(citation_db_path) as connection:
            connection.execute(
                """
                INSERT INTO document_mapping (
                    doc_id, css_status, source_key, old_file_id, match_status
                ) VALUES (?, ?, ?, ?, ?)
                """,
                ("f1", "COMPLETED", None, None, "ambiguous"),
            )
    elif failure_mode == "failed":

        async def fail_lookup(_ids: Any) -> Any:
            raise CitationDatabaseLookupError()

        monkeypatch.setattr(
            citation_enrichment, "lookup_citation_records", fail_lookup
        )

    envelope = await mcp_app.invoke_tool_enveloped(
        case.tool_name, _ARGUMENTS[case.slug]
    )
    (
        stream_answer,
        stream_reference,
        stream_metadata,
    ) = await _terminal_projection(monkeypatch, case)
    assert stream_answer == envelope.formatted.answer

    expected_reference = {
        "file_id": "f1",
        "title": "Retrieval title",
        "formatted_citation": "Retrieval title",
        "doi_missing": True,
    }
    assert envelope.formatted.answer == "Claim<sup>1</sup>."
    assert envelope.formatted.metadata["citation_metadata_degraded"] is True
    assert dict(envelope.formatted.references[0]) == expected_reference
    assert stream_reference == expected_reference
    assert stream_metadata == {"citation_metadata_degraded": True}


def _canned_claim_payload() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": "OsSYN1 promotes elongation [1].",
                    "doc_list": [
                        {
                            "file_id": "f1",
                            "doc_id": "doc-rice-001",
                            "title": "Retrieval title.PDF",
                            "doc_version": "v2025.04",
                            "section": "results",
                            "content": (
                                "Overexpression of OsSYN1 increased internode "
                                "length."
                            ),
                        }
                    ],
                }
            }
        ]
    }


async def test_claim_evidence_parity_across_blocking_v2_http_and_stream(
    surface_context: _SurfaceTestContext,
) -> None:
    """Blocking, V2 HTTP artifact, and AG-UI stream match identically."""
    _install_record(surface_context.citation_db_path)
    _install_bounded_lookup(
        surface_context.monkeypatch, surface_context.citation_db_path
    )
    _forbid_non_sqlite_calls(surface_context.monkeypatch)
    canned = _canned_claim_payload()

    async def handler(_arguments: Any) -> dict[str, Any]:
        return deepcopy(canned)

    surface_context.monkeypatch.setitem(
        server.TOOL_HANDLERS, "KnowledgeAgent", handler
    )
    envelope = await mcp_app.invoke_tool_enveloped(
        "KnowledgeAgent", {"user_query": "OsSYN1", "obs_file_list": []}
    )
    formatted_claims = [dict(c) for c in envelope.formatted.claim_evidence]
    assert formatted_claims
    execution_id = "turn-claim-surface-v2"
    native_resp = await surface_context.api_client.post(
        "/v1/agents/knowledge/runs",
        headers={
            "Authorization": f"Bearer {surface_context.issued_api_key}",
            "X-Phyto-Execution-Id": execution_id,
        },
        json={"arguments": {"user_query": "OsSYN1", "obs_file_list": []}},
    )
    assert native_resp.status_code == 200
    target_id = [
        a["id"]
        for a in native_resp.json()["result"]["execution"]["artifacts"]
        if a["role"] == "claim_evidence"
    ][0]
    content_resp = await surface_context.api_client.get(
        f"/v2/executions/{execution_id}/targets/artifact/{target_id}/content",
        headers=execution_v2_headers(surface_context.monkeypatch, owner="u1"),
    )
    assert content_resp.status_code == 200
    assert json.loads(content_resp.text)["claims"] == formatted_claims

    def stream_target(
        *_args: Any, **_kwargs: Any
    ) -> tuple[Any, dict[str, Any]]:
        return _TerminalStreamApp(deepcopy(canned)), {}

    surface_context.monkeypatch.setattr(
        mcp_app, "knowledge_stream_target", stream_target
    )
    stream_events = [
        ev
        async for ev in mcp_app.invoke_tool_streamed(
            "KnowledgeAgent",
            {"user_query": "OsSYN1", "obs_file_list": []},
            run_id="claim-stream-on",
            dialogue_id="claim-dlg-on",
        )
    ]
    assert [
        ev.data["value"]["claim_evidence"]
        for ev in stream_events
        if ev.type == "Custom" and ev.data["name"] == "phyto.claim_evidence"
    ] == [formatted_claims]

    opt_out_events = [
        ev
        async for ev in mcp_app.invoke_tool_streamed(
            "KnowledgeAgent",
            {"user_query": "OsSYN1", "obs_file_list": []},
            run_id="claim-stream-off",
            dialogue_id="claim-dlg-off",
            include_claim_evidence=False,
        )
    ]
    assert not any(
        ev.type == "Custom" and ev.data["name"] == "phyto.claim_evidence"
        for ev in opt_out_events
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Client, MCP, HTTP, approval, CLI, and boundary tests for C3 reader."""

from __future__ import annotations

import ast
import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from mcp.types import BlobResourceContents, TextResourceContents
from pydantic import AnyUrl
from tests.unit.client.test_c3_reader import (
    StreamReader,
    build_s4_pages,
    load_fixture,
    make_ref,
)

from mcp_client_phytomni import main as cli_main
from mcp_client_phytomni.call_output import render_call_output
from mcp_client_phytomni.claim_reader import (
    AnswerIdentity,
    ClaimTransportError,
    DraftVerificationContext,
    is_stale_revision,
    read_verified,
    validate_mcp_resource_uri,
)
from mcp_client_phytomni.client import (
    PhytomniMcpClient,
    current_draft_verification,
)
from mcp_client_phytomni.http_client import PhytomniHttpClient
from mcp_client_phytomni.tool_result_formatters import FormattedToolResult

pytestmark = pytest.mark.unit
_REAL_ASYNC_REQUEST = httpx.AsyncClient.request
_CLIENT_DIR = Path(__file__).resolve().parents[3] / "src/mcp_client_phytomni"


@asynccontextmanager
async def _patched_http_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> AsyncIterator[httpx.AsyncClient]:
    """Bind MockTransport and patch CLI client factory for offline tests."""
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as http:
        real_req = partial(_REAL_ASYNC_REQUEST, http)
        monkeypatch.setattr(http, "request", real_req)
        factory = partial(PhytomniHttpClient, client=http)
        monkeypatch.setattr(cli_main, "PhytomniHttpClient", factory)
        yield http


async def test_reader_integrity_mcp_session_and_uri_checks() -> None:
    """MCP resource reads stay on the live session and reject swaps."""
    with pytest.raises(ClaimTransportError):
        validate_mcp_resource_uri("https://evil.example/claim-evidence/a")
    with pytest.raises(ClaimTransportError):
        validate_mcp_resource_uri(
            "phytomni://claim-evidence/art-other", expected_artifact_id="art-1"
        )

    bundle = load_fixture("s5_contradict_and_unsupported_bundle.json")
    bundle["answer_identity"] = {
        "kind": "non_v2",
        "answer_id": "ans-s5-cli",
        "answer_sha256": bundle["answer_identity"]["answer_sha256"],
    }
    ref, raw = make_ref(bundle, artifact_id="art-s5")
    client = PhytomniMcpClient()
    called_open: list[bool] = []

    class _FakeSession:
        def __init__(self, sid: str) -> None:
            self.session_id = sid

        async def read_resource(self, uri: AnyUrl) -> Any:
            """Return resource text while asserting live session identity."""
            called_open.append(client.session is self)
            return SimpleNamespace(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        mimeType="application/json",
                        text=raw.decode("utf-8"),
                    )
                ]
            )

        async def call_tool(self, *_args: Any, **_kwargs: Any) -> Any:
            """Fail if a read-only resource session invokes a tool."""
            raise AssertionError("unexpected call_tool")

    sess_a = _FakeSession("sess-a")
    client.session = cast(Any, sess_a)
    reader = client.claim_reader()
    verified = await read_verified(ref, reader)
    assert called_open == [True]
    summary = verified.summary()
    assert summary.checked_claim_count != summary.supported_claim_count
    assert summary.conflict_claim_count >= 1
    assert summary.unsupported_claim_count >= 1

    async def _blob_read(uri: AnyUrl) -> Any:
        return SimpleNamespace(
            contents=[
                BlobResourceContents(
                    uri=uri,
                    mimeType="application/json",
                    blob=base64.b64encode(raw).decode("ascii"),
                )
            ]
        )

    setattr(sess_a, "read_resource", _blob_read)
    assert (
        await read_verified(ref, reader)
    ).content_sha256 == ref.content_sha256

    client.session = cast(Any, _FakeSession("sess-b"))
    with pytest.raises(ClaimTransportError):
        await read_verified(ref, reader)

    client.session = None
    with pytest.raises(ClaimTransportError):
        await read_verified(ref, reader)


async def test_mcp_call_tool_reads_resource_before_close() -> None:
    """call_tool fetches and verifies phytomni:// refs before returning."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, raw = make_ref(bundle, artifact_id="art-ref-1")
    client = PhytomniMcpClient()
    events: list[str] = []

    class _Session:
        session_id = "sess-live"

        async def call_tool(
            self, name: str, arguments: dict[str, Any], **_kwargs: Any
        ) -> Any:
            """Return reference delivery payload without reading raw state."""
            events.append(f"call:{name}")
            assert arguments["user_query"] == "AT3G18780"
            assert arguments["verification"] == {
                "request_kind": "initial",
                "mode": "all",
            }
            payload = {
                "formatted": {
                    "answer": "Gene answer",
                    "claim_delivery": {
                        "schema_version": 2,
                        "delivery_state": "reference",
                        "claim_evidence_ref": ref.to_dict(),
                    },
                },
                "raw": {"phytomni_state": {"secret": "must-not-read"}},
            }
            return SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text=json.dumps(payload))],
            )

        async def read_resource(self, uri: AnyUrl) -> Any:
            """Return canonical bundle bytes while session stays active."""
            assert client.session is self
            events.append(f"read:{uri}")
            return SimpleNamespace(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        mimeType="application/json",
                        text=raw.decode("utf-8"),
                    )
                ]
            )

    client.session = cast(Any, _Session())
    resp = await client.call_tool(
        "BriefGeneAgent",
        {"user_query": "AT3G18780"},
        verification={"request_kind": "initial", "mode": "all"},
    )
    assert events == [
        "call:BriefGeneAgent",
        "read:phytomni://claim-evidence/art-ref-1",
    ]
    assert resp.verified_claims is not None
    assert resp.verified_claims.content_sha256 == ref.content_sha256
    assert resp.claim_delivery_error is None


async def test_mcp_concurrent_approval_callbacks_are_isolated() -> None:
    """Concurrent call_tool approval deciders never leak across calls."""
    client = PhytomniMcpClient()
    gate = asyncio.Event()
    seen: dict[str, bool] = {}

    class _Session:
        session_id = "sess-conc"

        async def call_tool(
            self, _name: str, arguments: dict[str, Any], **_kwargs: Any
        ) -> Any:
            """Invoke elicitation callback after barrier synchronization."""
            tag = arguments["tag"]
            if tag == "a":
                await gate.wait()
            else:
                gate.set()
            elicit_cb = getattr(client, "_elicitation_callback")
            res = await elicit_cb(
                SimpleNamespace(request_id=tag),
                SimpleNamespace(message=f"Approve {tag}"),
            )
            assert res.content is not None
            seen[tag] = bool(res.content["approved"])
            return SimpleNamespace(
                isError=False,
                content=[
                    SimpleNamespace(
                        text=json.dumps({"formatted": {"answer": tag}})
                    )
                ],
            )

        async def read_resource(self, _uri: AnyUrl) -> Any:
            """Fail if a tool-only session unexpectedly reads a resource."""
            raise AssertionError("unexpected read_resource")

    client.session = cast(Any, _Session())
    await asyncio.gather(
        client.call_tool(
            "ReviewAgent",
            {"tag": "a"},
            approval_decider=lambda _c, _p: {"approved": False, "edits": None},
        ),
        client.call_tool(
            "ReviewAgent",
            {"tag": "b"},
            approval_decider=lambda _c, _p: {"approved": True, "edits": None},
        ),
    )
    assert seen == {"a": False, "b": True}
    assert getattr(client, "_approval_decider") is None


async def test_mcp_approval_callback_sees_verified_draft_or_gap() -> None:
    """Elicitation delivers verified draft result or explicit gap first."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, raw = make_ref(bundle, artifact_id="art-draft-1")
    client = PhytomniMcpClient()

    class _Session:
        session_id = "sess-rev"

        async def read_resource(self, uri: AnyUrl) -> Any:
            """Return draft verification bundle bytes on live session."""
            return SimpleNamespace(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        mimeType="application/json",
                        text=raw.decode("utf-8"),
                    )
                ]
            )

        async def call_tool(
            self, _name: str, arguments: dict[str, Any], **_kwargs: Any
        ) -> Any:
            """Trigger draft elicitation before finishing tool call."""
            msg = "Review\n\nDraft:\n" + json.dumps(arguments["draft_meta"])
            elicit_cb = getattr(client, "_elicitation_callback")
            await elicit_cb(
                SimpleNamespace(request_id="r1"),
                SimpleNamespace(message=msg),
            )
            return SimpleNamespace(
                isError=False,
                content=[
                    SimpleNamespace(
                        text=json.dumps({"formatted": {"answer": "done"}})
                    )
                ],
            )

    client.session = cast(Any, _Session())
    captured: list[DraftVerificationContext | None] = []

    def _decider(
        _ctx: Any,
        _params: Any,
        draft_verification: DraftVerificationContext | None = None,
    ) -> dict[str, Any]:
        captured.append(draft_verification)
        assert current_draft_verification() is draft_verification
        return {"approved": True, "edits": None}

    base_binding = {
        "schema_version": 2,
        "answer_identity": bundle["answer_identity"],
        "verification_id": bundle["verification_id"],
        "answer_sha256": bundle["answer_identity"]["answer_sha256"],
    }
    await client.call_tool(
        "ReviewAgent",
        {
            "draft_meta": {
                "draft_revision": 1,
                "verification_status": "complete",
                "verification_binding": {
                    **base_binding,
                    "delivery_state": "reference",
                    "claim_evidence_ref": ref.to_dict(),
                    "unavailable_reason": None,
                    "verification_status": "complete",
                    "incomplete_reason": None,
                },
            }
        },
        approval_decider=_decider,
    )
    assert captured[0] is not None
    assert captured[0].verified_content is not None
    assert captured[0].verification_gap is None

    await client.call_tool(
        "ReviewAgent",
        {
            "draft_meta": {
                "draft_revision": 2,
                "verification_status": "incomplete",
                "incomplete_reason": "timeout_before_completion",
                "verification_gap": "timeout_before_completion",
                "required_verification": True,
                "verification_binding": {
                    **base_binding,
                    "delivery_state": "unavailable",
                    "claim_evidence_ref": None,
                    "unavailable_reason": "verification_incomplete",
                    "verification_status": "incomplete",
                    "incomplete_reason": "timeout_before_completion",
                },
            }
        },
        approval_decider=_decider,
    )
    assert captured[1] is not None
    assert captured[1].verified_content is None
    assert captured[1].verification_gap == "timeout_before_completion"
    assert captured[1].unavailable_reason == "verification_incomplete"
    assert current_draft_verification() is None


async def test_http_v2_content_renewal_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP client reads v1/v2 targets, renews views, isolates concurrency."""
    bundle_a = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref_a, raw_a = make_ref(bundle_a, artifact_id="art-v1-a", view_id="v-1")
    bundle_b = load_fixture("empty_inventory_bundle.json")
    ref_b, raw_b = make_ref(bundle_b, artifact_id="art-v2-b", view_id="v-2")
    renewed_ref, _ = make_ref(
        bundle_a, artifact_id="art-v1-new", view_id="v-new"
    )
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/claim-evidence/art-v1-a":
            return httpx.Response(200, content=raw_a)
        if (
            request.url.path
            == "/v2/executions/exec-empty-001/targets/artifact/"
            "art-v2-b/content"
        ):
            return httpx.Response(200, content=raw_b)
        if request.url.path == "/v1/claim-evidence/records/ver-s4-001/view":
            return httpx.Response(
                200,
                json={
                    "schema_version": 2,
                    "verification_id": "ver-s4-001",
                    "claim_evidence_ref": renewed_ref.to_dict(),
                    "redacted_material_count": 1,
                    "missing_material_reasons": ["permission_revoked"],
                },
            )
        return httpx.Response(404)

    async with (
        _patched_http_client(monkeypatch, handler) as http,
        PhytomniHttpClient(
            "https://bot.invalid",
            "k",
            client=http,
            service_owner="owner-1",
        ) as api,
    ):
        res_a, res_b = await asyncio.gather(
            api.read_claim_evidence(ref_a),
            api.read_claim_evidence(ref_b),
        )
        renewed = await api.renew_claim_view("ver-s4-001")
    assert res_a.content_sha256 == ref_a.content_sha256
    assert res_b.content_sha256 == ref_b.content_sha256
    assert renewed.claim_evidence_ref.id == "art-v1-new"
    assert renewed.redacted_material_count == 1
    assert "/v1/claim-evidence/art-v1-a" in seen_paths
    assert (
        "/v2/executions/exec-empty-001/targets/artifact/art-v2-b/content"
        in seen_paths
    )


async def test_f4_stale_revision_guard() -> None:
    """Late older revisions never replace a newer verified bundle."""
    rev1_bundle = load_fixture("s20_cross_revision_bundle_rev1.json")
    rev2_bundle = load_fixture("s20_cross_revision_bundle_rev2.json")
    ref2, raw2 = make_ref(rev2_bundle)
    verified_v2 = await read_verified(ref2, StreamReader(raw2))
    rev1_id = AnswerIdentity.from_mapping(rev1_bundle["answer_identity"])
    rev2_id = AnswerIdentity.from_mapping(rev2_bundle["answer_identity"])
    assert is_stale_revision(verified_v2, rev1_id) is True
    assert is_stale_revision(verified_v2, rev2_id) is False


async def test_cli_never_prints_complete_early_and_distinguishes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI separates checked vs supported and never claims complete early."""
    bundle = load_fixture("s5_contradict_and_unsupported_bundle.json")
    bundle["answer_identity"] = {
        "kind": "non_v2",
        "answer_id": "ans-s5-cli",
        "answer_sha256": bundle["answer_identity"]["answer_sha256"],
    }
    ref, raw = make_ref(bundle, artifact_id="art-s5")
    formatted = FormattedToolResult(answer="Body")

    pending_out = render_call_output(
        formatted, claim_delivery_error=None, verification_in_progress=True
    )
    assert "verification=complete" not in pending_out
    assert "核验完成" not in pending_out
    assert "running" in pending_out

    err_out = render_call_output(
        formatted, claim_delivery_error="read_timeout"
    )
    assert "verification=complete" not in err_out
    assert "核验完成" not in err_out
    assert "unavailable" in err_out

    verified = await read_verified(ref, StreamReader(raw))
    full_out = render_call_output(formatted, verified_claims=verified)
    summary = verified.summary()
    assert f"checked={summary.checked_claim_count}" in full_out
    assert f"supported={summary.supported_claim_count}" in full_out
    assert summary.checked_claim_count != summary.supported_claim_count
    assert f"conflict={summary.conflict_claim_count}" in full_out
    assert f"unsupported={summary.unsupported_claim_count}" in full_out

    captured_submit: list[
        tuple[str, dict[str, Any], dict[str, Any] | None]
    ] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            captured_submit.append(
                (request.url.path, body["arguments"], body.get("verification"))
            )
            return httpx.Response(
                202,
                json={"id": "run-c3", "task_ids": ["t1"], "status": "running"},
            )
        if request.url.path == "/v1/runs/run-c3":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-c3",
                    "status": "succeeded",
                    "result": {
                        "formatted": {
                            "answer": "# Verified answer",
                            "claim_delivery": {
                                "schema_version": 2,
                                "delivery_state": "reference",
                                "claim_evidence_ref": ref.to_dict(),
                            },
                        }
                    },
                },
            )
        if request.url.path == "/v1/claim-evidence/art-s5":
            return httpx.Response(200, content=raw)
        return httpx.Response(404)

    monkeypatch.setenv("PHYTOMNI_API_KEY", "test-key")
    run_cli = getattr(cli_main, "_main")
    async with _patched_http_client(monkeypatch, handler):
        assert (
            await run_cli(
                [
                    "--api-url",
                    "https://bot.invalid",
                    "submit",
                    "brief_gene",
                    '{"user_query":"AT3G18780"}',
                    "--verification-mode",
                    "selected",
                    "--verification-section",
                    "sec-results",
                    "--verification-supplement",
                ]
            )
            == 0
        )
        assert (
            await run_cli(
                ["--api-url", "https://bot.invalid", "status", "run-c3"]
            )
            == 0
        )

    assert captured_submit[0][1] == {"user_query": "AT3G18780"}
    assert captured_submit[0][2] == {
        "request_kind": "initial",
        "mode": "selected",
        "targets": {"section_ids": ["sec-results"]},
        "supplement": True,
    }
    captured = capsys.readouterr()
    assert "# Verified answer" in captured.out
    assert f"checked={summary.checked_claim_count}" in captured.err
    assert f"supported={summary.supported_claim_count}" in captured.err


def test_cli_rejects_conflicting_verification_flags() -> None:
    """Conflicting or empty selected CLI verification flags fail closed."""
    build_req = getattr(cli_main, "_build_verification_request")
    build_parser = getattr(cli_main, "_build_parser")
    with pytest.raises(ValueError):
        build_req(
            build_parser().parse_args(
                [
                    "submit",
                    "knowledge",
                    '{"user_query":"q"}',
                    "--verification-mode",
                    "selected",
                ]
            ),
            {"user_query": "q"},
        )
    with pytest.raises(ValueError):
        build_req(
            build_parser().parse_args(
                [
                    "submit",
                    "knowledge",
                    '{"user_query":"q"}',
                    "--verification-mode",
                    "all",
                    "--verification-recheck-of",
                    "ver-1",
                ]
            ),
            {"user_query": "q"},
        )


def _follow_run_handler(
    ref_s5: Any, raw_s5: bytes, flat_inline: dict[str, Any]
) -> Callable[[httpx.Request], httpx.Response]:
    responses = iter(
        [
            {
                "run_id": "run-f4",
                "status": "running",
                "result": {
                    "formatted": {
                        "answer": "draft",
                        "metadata": {"deep_genome": {"revision": 2}},
                        "claim_delivery": {
                            "schema_version": 2,
                            "delivery_state": "reference",
                            "claim_evidence_ref": ref_s5.to_dict(),
                        },
                    }
                },
            },
            {
                "run_id": "run-f4",
                "status": "succeeded",
                "result": {
                    "formatted": {
                        "answer": "final",
                        "metadata": {"deep_genome": {"revision": 2}},
                        "claim_delivery": {
                            "schema_version": 2,
                            "delivery_state": "reference",
                            "claim_evidence_ref": ref_s5.to_dict(),
                        },
                    }
                },
            },
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/runs/run-f4":
            return httpx.Response(200, json=next(responses))
        if request.url.path == "/v1/runs/run-inline":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-inline",
                    "status": "succeeded",
                    "result": {"formatted": {"answer": "ok", **flat_inline}},
                },
            )
        if request.url.path == "/v1/runs/run-unavail":
            return httpx.Response(
                200,
                json={
                    "run_id": "run-unavail",
                    "status": "succeeded",
                    "result": {
                        "formatted": {
                            "answer": "ok",
                            "claim_delivery": {
                                "schema_version": 2,
                                "delivery_state": "unavailable",
                                "unavailable_reason": "store_error",
                            },
                        }
                    },
                },
            )
        if request.url.path == "/v1/claim-evidence/art-s5":
            return httpx.Response(200, content=raw_s5)
        return httpx.Response(404)

    return handler


async def test_http_fetch_run_evidence_and_follow_stale_guard(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow keeps newer evidence and never emits complete while running."""
    s5_bundle = load_fixture("s5_contradict_and_unsupported_bundle.json")
    s5_bundle["answer_identity"] = {
        "kind": "non_v2",
        "answer_id": "ans-s5-f4",
        "answer_sha256": s5_bundle["answer_identity"]["answer_sha256"],
    }
    ref_s5, raw_s5 = make_ref(s5_bundle, artifact_id="art-s5")
    inline_env = load_fixture("delivery_inline_non_v2.json")
    flat_inline = {
        **inline_env["bundle"],
        "delivery_state": "inline",
        "transport_metadata": inline_env["transport_metadata"],
    }
    handler = _follow_run_handler(ref_s5, raw_s5, flat_inline)

    async def _no_sleep(_d: float) -> None:
        return None

    monkeypatch.setenv("PHYTOMNI_API_KEY", "k")
    monkeypatch.setattr(cli_main.asyncio, "sleep", _no_sleep)
    run_cli = getattr(cli_main, "_main")
    async with _patched_http_client(monkeypatch, handler) as http:
        assert (
            await run_cli(
                ["--api-url", "https://bot.invalid", "follow", "run-f4"]
            )
            == 0
        )
        async with PhytomniHttpClient(
            "https://bot.invalid", "k", client=http
        ) as api:
            in_ev = await api.fetch_run_claim_evidence("run-inline")
            un_ev = await api.fetch_run_claim_evidence("run-unavail")
    captured = capsys.readouterr()
    assert "verification=running" in captured.err.splitlines()[0]
    assert "verification=complete" not in captured.err.splitlines()[0]
    assert "checked=4 supported=1" in captured.err
    assert in_ev.verified_claims is not None
    assert un_ev.unavailable_reason == "store_error"


async def test_http_and_mcp_paging_and_renewal_and_cli_nl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise HTTP paged reads, MCP paging/renewal, and NL submit."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, _ = make_ref(bundle, artifact_id="art-p")
    renewed_ref, _ = make_ref(bundle, artifact_id="art-p2", view_id="v2")
    pages = build_s4_pages(bundle)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            assert body == {
                "arguments": {"user_query": "请全量核验这段综述中的所有事实"}
            }
            return httpx.Response(
                202,
                json={"id": "run-nl", "task_ids": ["t1"], "status": "running"},
            )
        q = request.url.params
        key = (q.get("view"), q.get("claim_id"), q.get("cursor"))
        if key in pages:
            return httpx.Response(200, json=pages[key])
        return httpx.Response(404)

    monkeypatch.setenv("PHYTOMNI_API_KEY", "k")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as http:
        monkeypatch.setattr(
            http, "request", partial(_REAL_ASYNC_REQUEST, http)
        )
        async with PhytomniHttpClient(
            "https://bot.invalid", "k", client=http
        ) as api:
            paged = await api.read_claim_evidence(ref, mode="page")
            assert paged.claim_count == 2
            assert paged.row_count == 2
            await api.submit(
                "review", {"user_query": "请全量核验这段综述中的所有事实"}
            )

    client = PhytomniMcpClient()

    class _PagedSession:
        session_id = "s-page"

        async def read_resource(self, uri: AnyUrl) -> Any:
            """Serve scripted renewal and paged responses over live session."""
            qs = parse_qs(urlsplit(str(uri)).query)
            view = qs.get("view", [None])[0]
            if view == "renew":
                body: dict[str, Any] = {
                    "schema_version": 2,
                    "verification_id": bundle["verification_id"],
                    "claim_evidence_ref": renewed_ref.to_dict(),
                    "redacted_material_count": 0,
                    "missing_material_reasons": [],
                }
            else:
                cid = qs.get("claim_id", [None])[0]
                cur = qs.get("cursor", [None])[0]
                body = pages[(view or "", cid, cur)]
            return SimpleNamespace(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        mimeType="application/json",
                        text=json.dumps(body),
                    )
                ]
            )

        async def call_tool(self, *_args: Any, **_kwargs: Any) -> Any:
            """Fail if a paged resource session invokes a tool."""
            raise AssertionError("unexpected call_tool")

    client.session = cast(Any, _PagedSession())
    assert (
        await client.read_claim_evidence(ref, mode="page")
    ).claim_count == 2
    assert (await client.renew_claim_view(ref)).claim_evidence_ref.id == (
        "art-p2"
    )


def test_call_output_renders_formatted_delivery_states() -> None:
    """call_output validates inline and never marks reference complete."""
    inline_env = load_fixture("delivery_inline_non_v2.json")
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, _ = make_ref(bundle)
    inline_out = render_call_output(
        FormattedToolResult(answer="A", claim_delivery=inline_env)
    )
    assert "verification=complete claims=2 checked=2 supported=2" in inline_out
    ref_out = render_call_output(
        FormattedToolResult(
            answer="A",
            claim_delivery={
                "schema_version": 2,
                "delivery_state": "reference",
                "claim_evidence_ref": ref.to_dict(),
            },
        )
    )
    assert "verification=pending_fetch" in ref_out
    assert "verification=complete" not in ref_out
    unavail_out = render_call_output(
        FormattedToolResult(
            answer="A",
            claim_delivery={
                "schema_version": 2,
                "delivery_state": "unavailable",
                "unavailable_reason": "restricted_content_unseparable",
            },
        )
    )
    assert "verification=unavailable" in unavail_out
    assert "restricted_content_unseparable" in unavail_out


def test_client_modules_do_not_import_server_agents_or_debug_fields() -> None:
    """Client reader is standalone; client never imports agents/api."""
    forbidden_prefixes = (
        "mcp_server_phytomni.agents",
        "mcp_server_phytomni.api",
    )
    for name in (
        "claim_reader.py",
        "_claim_reader_models.py",
        "_claim_reader_validate.py",
    ):
        tree = ast.parse((_CLIENT_DIR / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("mcp_server_phytomni")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("mcp_server_phytomni")

    for name in ("http_client.py", "client.py", "call_output.py", "main.py"):
        tree = ast.parse((_CLIENT_DIR / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes)


async def test_mcp_error_and_inline_unavailable_branches() -> None:
    """Cover MCP resource error cases and call_tool inline/unavailable."""
    client = PhytomniMcpClient()
    inline_env = load_fixture("delivery_inline_non_v2.json")
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, _ = make_ref(bundle, artifact_id="art-err")

    class _ErrSession:
        session_id = "sess-err"

        def __init__(self, mode: str) -> None:
            self.mode = mode

        async def read_resource(self, uri: AnyUrl) -> Any:
            """Return scripted malformed resource payloads."""
            if self.mode == "empty":
                return SimpleNamespace(contents=[])
            if self.mode == "bad_blob":
                return SimpleNamespace(
                    contents=[
                        BlobResourceContents(
                            uri=uri,
                            mimeType="application/json",
                            blob="!!!not-base64!!!",
                        )
                    ]
                )
            if self.mode == "bad_json":
                return SimpleNamespace(
                    contents=[
                        TextResourceContents(
                            uri=uri, mimeType="application/json", text="{bad"
                        )
                    ]
                )
            return SimpleNamespace(contents=[SimpleNamespace(uri=uri)])

        async def call_tool(
            self, _name: str, _args: dict[str, Any], **_kw: Any
        ) -> Any:
            """Return inline, unavailable, or reference delivery payload."""
            if self.mode == "inline":
                payload: dict[str, Any] = {
                    "formatted": {
                        "answer": "ok",
                        "claim_delivery": inline_env,
                    }
                }
            elif self.mode == "unavail":
                payload = {
                    "formatted": {
                        "answer": "ok",
                        "claim_delivery": {
                            "schema_version": 2,
                            "delivery_state": "unavailable",
                            "unavailable_reason": "store_down",
                        },
                    }
                }
            else:
                payload = {
                    "formatted": {
                        "answer": "ok",
                        "claim_delivery": {
                            "schema_version": 2,
                            "delivery_state": "reference",
                            "claim_evidence_ref": ref.to_dict(),
                        },
                    }
                }
            return SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text=json.dumps(payload))],
            )

    for mode in ("empty", "bad_blob", "bad_content"):
        client.session = cast(Any, _ErrSession(mode))
        with pytest.raises(ClaimTransportError):
            await read_verified(ref, client.claim_reader())
    client.session = cast(Any, _ErrSession("bad_json"))
    with pytest.raises(ClaimTransportError):
        await client.renew_claim_view(ref)

    client.session = cast(Any, _ErrSession("inline"))
    res_in = await client.call_tool("ReviewAgent", {"user_query": "q"})
    assert res_in.verified_claims is not None

    client.session = cast(Any, _ErrSession("unavail"))
    res_un = await client.call_tool("ReviewAgent", {"user_query": "q"})
    assert res_un.claim_delivery_error == "store_down"

    client.session = cast(Any, _ErrSession("ref"))
    res_pending = await client.call_tool(
        "ReviewAgent", {"user_query": "q"}, auto_verify_claims=False
    )
    assert res_pending.claim_delivery_error == "pending_fetch"

    # Async approval decider works and receives inline draft context.
    async def _async_decider(
        _c: Any, _p: Any, draft_verification: Any = None
    ) -> dict[str, Any]:
        assert draft_verification is not None
        return {"approved": True, "edits": None}

    setattr(client, "_approval_decider", _async_decider)
    inline_msg = "Draft:\n" + json.dumps(
        {
            "draft_revision": 1,
            "verification_binding": inline_env,
        }
    )
    elicit_cb = getattr(client, "_elicitation_callback")
    elicit = await elicit_cb(
        SimpleNamespace(request_id="r-in"),
        SimpleNamespace(message=inline_msg),
    )
    assert elicit.content == {"approved": True, "edits": None}

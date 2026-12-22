# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for C3 client reader review fixes."""

from __future__ import annotations

import asyncio
import contextvars
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self, cast

import httpx
import pytest
from mcp.types import TextResourceContents
from pydantic import AnyUrl
from tests.unit.client.test_c3_reader import (
    PagedReader,
    StreamReader,
    canonical_bytes,
    load_fixture,
    make_large_bundle,
    make_page,
    make_ref,
    sha256_hex,
)
from tests.unit.client.test_c3_reader_clients import _patched_http_client

from mcp_client_phytomni import main as cli_main
from mcp_client_phytomni.claim_reader import (
    ClaimIntegrityError,
    ClaimTransportError,
    EvidenceRef,
    ReadOptions,
    read_verified,
    verify_inline_delivery,
)
from mcp_client_phytomni.client import (
    PhytomniMcpClient,
    current_draft_verification,
)
from mcp_client_phytomni.http_client import (
    PhytomniHttpClient,
    RunSnapshot,
    VerifiedRunEvidence,
)

pytestmark = pytest.mark.unit


def _assert_no_spilled_files(root: Path) -> None:
    assert not list(root.glob("c3-verified-*.json"))


def _empty_detail(bundle: Mapping[str, Any], claim_id: str) -> dict[str, Any]:
    return make_page(
        bundle,
        view="detail",
        claim_id=claim_id,
        total=0,
        limit=10,
        offset=0,
        items=[],
        next_cursor=None,
    )


class _DualStubSession:
    """Minimal MCP session supporting concurrent call_tool and resources."""

    def __init__(self, handler: Any, *, session_id: str = "sess-fix") -> None:
        self.session_id = session_id
        self._handler = handler

    async def call_tool(
        self, _name: str, arguments: dict[str, Any], **_kwargs: Any
    ) -> Any:
        """Delegate tool invocation to the scripted handler."""
        return await self._handler(arguments)

    async def read_resource(self, uri: AnyUrl) -> Any:
        """Delegate resource reads to the scripted handler."""
        return await self._handler({"read_uri": str(uri)})


async def test_concurrent_bg_elicitation_fails_closed() -> None:
    """Overlapping calls decline fresh-context elicitations and keep peers."""
    client = PhytomniMcpClient()
    both_entered = asyncio.Event()
    release_b = asyncio.Event()
    bg_results: list[Any] = []
    b_callback_seen: list[bool] = []
    entered = 0

    def _decider_a(_ctx: Any, _params: Any) -> dict[str, Any]:
        return {"approved": True, "edits": None}

    def _decider_b(_ctx: Any, _params: Any) -> dict[str, Any]:
        b_callback_seen.append(True)
        return {"approved": False, "edits": None}

    async def _call(arguments: dict[str, Any]) -> Any:
        nonlocal entered
        tag = arguments["tag"]
        entered += 1
        if entered == 2:
            both_entered.set()
        await both_entered.wait()
        elicit_cb = getattr(client, "_elicitation_callback")
        if tag == "a":
            ctx = contextvars.Context()
            bg_task = asyncio.create_task(
                elicit_cb(
                    SimpleNamespace(request_id="bg"),
                    SimpleNamespace(message="Ambiguous"),
                ),
                context=ctx,
            )
            bg_results.append(await bg_task)
            return SimpleNamespace(
                isError=False,
                content=[
                    SimpleNamespace(
                        text=json.dumps({"formatted": {"answer": "a"}})
                    )
                ],
            )
        await release_b.wait()
        # Call B still resolves its own decider after call A exited first.
        res_b = await elicit_cb(
            SimpleNamespace(request_id="b"),
            SimpleNamespace(message="For B"),
        )
        assert res_b.action == "accept"
        assert res_b.content == {"approved": False, "edits": None}
        return SimpleNamespace(
            isError=False,
            content=[
                SimpleNamespace(
                    text=json.dumps({"formatted": {"answer": "b"}})
                )
            ],
        )

    client.session = cast(Any, _DualStubSession(_call))
    task_a = asyncio.create_task(
        client.call_tool(
            "ReviewAgent", {"tag": "a"}, approval_decider=_decider_a
        )
    )
    task_b = asyncio.create_task(
        client.call_tool(
            "ReviewAgent", {"tag": "b"}, approval_decider=_decider_b
        )
    )
    await task_a
    release_b.set()
    await task_b

    assert len(bg_results) == 1
    assert bg_results[0].action == "decline"
    assert bg_results[0].content is None or (
        bg_results[0].content.get("approved") is False
    )
    assert b_callback_seen == [True]
    assert getattr(client, "_approval_decider") is None


async def test_draft_verification_identity_mismatch_and_explicit_gaps() -> (
    None
):
    """Draft verification validates binding IDs and fills explicit gaps."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, raw = make_ref(bundle, artifact_id="art-d")
    client = PhytomniMcpClient()
    seen_contexts: list[Any] = []

    async def _call(arguments: dict[str, Any]) -> Any:
        if "read_uri" in arguments:
            return SimpleNamespace(
                contents=[
                    TextResourceContents(
                        uri=AnyUrl(arguments["read_uri"]),
                        mimeType="application/json",
                        text=raw.decode("utf-8"),
                    )
                ]
            )
        elicit_cb = getattr(client, "_elicitation_callback")
        await elicit_cb(
            SimpleNamespace(request_id="r"),
            SimpleNamespace(
                message="Draft:\n" + json.dumps(arguments["draft"])
            ),
        )
        return SimpleNamespace(
            isError=False,
            content=[
                SimpleNamespace(
                    text=json.dumps({"formatted": {"answer": "x"}})
                )
            ],
        )

    def _decider(_ctx: Any, _params: Any) -> dict[str, Any]:
        seen_contexts.append(current_draft_verification())
        return {"approved": False, "edits": None}

    client.session = cast(Any, _DualStubSession(_call))
    bad_ref_draft = {
        "draft_revision": 1,
        "verification_status": "complete",
        "verification_binding": {
            "delivery_state": "reference",
            "verification_id": "ver-wrong",
            "answer_sha256": bundle["answer_identity"]["answer_sha256"],
            "answer_identity": bundle["answer_identity"],
            "claim_evidence_ref": ref.to_dict(),
        },
    }
    inline_env = load_fixture("delivery_inline_non_v2.json")
    bad_inline_draft = {
        "draft_revision": 2,
        "verification_status": "complete",
        "verification_binding": {
            **inline_env,
            "verification_id": "ver-wrong-inline",
            "answer_sha256": "0" * 64,
        },
    }
    bare_unavail = {
        "draft_revision": 3,
        "verification_binding": {"delivery_state": "unavailable"},
    }
    missing_ref = {
        "draft_revision": 4,
        "verification_binding": {"delivery_state": "reference"},
    }
    bad_state = {
        "draft_revision": 5,
        "verification_binding": {"delivery_state": "mystery"},
    }
    for draft in (
        bad_ref_draft,
        bad_inline_draft,
        bare_unavail,
        missing_ref,
        bad_state,
    ):
        await client.call_tool(
            "ReviewAgent", {"draft": draft}, approval_decider=_decider
        )

    assert len(seen_contexts) == 5
    for ctx in seen_contexts:
        assert ctx is not None
        assert ctx.verified_content is None
        assert ctx.verification_gap
        assert ctx.unavailable_reason


async def test_follow_uses_is_stale_revision_across_same_report_rev(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Late lower output_revision never overwrites newer verified evidence."""
    bundle_v2 = load_fixture("s5_contradict_and_unsupported_bundle.json")
    bundle_v2["answer_identity"]["output_revision"] = 2
    ref_v2, raw_v2 = make_ref(bundle_v2, artifact_id="art-rev2")

    bundle_v1 = load_fixture("s4_two_claims_same_doc_bundle.json")
    bundle_v1["answer_identity"] = {
        **bundle_v2["answer_identity"],
        "output_revision": 1,
    }
    ref_v1, raw_v1 = make_ref(bundle_v1, artifact_id="art-rev1")

    verified_v2 = await read_verified(ref_v2, StreamReader(raw_v2))
    verified_v1 = await read_verified(ref_v1, StreamReader(raw_v1))

    ev_sequence = iter(
        [
            VerifiedRunEvidence(
                snapshot=RunSnapshot(
                    run_id="run-rev",
                    status="running",
                    answer="# draft 2",
                    report_revision=1,
                ),
                delivery_state="reference",
                verified_claims=verified_v2,
                claim_evidence_ref=ref_v2,
            ),
            VerifiedRunEvidence(
                snapshot=RunSnapshot(
                    run_id="run-rev",
                    status="succeeded",
                    answer="# stale draft 1",
                    report_revision=1,
                ),
                delivery_state="reference",
                verified_claims=verified_v1,
                claim_evidence_ref=ref_v1,
            ),
        ]
    )

    class _FakeFollowClient:
        """Fake HTTP client returning descending output_revision evidence."""

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def fetch_run_claim_evidence(
            self, _run_id: str, **_kwargs: Any
        ) -> VerifiedRunEvidence:
            """Return the next scripted VerifiedRunEvidence frame."""
            return next(ev_sequence)

        async def get_run(self, _run_id: str) -> RunSnapshot:
            """Unused stub satisfying reader symmetry."""
            raise AssertionError("unexpected get_run")

    async def _no_sleep(_d: float) -> None:
        return None

    monkeypatch.setenv("PHYTOMNI_API_KEY", "k")
    monkeypatch.setattr(cli_main, "PhytomniHttpClient", _FakeFollowClient)
    monkeypatch.setattr(cli_main.asyncio, "sleep", _no_sleep)
    run_cli = getattr(cli_main, "_main")
    assert (
        await run_cli(
            ["--api-url", "https://bot.invalid", "follow", "run-rev"]
        )
        == 0
    )
    err = capsys.readouterr().err
    # Must preserve rev 2's S5 counts (checked=4 supported=1), not rev 1 (2/2).
    assert "checked=4 supported=1" in err
    assert "checked=2 supported=2" not in err


async def test_paged_status_handles_running_and_non_checkable() -> None:
    """Paged summaries never label running or empty bundles as complete."""
    s4 = load_fixture("s4_two_claims_same_doc_bundle.json")
    inv_running = [
        dict(s4["claim_inventory"][0], check_status="complete"),
        dict(s4["claim_inventory"][1], check_status="running"),
    ]
    run_bundle = {
        **s4,
        "verification_status": "running",
        "claim_inventory": inv_running,
        "claim_evidence": [],
        "row_count": 0,
    }
    run_ref, _ = make_ref(run_bundle)
    run_pages: dict[tuple[str, str | None, str | None], dict[str, Any]] = {
        ("inventory", None, None): make_page(
            run_bundle,
            view="inventory",
            total=2,
            limit=10,
            offset=0,
            items=inv_running,
            next_cursor=None,
        ),
        ("detail", "claim-s4-001", None): _empty_detail(
            run_bundle, "claim-s4-001"
        ),
        ("detail", "claim-s4-002", None): _empty_detail(
            run_bundle, "claim-s4-002"
        ),
    }
    paged_run = await read_verified(
        run_ref, PagedReader(run_pages), mode="page"
    )
    assert paged_run.summary().verification_status == "running"

    empty_bundle = load_fixture("empty_inventory_bundle.json")
    empty_ref, _ = make_ref(empty_bundle)
    empty_pages: dict[tuple[str, str | None, str | None], dict[str, Any]] = {
        ("inventory", None, None): make_page(
            empty_bundle,
            view="inventory",
            total=0,
            limit=10,
            offset=0,
            items=[],
            next_cursor=None,
        )
    }
    paged_empty = await read_verified(
        empty_ref, PagedReader(empty_pages), mode="page"
    )
    assert paged_empty.summary().verification_status != "complete"


async def test_cli_and_draft_callback_clean_up_temp_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI call/status/follow and draft decider leave zero temp files."""
    bundle = make_large_bundle(claim_count=4)
    ref, raw = make_ref(bundle)
    verified = await read_verified(
        ref,
        StreamReader(raw),
        options=ReadOptions(temp_dir=tmp_path, inline_memory_limit_bytes=128),
    )
    assert verified.storage_path is not None and verified.storage_path.exists()
    spilled_path = verified.storage_path

    class _FakeCliClient:
        """Fake HTTP client returning a disk-backed VerifiedContent."""

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def fetch_run_claim_evidence(
            self, _run_id: str, **_kwargs: Any
        ) -> VerifiedRunEvidence:
            """Return a succeeded snapshot referencing spilled temp storage."""
            return VerifiedRunEvidence(
                snapshot=RunSnapshot(
                    run_id="run-tmp", status="succeeded", answer="# ok"
                ),
                delivery_state="reference",
                verified_claims=verified,
                claim_evidence_ref=ref,
            )

        async def get_run(self, _run_id: str) -> RunSnapshot:
            """Unused stub satisfying reader symmetry."""
            raise AssertionError("unexpected get_run")

    monkeypatch.setenv("PHYTOMNI_API_KEY", "k")
    monkeypatch.setattr(cli_main, "PhytomniHttpClient", _FakeCliClient)
    run_cli = getattr(cli_main, "_main")
    assert (
        await run_cli(
            ["--api-url", "https://bot.invalid", "status", "run-tmp"]
        )
        == 0
    )
    assert not spilled_path.exists()
    _assert_no_spilled_files(tmp_path)

    # Draft elicitation also cleans up spilled temp files after decider runs.
    client = PhytomniMcpClient()
    draft_paths: list[Path] = []

    async def _draft_handler(arguments: dict[str, Any]) -> Any:
        if "read_uri" in arguments:
            return SimpleNamespace(
                contents=[
                    TextResourceContents(
                        uri=AnyUrl(arguments["read_uri"]),
                        mimeType="application/json",
                        text=raw.decode("utf-8"),
                    )
                ]
            )
        elicit_cb = getattr(client, "_elicitation_callback")
        await elicit_cb(
            SimpleNamespace(request_id="r-tmp"),
            SimpleNamespace(
                message="Draft:\n"
                + json.dumps(
                    {
                        "draft_revision": 1,
                        "verification_binding": {
                            "delivery_state": "reference",
                            "verification_id": bundle["verification_id"],
                            "answer_sha256": bundle["answer_identity"][
                                "answer_sha256"
                            ],
                            "claim_evidence_ref": ref.to_dict(),
                        },
                    }
                )
            ),
        )
        return SimpleNamespace(
            isError=False,
            content=[
                SimpleNamespace(
                    text=json.dumps({"formatted": {"answer": "done"}})
                )
            ],
        )

    def _draft_decider(_ctx: Any, _params: Any) -> dict[str, Any]:
        ctx = current_draft_verification()
        assert ctx is not None and ctx.verified_content is not None
        if ctx.verified_content.storage_path is not None:
            draft_paths.append(ctx.verified_content.storage_path)
        return {"approved": True, "edits": None}

    client.session = cast(Any, _DualStubSession(_draft_handler))
    await client.call_tool(
        "ReviewAgent",
        {"user_query": "q"},
        approval_decider=_draft_decider,
    )
    for leaked in draft_paths:
        assert not leaked.exists()


def _v2_owner_handler(
    v1_raw: bytes,
    v2_raw: bytes,
    seen_headers: list[tuple[str, str | None]],
) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(
            (request.url.path, request.headers.get("X-Phyto-Owner"))
        )
        if request.url.path.startswith("/v2/"):
            return httpx.Response(200, content=v2_raw)
        if request.url.path == "/v1/claim-evidence/art-v1":
            return httpx.Response(200, content=v1_raw)
        return httpx.Response(404)

    return handler


async def test_http_v2_requires_service_owner_and_cli_omits_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2 HTTP reads require explicit service_owner and never leak to v1."""
    v2_ref, v2_raw = make_ref(
        load_fixture("s5_contradict_and_unsupported_bundle.json"),
        artifact_id="art-v2",
    )
    v1_ref, v1_raw = make_ref(
        load_fixture("delivery_inline_non_v2.json")["bundle"],
        artifact_id="art-v1",
    )
    seen_headers: list[tuple[str, str | None]] = []
    handler = _v2_owner_handler(v1_raw, v2_raw, seen_headers)

    async with _patched_http_client(monkeypatch, handler) as http:
        async with PhytomniHttpClient(
            "https://bot.invalid", "k", client=http
        ) as anon_api:
            with pytest.raises(ClaimTransportError) as exc_info:
                await anon_api.read_claim_evidence(v2_ref)
            assert exc_info.value.reason_code == "v2_service_owner_required"
            assert not seen_headers
            got_v1 = await anon_api.read_claim_evidence(v1_ref)
            assert got_v1.content_sha256 == v1_ref.content_sha256
        async with PhytomniHttpClient(
            "https://bot.invalid",
            "k",
            client=http,
            service_owner="owner-svc",
        ) as svc_api:
            got_v2 = await svc_api.read_claim_evidence(v2_ref)
            assert got_v2.content_sha256 == v2_ref.content_sha256

    assert ("/v1/claim-evidence/art-v1", None) in seen_headers
    assert (
        "/v2/executions/exec-s5-001/targets/artifact/art-v2/content",
        "owner-svc",
    ) in seen_headers
    help_text = getattr(cli_main, "_build_parser")().format_help()
    assert "service-owner" not in help_text
    assert "X-Phyto-Owner" not in help_text


async def test_locked_v2_semantics_and_inline_closed_keys() -> None:
    """Enforce parent_verification_id, initial guards, and inline keys."""
    s4 = load_fixture("s4_two_claims_same_doc_bundle.json")

    async def _assert_rejected(mutated: Mapping[str, Any], code: str) -> None:
        m_ref, m_raw = make_ref(mutated)
        with pytest.raises(ClaimIntegrityError) as exc:
            await read_verified(m_ref, StreamReader(m_raw))
        assert exc.value.reason_code == code

    # supplement with self-referencing parent_verification_id
    self_parent = dict(s4, record_kind="supplement")
    self_parent["parent_verification_id"] = s4["verification_id"]
    await _assert_rejected(self_parent, "invalid_parent_verification_id")

    # supplement with malformed parent_verification_id
    bad_parent = dict(s4, record_kind="supplement")
    bad_parent["parent_verification_id"] = "bad!id"
    await _assert_rejected(bad_parent, "invalid_parent_verification_id")

    # initial record forbidding parent_binding on claim item
    init_pb = json.loads(json.dumps(s4))
    init_pb["claim_inventory"][0]["parent_binding"] = {
        "parent_verification_id": "ver-0",
        "parent_claim_id": "c-0",
    }
    await _assert_rejected(init_pb, "invalid_parent_binding")

    # initial record forbidding source_scope == "supplement"
    init_sup = json.loads(json.dumps(s4))
    init_sup["claim_evidence"][0]["associations"][0][
        "source_scope"
    ] = "supplement"
    await _assert_rejected(init_sup, "invalid_source_scope")

    # no_checkable_material claim rejecting literature evidence row
    s5 = load_fixture("s5_contradict_and_unsupported_bundle.json")
    s5_bad = json.loads(json.dumps(s5))
    ncm_claim = next(
        c
        for c in s5_bad["claim_inventory"]
        if c["check_status"] == "no_checkable_material"
    )
    lit_row = json.loads(json.dumps(s5_bad["claim_evidence"][0]))
    lit_row["claim_id"] = ncm_claim["claim_id"]
    lit_row["text"] = ncm_claim["text"]
    lit_row["associations"] = [
        {
            "occurrence_id": ncm_claim["occurrences"][0]["occurrence_id"],
            "source_scope": "original_citation",
        }
    ]
    s5_bad["claim_evidence"].append(lit_row)
    s5_bad["row_count"] = len(s5_bad["claim_evidence"])
    await _assert_rejected(s5_bad, "evidence_on_noncheckable_claim")

    # inline delivery extra key in transport_metadata and sibling tables
    inline_env = load_fixture("delivery_inline_non_v2.json")
    extra_meta = json.loads(json.dumps(inline_env))
    extra_meta["transport_metadata"]["extra_field"] = 1
    with pytest.raises(ClaimIntegrityError) as exc_meta:
        verify_inline_delivery(extra_meta)
    assert exc_meta.value.reason_code == "invalid_transport_metadata"

    sibling = json.loads(json.dumps(inline_env))
    sibling["claim_inventory"] = []
    with pytest.raises(ClaimIntegrityError) as exc_sib:
        verify_inline_delivery(sibling)
    assert exc_sib.value.reason_code == "invalid_inline_delivery"

    # canonical bytes sanity check
    assert sha256_hex(canonical_bytes(s4)) == make_ref(s4)[0].content_sha256
    assert EvidenceRef.from_mapping(make_ref(s4)[0].to_dict()).id == "art-001"

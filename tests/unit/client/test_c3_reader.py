# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the C3 claim-evidence reader integrity checks."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from mcp_client_phytomni.claim_reader import (
    ClaimIntegrityError,
    ClaimTransportError,
    EvidenceRef,
    ReadOptions,
    ViewRenewalResult,
    canonical_json_bytes,
    extract_draft_verification_info,
    extract_reference_from_delivery,
    read_verified,
    validate_mcp_resource_uri,
    validate_same_origin_url,
    validate_verification_request_mapping,
    verify_inline_delivery,
)
from mcp_client_phytomni.http_client import PhytomniHttpClient

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_V2_VALID_DIR = _REPO_ROOT / "docs/contracts/claim-evidence/v2/fixtures/valid"


def canonical_bytes(value: Any) -> bytes:
    """Serialize value as compact sorted UTF-8 JSON bytes."""
    return canonical_json_bytes(value)


def sha256_hex(data: bytes) -> str:
    """Return bare lowercase SHA-256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def load_fixture(name: str) -> dict[str, Any]:
    """Load one locked v2 valid JSON fixture without mutating it."""
    return json.loads((_V2_VALID_DIR / name).read_text(encoding="utf-8"))


def make_ref(
    bundle: Mapping[str, Any], **overrides: Any
) -> tuple[EvidenceRef, bytes]:
    """Build canonical bytes and a matching neutral EvidenceRef."""
    raw = canonical_bytes(bundle)
    ref = EvidenceRef.from_mapping(
        {
            "kind": "artifact",
            "id": overrides.get("artifact_id", "art-001"),
            "artifact_type": "claim_evidence",
            "schema_version": 2,
            "answer_identity": bundle["answer_identity"],
            "verification_id": bundle["verification_id"],
            "view_id": overrides.get("view_id", "view-owner"),
            "claim_count": overrides.get("claim_count", bundle["claim_count"]),
            "row_count": overrides.get("row_count", bundle["row_count"]),
            "size_bytes": overrides.get("size_bytes", len(raw)),
            "content_sha256": overrides.get("content_sha256", sha256_hex(raw)),
        }
    )
    return ref, raw


def make_page(
    bundle: Mapping[str, Any],
    *,
    view: str,
    **opts: Any,
) -> dict[str, Any]:
    """Build one contract-valid EvidencePage mapping."""
    body: dict[str, Any] = {
        "schema_version": 2,
        "view": view,
        "claim_id": opts.get("claim_id"),
        "answer_identity": bundle["answer_identity"],
        "verification_id": bundle["verification_id"],
        "content_sha256": sha256_hex(canonical_bytes(bundle)),
        "view_id": "view-owner",
    }
    body.update(
        items=opts["items"],
        limit=opts["limit"],
        next_cursor=opts["next_cursor"],
        offset=opts["offset"],
        total=opts["total"],
    )
    page_hash = sha256_hex(canonical_bytes(body))
    if opts.get("tamper_hash"):
        page_hash = ("0" if page_hash[0] != "0" else "1") + page_hash[1:]
    body["page_sha256"] = page_hash
    return body


def make_large_bundle(claim_count: int = 8) -> dict[str, Any]:
    """Build a valid multi-claim bundle suitable for streaming tests."""
    answer = " ".join(f"Fact {i} rises." for i in range(claim_count))
    answer_sha = sha256_hex(answer.encode("utf-8"))
    inventory: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    cursor = 0
    for i in range(claim_count):
        quote = f"Fact {i} rises."
        start, end = cursor, cursor + len(quote)
        cursor = end + 1
        cid, oid = f"claim-{i:03d}", f"occ-{i:03d}"
        text = quote + (" detail" * 20)
        inventory.append(
            {
                "check_status": "complete",
                "claim_id": cid,
                "has_conflict": False,
                "in_target_scope": True,
                "incomplete_reason": None,
                "parent_binding": None,
                "qualifiers": ["condition-a"],
                "scope_status": "in_scope",
                "text": text,
                "occurrences": [
                    {
                        "occurrence_id": oid,
                        "quote": quote,
                        "context": answer,
                        "start": start,
                        "end": end,
                        "section_id": "sec-1",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            }
        )
        evidence.append(
            {
                "claim_id": cid,
                "text": text,
                "doc_id": f"doc-{i:03d}",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": f"section:s1#p{i}",
                "relation": "supports" if i % 2 == 0 else "related_only",
                "snippet": "x" * 200,
                "doc_title": f"Paper {i}",
                "verification_origin": "auto_suggested",
                "associations": [
                    {"occurrence_id": oid, "source_scope": "same_round_other"}
                ],
            }
        )
    return {
        "schema_version": 2,
        "answer_identity": {
            "kind": "non_v2",
            "answer_id": "ans-large-1",
            "answer_sha256": answer_sha,
        },
        "verification_id": "ver-large-1",
        "record_kind": "initial",
        "parent_verification_id": None,
        "scope_summary": "All claims in large synthetic bundle.",
        "inventory_status": "complete",
        "verification_status": "complete",
        "incomplete_reason": None,
        "claim_count": len(inventory),
        "row_count": len(evidence),
        "material_summary": [],
        "claim_inventory": inventory,
        "claim_evidence": evidence,
    }


class StreamReader:
    """Synthetic AuthorizedReader yielding fixed-size chunks."""

    def __init__(
        self,
        raw: bytes,
        *,
        chunk_size: int = 128,
        delay: float = 0.0,
        error_after: int | None = None,
    ) -> None:
        self.raw = raw
        self.chunk_size = chunk_size
        self.delay = delay
        self.error_after = error_after
        self.calls: list[EvidenceRef] = []

    async def open_content(self, ref: EvidenceRef) -> AsyncIterator[bytes]:
        """Yield chunks with optional delay or injected interruption."""
        self.calls.append(ref)
        emitted = 0
        for start in range(0, len(self.raw), self.chunk_size):
            if self.delay > 0:
                await asyncio.sleep(self.delay)
            if self.error_after is not None and emitted >= self.error_after:
                raise ClaimTransportError("stream_interrupted")
            end = start + self.chunk_size
            chunk = self.raw[start:end]
            emitted += len(chunk)
            yield chunk

    async def renew_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Reject view renewal on synthetic stream doubles."""
        del ref
        raise ClaimTransportError("stream_renewal_unsupported")


class PagedReader:
    """Synthetic PageReader returning scripted pages."""

    def __init__(
        self,
        pages: Mapping[tuple[str, str | None, str | None], dict[str, Any]],
        *,
        delay: float = 0.0,
    ) -> None:
        self.pages = pages
        self.delay = delay
        self.calls: list[tuple[str, str | None, str | None]] = []

    async def read_page(
        self,
        ref: EvidenceRef,
        *,
        view: str,
        claim_id: str | None = None,
        cursor: str | None = None,
        page_size: int | None = None,
    ) -> Mapping[str, Any]:
        """Return one scripted EvidencePage mapping."""
        del ref, page_size
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        key = (view, claim_id, cursor)
        self.calls.append(key)
        if key not in self.pages:
            raise ClaimTransportError("page_missing")
        return self.pages[key]

    async def renew_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Reject view renewal on synthetic page doubles."""
        del ref
        raise ClaimTransportError("page_renewal_unsupported")


def build_s4_pages(
    bundle: Mapping[str, Any], *, tamper_last: bool = False
) -> dict[tuple[str, str | None, str | None], dict[str, Any]]:
    """Build valid inventory and detail pages for the S4 fixture."""
    inv = bundle["claim_inventory"]
    ev = bundle["claim_evidence"]
    return {
        ("inventory", None, None): make_page(
            bundle,
            view="inventory",
            offset=0,
            limit=1,
            items=[inv[0]],
            total=2,
            next_cursor="cur-inv-1",
        ),
        ("inventory", None, "cur-inv-1"): make_page(
            bundle,
            view="inventory",
            offset=1,
            limit=1,
            items=[inv[1]],
            total=2,
            next_cursor=None,
            tamper_hash=tamper_last,
        ),
        ("detail", inv[0]["claim_id"], None): make_page(
            bundle,
            view="detail",
            claim_id=inv[0]["claim_id"],
            offset=0,
            limit=10,
            items=[row for row in ev if row["claim_id"] == inv[0]["claim_id"]],
            total=1,
            next_cursor=None,
        ),
        ("detail", inv[1]["claim_id"], None): make_page(
            bundle,
            view="detail",
            claim_id=inv[1]["claim_id"],
            offset=0,
            limit=10,
            items=[row for row in ev if row["claim_id"] == inv[1]["claim_id"]],
            total=1,
            next_cursor=None,
        ),
    }


async def test_reader_integrity_rejects_tampered_last_page() -> None:
    """Tampered final page digest or mismatched row is rejected."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, _raw = make_ref(bundle)
    with pytest.raises(ClaimIntegrityError):
        await read_verified(
            ref,
            PagedReader(build_s4_pages(bundle, tamper_last=True)),
            mode="page",
        )
    pages = build_s4_pages(bundle)
    last_detail = dict(pages[("detail", "claim-s4-002", None)])
    altered_item = dict(last_detail["items"][0])
    altered_item["text"] = "Tampered claim text."
    rehashed = {
        k: v for k, v in last_detail.items() if k not in {"page_sha256"}
    }
    rehashed["items"] = [altered_item]
    rehashed["page_sha256"] = sha256_hex(canonical_bytes(rehashed))
    pages[("detail", "claim-s4-002", None)] = rehashed
    with pytest.raises(ClaimIntegrityError):
        await read_verified(ref, PagedReader(pages), mode="page")


async def test_reader_integrity_rejects_old_digest_and_wrong_counts() -> None:
    """Old content_sha256 or mismatched claim/row counts are rejected."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    bad_ref, raw = make_ref(bundle, content_sha256="a" * 64)
    with pytest.raises(ClaimIntegrityError):
        await read_verified(bad_ref, StreamReader(raw))

    wrong_claims, raw = make_ref(bundle, claim_count=99)
    with pytest.raises(ClaimIntegrityError):
        await read_verified(wrong_claims, StreamReader(raw))

    wrong_rows, raw = make_ref(bundle, row_count=99)
    with pytest.raises(ClaimIntegrityError):
        await read_verified(wrong_rows, StreamReader(raw))

    wrong_p_claims, _ = make_ref(bundle, claim_count=99)
    with pytest.raises(ClaimIntegrityError):
        await read_verified(
            wrong_p_claims, PagedReader(build_s4_pages(bundle)), mode="page"
        )

    wrong_p_rows, _ = make_ref(bundle, row_count=99)
    with pytest.raises(ClaimIntegrityError):
        await read_verified(
            wrong_p_rows, PagedReader(build_s4_pages(bundle)), mode="page"
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.example/v1/claim-evidence/art-001",
        "https://bot.invalid:8443/v1/claim-evidence/art-001",
        "http://bot.invalid/v1/claim-evidence/art-001",
        "https://user:pass@bot.invalid/v1/claim-evidence/art-001",
        "//evil.example/v1/claim-evidence/art-001",
    ],
)
def test_reader_integrity_rejects_external_urls(bad_url: str) -> None:
    """External origins, ports, downgrades, and userinfo are rejected."""
    with pytest.raises(ClaimTransportError):
        validate_same_origin_url("https://bot.invalid", bad_url)


@pytest.mark.parametrize(
    "redirect_location",
    ["https://evil.example/steal", "/v1/claim-evidence/other-art"],
)
async def test_reader_integrity_http_rejects_redirects(
    redirect_location: str,
) -> None:
    """HTTP claim reads disable and reject arbitrary 3xx redirects."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, _raw = make_ref(bundle)
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        return httpx.Response(302, headers={"Location": redirect_location})

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=False
        ) as http,
        PhytomniHttpClient(
            "https://bot.invalid", "secret-key", client=http
        ) as api,
    ):
        with pytest.raises(ClaimTransportError):
            await api.read_claim_evidence(ref)
    assert seen_hosts == ["bot.invalid"]


async def test_reader_integrity_rejects_duplicate_cursor_and_missing() -> None:
    """Looping cursor, short final page, and missing pages fail explicitly."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, _ = make_ref(bundle)
    inv = bundle["claim_inventory"]
    loop_pages: dict[tuple[str, str | None, str | None], dict[str, Any]] = {
        ("inventory", None, None): make_page(
            bundle,
            view="inventory",
            offset=0,
            limit=1,
            items=[inv[0]],
            total=3,
            next_cursor="cur-loop",
        ),
        ("inventory", None, "cur-loop"): make_page(
            bundle,
            view="inventory",
            offset=1,
            limit=1,
            items=[inv[1]],
            total=3,
            next_cursor="cur-loop",
        ),
    }
    with pytest.raises(ClaimIntegrityError) as loop_exc:
        await read_verified(ref, PagedReader(loop_pages), mode="page")
    assert loop_exc.value.reason_code == "duplicate_cursor"

    missing_pages: dict[tuple[str, str | None, str | None], dict[str, Any]] = {
        ("inventory", None, None): make_page(
            bundle,
            view="inventory",
            offset=0,
            limit=1,
            items=[inv[0]],
            total=2,
            next_cursor="cur-missing",
        ),
    }
    with pytest.raises(ClaimTransportError) as miss_exc:
        await read_verified(ref, PagedReader(missing_pages), mode="page")
    assert miss_exc.value.reason_code == "page_missing"

    short_pages: dict[tuple[str, str | None, str | None], dict[str, Any]] = {
        ("inventory", None, None): make_page(
            bundle,
            view="inventory",
            offset=0,
            limit=1,
            items=[inv[0]],
            total=2,
            next_cursor=None,
        ),
    }
    with pytest.raises(ClaimIntegrityError) as short_exc:
        await read_verified(ref, PagedReader(short_pages), mode="page")
    assert short_exc.value.reason_code == "missing_next_cursor"


async def test_reader_integrity_timeout_fails_explicitly() -> None:
    """Slow stream and page reads time out explicitly."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, raw = make_ref(bundle)
    with pytest.raises(ClaimTransportError):
        await read_verified(
            ref,
            StreamReader(raw, delay=0.2),
            options=ReadOptions(timeout_seconds=0.02),
        )
    with pytest.raises(ClaimTransportError):
        await read_verified(
            ref,
            PagedReader(build_s4_pages(bundle), delay=0.2),
            mode="page",
            options=ReadOptions(timeout_seconds=0.02),
        )


async def test_reader_integrity_validates_explicit_empty_arrays() -> None:
    """Explicit empty claim_inventory and claim_evidence validate cleanly."""
    empty_bundle = load_fixture("empty_inventory_bundle.json")
    ref, raw = make_ref(empty_bundle)
    verified = await read_verified(ref, StreamReader(raw))
    assert verified.claim_count == 0
    assert verified.row_count == 0
    assert verified.load_bundle()["claim_inventory"] == []
    assert verified.load_bundle()["claim_evidence"] == []
    summary = verified.summary()
    assert summary.checked_claim_count == 0
    assert summary.supported_claim_count == 0

    page_reader = PagedReader(
        {
            ("inventory", None, None): make_page(
                empty_bundle,
                view="inventory",
                offset=0,
                limit=10,
                items=[],
                total=0,
                next_cursor=None,
            )
        }
    )
    paged = await read_verified(ref, page_reader, mode="page")
    assert paged.claim_count == 0
    assert paged.row_count == 0


async def test_reader_integrity_shared_inline_and_reference() -> None:
    """Inline and reference deliveries share canonical digest and schema."""
    inline_env = load_fixture("delivery_inline_non_v2.json")
    verified_inline = verify_inline_delivery(inline_env)
    assert verified_inline.delivery_state == "inline"
    assert verified_inline.claim_count == 2
    assert verified_inline.row_count == 2

    flat_inline = {
        **inline_env["bundle"],
        "delivery_state": "inline",
        "transport_metadata": inline_env["transport_metadata"],
    }
    assert (
        verify_inline_delivery(flat_inline).content_sha256
        == verified_inline.content_sha256
    )

    tampered = json.loads(json.dumps(inline_env))
    tampered["transport_metadata"]["content_sha256"] = "0" * 64
    with pytest.raises(ClaimIntegrityError):
        verify_inline_delivery(tampered)

    aliased = json.loads(json.dumps(inline_env))
    aliased["claims"] = []
    with pytest.raises(ClaimIntegrityError):
        verify_inline_delivery(aliased)

    v2_inline = json.loads(json.dumps(inline_env))
    v2_inline["bundle"]["answer_identity"] = {
        "kind": "v2",
        "execution_id": "exec-1",
        "message_id": "msg-1",
        "output_revision": 1,
        "answer_sha256": inline_env["bundle"]["answer_identity"][
            "answer_sha256"
        ],
    }
    with pytest.raises(ClaimIntegrityError):
        verify_inline_delivery(v2_inline)


@pytest.mark.parametrize(
    ("bad_raw", "expected_code"),
    [
        (b"\xef\xbb\xbf{}", "bom_rejected"),
        (b"{}\n", "non_canonical_whitespace"),
        (b'{"a":1,"a":2}', "duplicate_json_key"),
        (b'{"a":NaN}', "non_finite_number"),
        (b'{"a":Infinity}', "non_finite_number"),
        (b'{"claim_text":"legacy"}', "legacy_alias_rejected"),
        (b'{"s":"\\ud800"}', "invalid_unicode"),
        (b'{"b":1,"a":2}', "non_canonical_json"),
        (b'{"a": 1}', "non_canonical_json"),
        (b'{"a":"x\\/y"}', "non_canonical_json"),
    ],
)
async def test_reader_integrity_rejects_noncanonical_bytes(
    bad_raw: bytes,
    expected_code: str,
) -> None:
    """BOM, whitespace, duplicates, NaN, aliases, and noncanonical fail."""
    bundle = load_fixture("empty_inventory_bundle.json")
    ref, _ = make_ref(
        bundle,
        size_bytes=len(bad_raw),
        content_sha256=sha256_hex(bad_raw),
    )
    with pytest.raises(ClaimIntegrityError) as exc:
        await read_verified(ref, StreamReader(bad_raw))
    assert exc.value.reason_code == expected_code


def _assert_temp_parent_exists(storage_path: Path | None, root: Path) -> None:
    assert storage_path is not None
    assert storage_path.parent == root.resolve()
    assert storage_path.exists()


def _assert_no_temp_leftovers(root: Path) -> None:
    assert not list(root.glob("c3-verified-*.json"))


async def test_reader_integrity_streams_large_bundle_and_cleans(
    tmp_path: Path,
) -> None:
    """Large bundle spills to controlled temp file and cleans up on error."""
    bundle = make_large_bundle(claim_count=6)
    ref, raw = make_ref(bundle)
    assert len(raw) > 1024

    opts = ReadOptions(temp_dir=tmp_path, inline_memory_limit_bytes=512)
    with await read_verified(
        ref, StreamReader(raw, chunk_size=256), options=opts
    ) as verified:
        _assert_temp_parent_exists(verified.storage_path, tmp_path)
        assert verified.summary().checked_claim_count == 6
        assert verified.summary().supported_claim_count == 3
    _assert_no_temp_leftovers(tmp_path)

    tampered = raw[:-1] + (b"}" if raw[-1:] != b"}" else b" ")
    with pytest.raises(ClaimIntegrityError):
        await read_verified(
            ref, StreamReader(tampered, chunk_size=256), options=opts
        )
    _assert_no_temp_leftovers(tmp_path)

    with pytest.raises(ClaimTransportError):
        await read_verified(
            ref,
            StreamReader(raw, chunk_size=256, error_after=600),
            options=opts,
        )
    _assert_no_temp_leftovers(tmp_path)


async def test_stream_cancellation_cleans_temp_file(tmp_path: Path) -> None:
    """Mid-stream task cancellation removes the controlled temp file."""
    bundle = make_large_bundle(claim_count=6)
    ref, raw = make_ref(bundle)
    started = asyncio.Event()

    class _CancelReader(StreamReader):
        async def open_content(self, ref: EvidenceRef) -> AsyncIterator[bytes]:
            """Emit a partial chunk and wait until cancelled."""
            del ref
            yield raw[:600]
            started.set()
            await asyncio.sleep(5.0)

    task = asyncio.create_task(
        read_verified(
            ref,
            _CancelReader(raw),
            options=ReadOptions(
                temp_dir=tmp_path, inline_memory_limit_bytes=256
            ),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _assert_no_temp_leftovers(tmp_path)


def test_uri_request_and_envelope_guards() -> None:
    """Cover URI, request option, envelope, and draft extraction guards."""
    for bad_uri in (
        "phytomni://claim-evidence/a/b",
        "phytomni://claim-evidence/bad!id",
        "phytomni://claim-evidence/art-1#frag",
        "phytomni://claim-evidence/art-1?evil=1",
    ):
        with pytest.raises(ClaimTransportError):
            validate_mcp_resource_uri(bad_uri)
    assert (
        validate_verification_request_mapping(
            {"request_kind": "recheck", "recheck_of": "ver-1"}
        )["request_kind"]
        == "recheck"
    )
    bad_requests = (
        {"request_kind": "recheck", "recheck_of": "bad!"},
        {"request_kind": "recheck", "recheck_of": "ver-1", "mode": "all"},
        {"request_kind": "unknown"},
        {"request_kind": "initial", "mode": "bogus"},
        {"request_kind": "initial", "mode": "all", "recheck_of": "ver-1"},
        {"request_kind": "initial", "mode": "all", "targets": {"quotes": []}},
        {"request_kind": "initial", "mode": "all", "supplement": "yes"},
        {"request_kind": "initial", "mode": "selected", "targets": {}},
    )
    for bad_req in bad_requests:
        with pytest.raises(ValueError):
            validate_verification_request_mapping(bad_req)
    for bad_env in (
        {"schema_version": 2, "delivery_state": "ref"},
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "claim_evidence_ref": {},
        },
    ):
        with pytest.raises(ClaimIntegrityError):
            verify_inline_delivery(bad_env)
    for bad_ref_env in (
        {"schema_version": 2, "delivery_state": "inline"},
        {"schema_version": 2, "delivery_state": "reference", "bundle": {}},
    ):
        with pytest.raises(ClaimIntegrityError):
            extract_reference_from_delivery(bad_ref_env)
    assert extract_draft_verification_info(None) is None
    assert extract_draft_verification_info(
        SimpleNamespace(verification_binding={"delivery_state": "inline"})
    ) == {"delivery_state": "inline"}
    assert extract_draft_verification_info(
        SimpleNamespace(
            meta={"verification_binding": {"delivery_state": "inline"}}
        )
    ) == {"verification_binding": {"delivery_state": "inline"}}
    assert (
        extract_draft_verification_info(
            SimpleNamespace(message="Draft:\n{not-json")
        )
        is None
    )


def _assert_mutated_bundle_rejected(
    base_bundle: Mapping[str, Any], mutator: Any
) -> None:
    copy = json.loads(json.dumps(base_bundle))
    mutator(copy)
    bad_ref, bad_raw = make_ref(copy)
    with pytest.raises(ClaimIntegrityError):
        asyncio.run(read_verified(bad_ref, StreamReader(bad_raw)))


def test_bundle_invariant_and_temp_guards(tmp_path: Path) -> None:
    """Cover bundle invariant, unsupported reader, and symlink guards."""
    s5 = load_fixture("s5_contradict_and_unsupported_bundle.json")
    mutators: tuple[Any, ...] = (
        lambda b: b.update(parent_verification_id="ver-p"),
        lambda b: b.update(record_kind="bad"),
        lambda b: b.update(inventory_status="bad"),
        lambda b: b.update(verification_status="incomplete"),
        lambda b: b["claim_inventory"][0].update(in_target_scope=False),
        lambda b: b["claim_inventory"][0].update(check_status="incomplete"),
        lambda b: b["claim_inventory"][0]["occurrences"][0].update(end=999),
        lambda b: b["claim_inventory"][3]["occurrences"][0][
            "original_citations"
        ][0].update(relation="supports"),
        lambda b: b["claim_inventory"][3]["occurrences"][0][
            "original_citations"
        ][0].update(inaccessible_reason=None),
        lambda b: b["claim_inventory"][0].update(occurrences=[]),
        lambda b: b["claim_inventory"][1].update(has_conflict=True),
        lambda b: b["claim_evidence"][0].update(version_source=None),
        lambda b: b["claim_evidence"][0].update(version_byte_length=10),
        lambda b: b["claim_evidence"][0].update(claim_id="missing-claim"),
        lambda b: b["claim_evidence"][0].update(relation="bogus"),
        lambda b: b["claim_evidence"][3].update(doc_id="doc-bad"),
        lambda b: b["claim_evidence"][3]["associations"][0].update(
            source_scope="bad"
        ),
        lambda b: b["claim_evidence"][3]["associations"][0].update(
            occurrence_id="occ-missing"
        ),
        lambda b: b["claim_evidence"].append(dict(b["claim_evidence"][0])),
        lambda b: b["claim_evidence"].append(
            {
                **b["claim_evidence"][3],
                "claim_id": "claim-001",
                "text": b["claim_inventory"][0]["text"],
                "associations": [],
            }
        ),
        lambda b: b["claim_evidence"][0].update(snippet="x" * 281),
    )
    for mutator in mutators:
        _assert_mutated_bundle_rejected(s5, mutator)
    ref, raw = make_ref(load_fixture("empty_inventory_bundle.json"))
    with pytest.raises(ClaimTransportError):
        asyncio.run(read_verified(ref, cast(Any, object()), mode="page"))
    with pytest.raises(ClaimTransportError):
        asyncio.run(read_verified(ref, cast(Any, object()), mode="stream"))
    with pytest.raises(ClaimIntegrityError):
        asyncio.run(read_verified(cast(Any, "bad-ref"), StreamReader(raw)))
    link_dir, target_dir = tmp_path / "sym", tmp_path / "real"
    target_dir.mkdir()
    link_dir.symlink_to(target_dir)
    lref, lraw = make_ref(make_large_bundle(claim_count=4))
    with pytest.raises(ClaimTransportError):
        asyncio.run(
            read_verified(
                lref,
                StreamReader(lraw),
                options=ReadOptions(
                    temp_dir=link_dir, inline_memory_limit_bytes=128
                ),
            )
        )


async def test_stream_and_page_mismatch_branches() -> None:
    """Cover oversized/short/non-bytes stream and mismatched page errors."""
    bundle = load_fixture("s4_two_claims_same_doc_bundle.json")
    ref, raw = make_ref(bundle)

    class _BadChunkReader(StreamReader):
        async def open_content(self, ref: EvidenceRef) -> AsyncIterator[bytes]:
            """Emit a non-bytes chunk to exercise type rejection."""
            del ref
            yield cast(bytes, "not-bytes")

    with pytest.raises(ClaimIntegrityError):
        await read_verified(ref, _BadChunkReader(b""))

    with pytest.raises(ClaimIntegrityError):
        await read_verified(ref, StreamReader(raw + b"extra"))

    with pytest.raises(ClaimIntegrityError):
        await read_verified(ref, StreamReader(raw[:-2]))

    pages = build_s4_pages(bundle)
    bad_offset = dict(pages[("inventory", None, "cur-inv-1")])
    bad_offset["offset"] = 0
    bad_offset["page_sha256"] = sha256_hex(
        canonical_bytes(
            {k: v for k, v in bad_offset.items() if k != "page_sha256"}
        )
    )
    pages[("inventory", None, "cur-inv-1")] = bad_offset
    with pytest.raises(ClaimIntegrityError):
        await read_verified(ref, PagedReader(pages), mode="page")

    pages2 = build_s4_pages(bundle)
    bad_scope = dict(pages2[("inventory", None, "cur-inv-1")])
    bad_scope["total"] = 5
    bad_scope["next_cursor"] = "cur-x"
    bad_scope["page_sha256"] = sha256_hex(
        canonical_bytes(
            {k: v for k, v in bad_scope.items() if k != "page_sha256"}
        )
    )
    pages2[("inventory", None, "cur-inv-1")] = bad_scope
    with pytest.raises(ClaimIntegrityError):
        await read_verified(ref, PagedReader(pages2), mode="page")

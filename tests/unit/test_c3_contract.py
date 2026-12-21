# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for closed C3 claim-evidence v2 core contract models."""

from __future__ import annotations

import hashlib
import json
from typing import Any, cast

import pytest
from pydantic import ValidationError

from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    ClaimEvidenceContractError,
    LegacyUncollectedEnvelope,
    bundle_sha256,
    canonical_bundle_bytes,
    parse_bundle,
    validate_against_answer,
)

_ANSWER_TEXT = (
    "🌾OsSYN1 increases internode length [1]. "
    "OsSYN1 increases internode length [2]. "
    "OsSYN1 binds OsSYN9 promoter directly."
)
_ANSWER_SHA256 = hashlib.sha256(_ANSWER_TEXT.encode("utf-8")).hexdigest()
_HASH_V1 = "a" * 64


def _span(text: str, needle: str) -> tuple[int, int]:
    pos = text.index(needle)
    return pos, pos + len(needle)


def _occ(
    occ_id: str,
    quote: str,
    sec: str | None,
    cands: list[dict[str, Any]] | None = None,
    cits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    start, end = _span(_ANSWER_TEXT, quote)
    return {
        "occurrence_id": occ_id,
        "quote": quote,
        "context": _ANSWER_TEXT,
        "start": start,
        "end": end,
        "section_id": sec,
        "candidate_locators": cands or [],
        "original_citations": cits or [],
    }


def _claim(
    claim_id: str,
    text: str,
    quals: list[str],
    occs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "text": text,
        "qualifiers": quals,
        "in_target_scope": True,
        "scope_status": "in_scope",
        "check_status": "complete",
        "has_conflict": False,
        "incomplete_reason": None,
        "occurrences": occs,
    }


def _row(
    claim_id: str,
    text: str,
    relation: str,
    occ_id: str,
    **extra: Any,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "claim_id": claim_id,
        "text": text,
        "doc_id": None,
        "version": None,
        "version_source": None,
        "version_byte_length": None,
        "locator": None,
        "relation": relation,
        "snippet": None,
        "doc_title": None,
        "verification_origin": None,
        "associations": [
            {
                "occurrence_id": occ_id,
                "source_scope": extra.pop("scope", "same_round_other"),
            }
        ],
    }
    base.update(extra)
    return base


def _valid_v2_payload() -> dict[str, Any]:
    q1 = "OsSYN1 increases internode length [1]."
    q2 = "OsSYN1 increases internode length [2]."
    q3 = "OsSYN1 binds OsSYN9 promoter directly."
    t1 = "OsSYN1 increases internode length."
    t2 = "OsSYN1 suppresses elongation under salinity."
    t3 = "OsSYN1 binds OsSYN9 promoter directly."
    cand = {
        "doc_id": "doc-rice-001",
        "version": "v2025.04",
        "version_source": "upstream",
        "version_byte_length": None,
        "locator": "section:results#p1",
        "status": "candidate",
    }
    cit1 = {
        "citation_ref": "[1]",
        "doc_id": "doc-rice-001",
        "version": "v2025.04",
        "version_source": "upstream",
        "version_byte_length": None,
        "accessibility": "accessible",
        "inaccessible_reason": None,
        "relation": "supports",
    }
    cit2 = {
        "citation_ref": "[2]",
        "doc_id": "doc-rice-001",
        "version": "v2025.04",
        "version_source": "upstream",
        "version_byte_length": None,
        "accessibility": "inaccessible",
        "inaccessible_reason": "paywall_denied",
        "relation": None,
    }
    return {
        "schema_version": 2,
        "answer_identity": {
            "kind": "v2",
            "execution_id": "exec-001",
            "message_id": "msg-001",
            "output_revision": 1,
            "answer_sha256": _ANSWER_SHA256,
        },
        "verification_id": "ver-001",
        "record_kind": "initial",
        "parent_verification_id": None,
        "scope_summary": "all_key_claims",
        "material_summary": [
            {
                "doc_id": "doc-rice-001",
                "material_type": "paper",
                "source_channels": ["retrieval", "upload"],
                "acquisition_scope": "full_text",
                "version": "v2025.04",
                "version_source": "upstream",
                "version_byte_length": None,
            },
            {
                "doc_id": "doc-rice-002",
                "material_type": "preprint",
                "source_channels": ["retrieval"],
                "acquisition_scope": "excerpt",
                "version": _HASH_V1,
                "version_source": "content_hash",
                "version_byte_length": 4096,
            },
        ],
        "inventory_status": "complete",
        "verification_status": "complete",
        "incomplete_reason": None,
        "claim_count": 3,
        "row_count": 4,
        "claim_inventory": [
            _claim(
                "claim-001",
                t1,
                ["mild drought"],
                [
                    _occ("occ-001", q1, "sec-abstract", [cand], [cit1]),
                    _occ("occ-002", q2, "sec-body", [], [cit2]),
                ],
            ),
            _claim(
                "claim-002",
                t2,
                ["severe salinity"],
                [_occ("occ-003", q2, "sec-body")],
            ),
            _claim("claim-003", t3, [], [_occ("occ-004", q3, None)]),
        ],
        "claim_evidence": [
            _row(
                "claim-001",
                t1,
                "supports",
                "occ-001",
                scope="original_citation",
                doc_id="doc-rice-001",
                version="v2025.04",
                version_source="upstream",
                locator="section:results#p2",
                snippet="🌾" * 280,
                doc_title="Rice Growth Pathways",
                verification_origin="auto_suggested",
            ),
            _row(
                "claim-001",
                t1,
                "related_only",
                "occ-002",
                doc_id="doc-rice-001",
                version="v2025.04",
                version_source="upstream",
                locator="section:discussion#p4",
                snippet="Discussed internode traits broadly.",
                doc_title="Rice Growth Pathways",
                verification_origin="human_verified",
            ),
            _row(
                "claim-002",
                t2,
                "contradicts",
                "occ-003",
                doc_id="doc-rice-002",
                version=_HASH_V1,
                version_source="content_hash",
                version_byte_length=4096,
                locator="unlocated",
                snippet="No elongation suppression observed.",
                doc_title="Salinity Response Study",
                verification_origin="auto_suggested",
            ),
            _row("claim-003", t3, "unsupported", "occ-004"),
        ],
    }


def _to_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _assert_err(raw: bytes, reason: str, frag: str) -> None:
    with pytest.raises(ClaimEvidenceContractError) as exc_info:
        parse_bundle(raw)
    assert exc_info.value.reason_code == reason
    assert frag in exc_info.value.field_path


def _assert_mutation_err(mutate: Any, reason: str, frag: str) -> None:
    payload = _valid_v2_payload()
    mutate(payload)
    _assert_err(_to_bytes(payload), reason, frag)


def test_c3_invariants() -> None:
    """Validate S4/S5 preservation, round-trip, and core rejections."""
    bundle = parse_bundle(_to_bytes(_valid_v2_payload()))
    validate_against_answer(bundle, _ANSWER_TEXT)

    c1_rows = [r for r in bundle.claim_evidence if r.claim_id == "claim-001"]
    assert len(c1_rows) == 2
    assert {r.locator for r in c1_rows} == {
        "section:results#p2",
        "section:discussion#p4",
    }

    contra = next(
        r for r in bundle.claim_evidence if r.claim_id == "claim-002"
    )
    assert contra.relation == "contradicts"
    assert contra.locator == "unlocated"
    null_row = next(
        r for r in bundle.claim_evidence if r.claim_id == "claim-003"
    )
    assert null_row.doc_id is None
    assert null_row.version is None
    assert null_row.version_source is None
    assert null_row.version_byte_length is None
    assert null_row.locator is None
    assert null_row.snippet is None
    assert null_row.doc_title is None
    assert null_row.relation == "unsupported"

    canon = canonical_bundle_bytes(bundle)
    assert canon == canonical_bundle_bytes(parse_bundle(canon))
    assert bundle_sha256(bundle) == hashlib.sha256(canon).hexdigest()

    _assert_mutation_err(
        lambda p: (
            p["claim_evidence"].append(
                {**p["claim_evidence"][0], "relation": "contradicts"}
            ),
            p.update(row_count=5),
        ),
        "identifier_conflict",
        "claim_evidence[4]",
    )
    _assert_mutation_err(
        lambda p: p["claim_evidence"][0].update(claim_id="claim-999"),
        "invalid_format",
        "claim_evidence[0].claim_id",
    )
    _assert_mutation_err(
        lambda p: p["claim_evidence"][0]["associations"][0].update(
            occurrence_id="occ-999"
        ),
        "invalid_format",
        "claim_evidence[0].associations[0].occurrence_id",
    )
    for alias in ("claim_text", "doc_version", "evidence_excerpt"):
        _assert_mutation_err(
            lambda p, k=alias: p["claim_evidence"][0].update({k: "legacy"}),
            "invalid_format",
            f"claim_evidence[0].{alias}",
        )
    _assert_mutation_err(
        lambda p: p.update(claims=[]), "invalid_format", "claims"
    )
    dup_json = b'{"schema_version":2,"schema_version":2,"verification_id":"v"}'
    _assert_err(dup_json, "invalid_format", "bundle")


def test_c3_version_pairs_and_s6_boundary() -> None:
    """Reject half version pairs, bad hashes, and damaged not_collected."""
    cases: list[tuple[str, Any]] = [
        (
            "claim_evidence[0].version_source",
            lambda p: p["claim_evidence"][0].update(version_source=None),
        ),
        (
            "claim_evidence[0].version",
            lambda p: p["claim_evidence"][0].update(version=None),
        ),
        (
            "claim_evidence[2].version_byte_length",
            lambda p: p["claim_evidence"][2].update(version_byte_length=None),
        ),
        (
            "claim_evidence[0].version_byte_length",
            lambda p: p["claim_evidence"][0].update(version_byte_length=128),
        ),
        (
            "claim_evidence[2].version",
            lambda p: p["claim_evidence"][2].update(
                version="sha256:9f86d081884c"
            ),
        ),
        (
            "inventory_status",
            lambda p: p.update(inventory_status="not_collected"),
        ),
    ]
    for frag, mutate in cases:
        _assert_mutation_err(mutate, "invalid_format", frag)

    legacy = LegacyUncollectedEnvelope(
        status="unverified",
        reason="legacy_not_collected",
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2",
            answer_id="ans-legacy-1",
            answer_sha256=_ANSWER_SHA256,
        ),
        source_schema_version=1,
    )
    assert legacy.status == "unverified"
    assert legacy.reason == "legacy_not_collected"
    with pytest.raises(ValidationError):
        LegacyUncollectedEnvelope.model_validate(
            {
                "status": "unverified",
                "reason": "legacy_not_collected",
                "answer_identity": {
                    "kind": "non_v2",
                    "answer_id": "ans-1",
                    "answer_sha256": _ANSWER_SHA256,
                },
                "source_schema_version": 2,
            }
        )


def test_strict_json_and_format_rejections() -> None:
    """Reject BOM, NaN/Infinity, surrogates, v1, bool, and non-bytes."""
    valid_bytes = _to_bytes(_valid_v2_payload())
    for raw in (
        b"\xef\xbb\xbf" + valid_bytes,
        b'{"a":NaN}',
        b'{"a":Infinity}',
        b'{"a":"\\ud800"}',
        b"[]",
        b"",
    ):
        _assert_err(raw, "invalid_format", "bundle")

    with pytest.raises(ClaimEvidenceContractError) as non_bytes_err:
        parse_bundle(cast(Any, "not-bytes"))
    assert non_bytes_err.value.reason_code == "invalid_format"

    for ver in (1, True):
        _assert_mutation_err(
            lambda p, v=ver: p.update(schema_version=v),
            "invalid_format",
            "schema_version",
        )
    _assert_mutation_err(
        lambda p: p.update({"BAD/KEY": 1}), "invalid_format", "<key>"
    )


def test_cross_row_conflicts_and_counts() -> None:
    """Reject text mismatch, duplicate IDs, and unsupported coexistence."""
    _assert_mutation_err(
        lambda p: p["claim_evidence"][0].update(text="Different wording."),
        "identifier_conflict",
        "claim_evidence[0].text",
    )

    def _dup_claim(p: dict[str, Any]) -> None:
        cloned = json.loads(json.dumps(p["claim_inventory"][0]))
        cloned["occurrences"][0]["occurrence_id"] = "occ-new-1"
        cloned["occurrences"][1]["occurrence_id"] = "occ-new-2"
        p["claim_inventory"].append(cloned)
        p["claim_count"] = 4

    _assert_mutation_err(
        _dup_claim, "identifier_conflict", "claim_inventory[3].claim_id"
    )
    _assert_mutation_err(
        lambda p: p["claim_inventory"][1]["occurrences"][0].update(
            occurrence_id="occ-001"
        ),
        "identifier_conflict",
        "claim_inventory[1].occurrences[0].occurrence_id",
    )

    extra_lit = _row(
        "claim-003",
        "OsSYN1 binds OsSYN9 promoter directly.",
        "supports",
        "occ-004",
        doc_id="doc-rice-001",
        version="v2025.04",
        version_source="upstream",
        locator="section:results#p9",
    )
    for swap in (False, True):

        def _coexist(p: dict[str, Any], do_swap: bool = swap) -> None:
            p["claim_evidence"].append(extra_lit)
            if do_swap:
                p["claim_evidence"][3], p["claim_evidence"][4] = (
                    p["claim_evidence"][4],
                    p["claim_evidence"][3],
                )
            p["row_count"] = 5

        _assert_mutation_err(
            _coexist, "identifier_conflict", "claim_evidence[4].relation"
        )

    _assert_mutation_err(
        lambda p: (
            p["claim_evidence"].append(dict(p["claim_evidence"][3])),
            p.update(row_count=5),
        ),
        "identifier_conflict",
        "claim_evidence[4]",
    )
    _assert_mutation_err(
        lambda p: p["material_summary"].append(dict(p["material_summary"][0])),
        "identifier_conflict",
        "material_summary[2]",
    )
    _assert_mutation_err(
        lambda p: p["claim_evidence"][0]["associations"].append(
            dict(p["claim_evidence"][0]["associations"][0])
        ),
        "identifier_conflict",
        "claim_evidence[0].associations[1]",
    )


def test_unsupported_fields_conflicts_and_limits() -> None:
    """Reject bad unsupported fields, counts, snippets, and conflict flags."""
    for field, val in (
        ("snippet", "nope"),
        ("doc_title", "Title"),
        ("locator", "unlocated"),
        ("doc_id", "doc-rice-001"),
    ):
        _assert_mutation_err(
            lambda p, f=field, v=val: p["claim_evidence"][3].update({f: v}),
            "invalid_format",
            f"claim_evidence[3].{field}",
        )
    for key in ("claim_count", "row_count"):
        _assert_mutation_err(
            lambda p, k=key: p.update({k: 99}), "invalid_format", key
        )
    _assert_mutation_err(
        lambda p: p["claim_inventory"][0]["occurrences"][0][
            "candidate_locators"
        ][0].update(relation="supports"),
        "invalid_format",
        "claim_inventory[0].occurrences[0].candidate_locators[0].relation",
    )
    _assert_mutation_err(
        lambda p: p["claim_evidence"][0].update(snippet="🌾" * 281),
        "invalid_format",
        "claim_evidence[0].snippet",
    )
    null_ver = _valid_v2_payload()
    null_ver["claim_evidence"][0].update(
        version=None, version_source=None, version_byte_length=None
    )
    assert parse_bundle(_to_bytes(null_ver)).claim_evidence[0].version is None

    _assert_mutation_err(
        lambda p: p["claim_inventory"][0].update(has_conflict=True),
        "invalid_format",
        "claim_inventory[0].has_conflict",
    )
    ok_conflict = _valid_v2_payload()
    ok_conflict["claim_inventory"][0]["has_conflict"] = True
    ok_conflict["claim_evidence"][1]["relation"] = "contradicts"
    assert parse_bundle(_to_bytes(ok_conflict)).claim_inventory[0].has_conflict

    # Required wire keys cannot be omitted.
    _assert_mutation_err(
        lambda p: p["claim_evidence"][0].pop("associations"),
        "invalid_format",
        "claim_evidence[0].associations",
    )
    _assert_mutation_err(
        lambda p: p["answer_identity"].pop("kind"),
        "invalid_format",
        "answer_identity",
    )

    # Finding 1: unsupported requires claim.check_status == "complete";
    # non-checkable/unrequested/out-of-scope claims reject literature rows.
    for bad_status, extra in (
        ("not_requested", {}),
        (
            "out_of_scope",
            {"in_target_scope": False, "scope_status": "out_of_scope"},
        ),
        ("running", {}),
        ("incomplete", {"incomplete_reason": "timeout"}),
        ("no_checkable_material", {}),
    ):
        _assert_mutation_err(
            lambda p, st=bad_status, ex=extra: p["claim_inventory"][2].update(
                check_status=st, **ex
            ),
            "invalid_format",
            "claim_evidence[3].relation",
        )
    for lit_blocked, extra in (
        ("not_requested", {}),
        (
            "out_of_scope",
            {"in_target_scope": False, "scope_status": "out_of_scope"},
        ),
        ("no_checkable_material", {}),
    ):
        _assert_mutation_err(
            lambda p, st=lit_blocked, ex=extra: p["claim_inventory"][0].update(
                check_status=st, **ex
            ),
            "invalid_format",
            "claim_evidence[0].relation",
        )


def test_identity_branches_and_status_rules() -> None:
    """Enforce discriminated answer identity and status combinations."""
    _assert_mutation_err(
        lambda p: p["answer_identity"].update(answer_id="ans-1"),
        "invalid_format",
        "answer_identity",
    )
    non_v2 = _valid_v2_payload()
    non_v2["answer_identity"] = {
        "kind": "non_v2",
        "answer_id": "ans-001",
        "answer_sha256": _ANSWER_SHA256,
    }
    validate_against_answer(parse_bundle(_to_bytes(non_v2)), _ANSWER_TEXT)
    bad_non_v2 = json.loads(json.dumps(non_v2))
    bad_non_v2["answer_identity"]["execution_id"] = "exec-001"
    _assert_err(_to_bytes(bad_non_v2), "invalid_format", "answer_identity")

    supp = _valid_v2_payload()
    supp["record_kind"] = "supplement"
    supp["verification_id"] = "ver-002"
    supp["parent_verification_id"] = "ver-001"
    supp["claim_inventory"][0]["parent_binding"] = {
        "parent_claim_id": "claim-001",
        "selected_occurrence_ids": ["occ-001"],
        "answer_sha256": _ANSWER_SHA256,
    }
    supp["claim_evidence"][0]["associations"][0]["source_scope"] = "supplement"
    assert parse_bundle(_to_bytes(supp)).parent_verification_id == "ver-001"

    cases: list[tuple[str, str, Any]] = [
        (
            "parent_verification_id",
            "invalid_format",
            lambda p: p.update(parent_verification_id="ver-000"),
        ),
        (
            "parent_verification_id",
            "invalid_format",
            lambda p: p.update(record_kind="recheck"),
        ),
        (
            "parent_verification_id",
            "identifier_conflict",
            lambda p: p.update(
                record_kind="supplement",
                parent_verification_id=p["verification_id"],
            ),
        ),
        (
            "incomplete_reason",
            "invalid_format",
            lambda p: p.update(verification_status="incomplete"),
        ),
        (
            "incomplete_reason",
            "invalid_format",
            lambda p: p.update(incomplete_reason="unexpected"),
        ),
        (
            "claim_evidence[0].associations[0].source_scope",
            "invalid_format",
            lambda p: p["claim_evidence"][0]["associations"][0].update(
                source_scope="supplement"
            ),
        ),
        (
            "claim_inventory[0].parent_binding",
            "invalid_format",
            lambda p: p["claim_inventory"][0].update(
                parent_binding={
                    "parent_claim_id": "c0",
                    "selected_occurrence_ids": ["o0"],
                    "answer_sha256": _ANSWER_SHA256,
                }
            ),
        ),
        (
            "claim_inventory[0].scope_status",
            "invalid_format",
            lambda p: p["claim_inventory"][0].update(
                scope_status="out_of_scope"
            ),
        ),
        (
            "claim_inventory[0].check_status",
            "invalid_format",
            lambda p: p["claim_inventory"][0].update(
                in_target_scope=False, scope_status="out_of_scope"
            ),
        ),
        (
            "claim_inventory[0].check_status",
            "invalid_format",
            lambda p: p["claim_inventory"][0].update(
                check_status="out_of_scope"
            ),
        ),
        (
            "claim_inventory[0].incomplete_reason",
            "invalid_format",
            lambda p: p["claim_inventory"][0].update(
                check_status="incomplete"
            ),
        ),
        (
            "claim_inventory[0].incomplete_reason",
            "invalid_format",
            lambda p: p["claim_inventory"][0].update(incomplete_reason="bad"),
        ),
        (
            "material_summary[0].source_channels[1]",
            "identifier_conflict",
            lambda p: p["material_summary"][0].update(
                source_channels=["retrieval", "retrieval"]
            ),
        ),
    ]
    for frag, reason, mutate in cases:
        _assert_mutation_err(mutate, reason, frag)


def test_citations_spans_and_answer_validation() -> None:
    """Validate citation states, code-point spans, and answer digests."""
    cases: list[tuple[str, str, Any]] = [
        (
            "original_citations[0].relation",
            "invalid_format",
            lambda p: p["claim_inventory"][0]["occurrences"][1][
                "original_citations"
            ][0].update(relation="supports"),
        ),
        (
            "original_citations[0].inaccessible_reason",
            "invalid_format",
            lambda p: p["claim_inventory"][0]["occurrences"][0][
                "original_citations"
            ][0].update(inaccessible_reason="unexpected"),
        ),
        (
            "original_citations[0].inaccessible_reason",
            "invalid_format",
            lambda p: p["claim_inventory"][0]["occurrences"][1][
                "original_citations"
            ][0].update(
                accessibility="transient_failure", inaccessible_reason=None
            ),
        ),
        (
            "original_citations[0].inaccessible_reason",
            "invalid_format",
            lambda p: p["claim_inventory"][0]["occurrences"][1][
                "original_citations"
            ][0].update(accessibility="unattempted"),
        ),
        (
            "original_citations[1]",
            "identifier_conflict",
            lambda p: p["claim_inventory"][0]["occurrences"][0][
                "original_citations"
            ].append(
                dict(
                    p["claim_inventory"][0]["occurrences"][0][
                        "original_citations"
                    ][0]
                )
            ),
        ),
        (
            "occurrences[0].end",
            "invalid_format",
            lambda p: p["claim_inventory"][0]["occurrences"][0].update(
                start=50, end=10
            ),
        ),
        (
            "occurrences[0].quote",
            "invalid_format",
            lambda p: p["claim_inventory"][0]["occurrences"][0].update(
                end=p["claim_inventory"][0]["occurrences"][0]["end"] + 1
            ),
        ),
        (
            "claim_evidence",
            "invalid_format",
            lambda p: p.update(claim_evidence="not-a-list"),
        ),
        (
            "scope_summary",
            "invalid_format",
            lambda p: p.update(scope_summary="   "),
        ),
        (
            "claim_evidence[0].doc_id",
            "invalid_format",
            lambda p: p["claim_evidence"][0].update(doc_id=" doc-rice-001 "),
        ),
    ]
    for frag, reason, mutate in cases:
        _assert_mutation_err(mutate, reason, frag)

    empty_nc = _valid_v2_payload()
    empty_nc.update(
        inventory_status="not_collected",
        verification_status="not_requested",
        claim_inventory=[],
        claim_evidence=[],
        claim_count=0,
        row_count=0,
    )
    assert parse_bundle(_to_bytes(empty_nc)).claim_count == 0

    bundle = parse_bundle(_to_bytes(_valid_v2_payload()))
    for bad_text, frag in (
        (cast(Any, 123), "answer_text"),
        ("\ud800", "answer_text"),
        (_ANSWER_TEXT + "!", "answer_identity.answer_sha256"),
    ):
        with pytest.raises(ClaimEvidenceContractError) as err:
            validate_against_answer(bundle, bad_text)
        assert err.value.reason_code == "invalid_format"
        assert err.value.field_path == frag

    for alt_text, frag in (
        ("x" + _ANSWER_TEXT[:-1], "claim_inventory[0].occurrences[0].quote"),
        ("abc", "claim_inventory[0].occurrences[0].end"),
    ):
        alt = _valid_v2_payload()
        alt["answer_identity"]["answer_sha256"] = hashlib.sha256(
            alt_text.encode("utf-8")
        ).hexdigest()
        with pytest.raises(ClaimEvidenceContractError) as err:
            validate_against_answer(parse_bundle(_to_bytes(alt)), alt_text)
        assert err.value.field_path == frag

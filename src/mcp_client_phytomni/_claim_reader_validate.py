# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Bundle invariants, summary counting, and origin/URI guards for C3 v2."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Final
from urllib.parse import urlsplit

from ._claim_reader_models import (
    ID_RE,
    MAX_SNIPPET_CODE_POINTS,
    MCP_URI_HOST,
    MCP_URI_SCHEME,
    AnswerIdentity,
    ClaimIntegrityError,
    ClaimTransportError,
    ExpectedBundleMeta,
    VerificationSummary,
    load_strict_json_bytes,
    opt_non_blank,
    reject_legacy_aliases,
    req_id,
    req_list,
    req_mapping,
    req_non_blank,
    req_non_neg_int,
    req_pos_int,
    req_schema_v2,
    req_sha256,
)

_VERSION_SOURCES: Final[frozenset[str]] = frozenset(
    {"upstream", "content_hash"}
)
_RELATIONS: Final[frozenset[str]] = frozenset(
    {"supports", "contradicts", "related_only", "unsupported"}
)
_INVENTORY_STATUSES: Final[frozenset[str]] = frozenset(
    {"complete", "incomplete", "not_collected"}
)
_VERIFICATION_STATUSES: Final[frozenset[str]] = frozenset(
    {"not_requested", "running", "complete", "incomplete"}
)
_CHECK_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "complete",
        "incomplete",
        "no_checkable_material",
        "not_requested",
        "out_of_scope",
        "running",
    }
)
_SOURCE_SCOPES: Final[frozenset[str]] = frozenset(
    {"original_citation", "same_round_other", "supplement"}
)
_ACCESSIBILITIES: Final[frozenset[str]] = frozenset(
    {"accessible", "inaccessible", "unattempted", "transient_failure"}
)
_RECORD_KINDS: Final[frozenset[str]] = frozenset(
    {"initial", "supplement", "recheck"}
)
BUNDLE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "answer_identity",
        "claim_count",
        "claim_evidence",
        "claim_inventory",
        "incomplete_reason",
        "inventory_status",
        "material_summary",
        "parent_verification_id",
        "record_kind",
        "row_count",
        "schema_version",
        "scope_summary",
        "verification_id",
        "verification_status",
    }
)
_VALID_MCP_QUERIES: Final[frozenset[str]] = frozenset(
    {"view", "claim_id", "cursor", "page_size"}
)
_DEFAULT_PORTS: Final[dict[str, int]] = {"http": 80, "https": 443}
_UNSUPPORTED_NULL_KEYS: Final[tuple[str, ...]] = (
    "doc_id",
    "doc_title",
    "locator",
    "snippet",
    "version",
    "version_byte_length",
    "version_source",
)


def _effective_port(scheme: str, port: int | None) -> int | None:
    return port if port is not None else _DEFAULT_PORTS.get(scheme)


def validate_same_origin_url(base_url: str, target_url: str) -> str:
    """Ensure ``target_url`` matches ``base_url`` scheme, host, and port."""
    base = urlsplit(base_url)
    target = urlsplit(target_url)
    if base.scheme not in ("http", "https") or not base.hostname:
        raise ClaimTransportError("invalid_base_url")
    if target.scheme not in ("http", "https") or not target.hostname:
        raise ClaimTransportError("external_url_rejected")
    if target.username is not None or target.password is not None:
        raise ClaimTransportError("external_url_rejected")
    same_origin = (
        target.scheme.lower() == base.scheme.lower()
        and target.hostname.lower() == base.hostname.lower()
        and _effective_port(target.scheme.lower(), target.port)
        == _effective_port(base.scheme.lower(), base.port)
    )
    if not same_origin:
        raise ClaimTransportError("external_url_rejected")
    return target_url


def validate_mcp_resource_uri(
    uri: str, expected_artifact_id: str | None = None
) -> str:
    """Validate one ``phytomni://claim-evidence/{id}`` resource URI."""
    parsed = urlsplit(uri)
    if parsed.scheme != MCP_URI_SCHEME or parsed.netloc != MCP_URI_HOST:
        raise ClaimTransportError("invalid_mcp_resource_uri")
    if parsed.fragment or not parsed.path.startswith("/"):
        raise ClaimTransportError("invalid_mcp_resource_uri")
    if parsed.path.count("/") != 1:
        raise ClaimTransportError("invalid_mcp_resource_uri")
    artifact_id = parsed.path[1:]
    if not ID_RE.fullmatch(artifact_id):
        raise ClaimTransportError("invalid_mcp_resource_uri")
    if expected_artifact_id is not None and artifact_id != (
        expected_artifact_id
    ):
        raise ClaimTransportError("mcp_resource_uri_mismatch")
    if parsed.query:
        for part in parsed.query.split("&"):
            if part.split("=", maxsplit=1)[0] not in _VALID_MCP_QUERIES:
                raise ClaimTransportError("invalid_mcp_resource_uri")
    return artifact_id


def validate_verification_request_mapping(
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate an explicit structured verification option mapping."""
    if not isinstance(raw, Mapping):
        raise ValueError("verification must be a mapping")
    reject_legacy_aliases(raw)
    kind = raw.get("request_kind")
    if kind == "recheck":
        return _validate_recheck_request(raw)
    if kind != "initial":
        raise ValueError("request_kind must be 'initial' or 'recheck'")
    return _validate_initial_request(raw)


def _validate_recheck_request(raw: Mapping[str, Any]) -> dict[str, Any]:
    if any(raw.get(k) is not None for k in ("mode", "targets", "supplement")):
        raise ValueError("recheck cannot combine with mode or targets")
    recheck_of = raw.get("recheck_of")
    if not isinstance(recheck_of, str) or not ID_RE.fullmatch(recheck_of):
        raise ValueError("recheck_of must be a valid verification id")
    return {"request_kind": "recheck", "recheck_of": recheck_of}


def _validate_initial_request(raw: Mapping[str, Any]) -> dict[str, Any]:
    mode = raw.get("mode")
    if mode not in ("auto", "all", "selected"):
        raise ValueError("mode must be 'auto', 'all', or 'selected'")
    if raw.get("recheck_of") is not None:
        raise ValueError("initial request cannot set recheck_of")
    targets = raw.get("targets")
    if mode == "selected":
        if not isinstance(targets, Mapping) or not any(
            bool(targets.get(k))
            for k in ("section_ids", "quotes", "claim_ids")
        ):
            raise ValueError("selected mode requires non-empty targets")
    elif targets is not None:
        raise ValueError("targets are allowed only when mode='selected'")
    out: dict[str, Any] = {"request_kind": "initial", "mode": mode}
    if targets is not None:
        out["targets"] = {
            k: list(targets[k])
            for k in ("section_ids", "quotes", "claim_ids")
            if targets.get(k)
        }
    supplement = raw.get("supplement")
    if supplement is not None:
        if not isinstance(supplement, bool):
            raise ValueError("supplement must be a boolean")
        out["supplement"] = supplement
    return out


def _check_version_triplet(item: Mapping[str, Any]) -> None:
    version = item.get("version")
    source = item.get("version_source")
    byte_len = item.get("version_byte_length")
    if (version is None) != (source is None):
        raise ClaimIntegrityError("invalid_version_pair")
    if source is not None and source not in _VERSION_SOURCES:
        raise ClaimIntegrityError("invalid_version_source")
    if source == "content_hash":
        req_sha256(version, "version")
        req_pos_int(byte_len, "version_byte_length")
    elif byte_len is not None:
        raise ClaimIntegrityError("invalid_version_byte_length")


def _validate_occurrence(occ: Mapping[str, Any]) -> set[str]:
    oid = req_id(occ.get("occurrence_id"), "occurrence_id")
    quote = occ.get("quote")
    if not isinstance(quote, str) or not quote:
        raise ClaimIntegrityError("invalid_quote")
    start = req_non_neg_int(occ.get("start"), "start")
    end = req_pos_int(occ.get("end"), "end")
    if end <= start or len(quote) != end - start:
        raise ClaimIntegrityError("invalid_occurrence_span")
    for cit in req_list(occ.get("original_citations"), "original_citations"):
        entry = req_mapping(cit, "invalid_original_citation")
        _check_version_triplet(entry)
        acc = entry.get("accessibility")
        if acc not in _ACCESSIBILITIES:
            raise ClaimIntegrityError("invalid_accessibility")
        if acc != "accessible" and entry.get("relation") is not None:
            raise ClaimIntegrityError("invalid_citation_relation")
        if acc in ("inaccessible", "transient_failure"):
            req_non_blank(
                entry.get("inaccessible_reason"), "inaccessible_reason"
            )
    return {oid}


def _validate_claim_item(
    item: Mapping[str, Any],
    seen_claims: set[str],
    seen_occs: set[str],
    *,
    record_kind: str | None = None,
) -> tuple[str, str, set[str]]:
    cid = req_id(item.get("claim_id"), "claim_id")
    if cid in seen_claims:
        raise ClaimIntegrityError("duplicate_claim_id")
    seen_claims.add(cid)
    if record_kind == "initial" and item.get("parent_binding") is not None:
        raise ClaimIntegrityError("invalid_parent_binding")
    text = req_non_blank(item.get("text"), "claim_text")
    in_scope = item.get("in_target_scope")
    scope = item.get("scope_status")
    status = item.get("check_status")
    if not isinstance(in_scope, bool) or scope not in (
        "in_scope",
        "out_of_scope",
    ):
        raise ClaimIntegrityError("invalid_scope_status")
    if in_scope != (scope == "in_scope"):
        raise ClaimIntegrityError("invalid_scope_status")
    if status not in _CHECK_STATUSES or (scope == "out_of_scope") != (
        status == "out_of_scope"
    ):
        raise ClaimIntegrityError("invalid_check_status")
    if not isinstance(item.get("has_conflict"), bool):
        raise ClaimIntegrityError("invalid_has_conflict")
    if status == "incomplete":
        req_non_blank(item.get("incomplete_reason"), "incomplete_reason")
    occs = req_list(item.get("occurrences"), "occurrences")
    if not occs:
        raise ClaimIntegrityError("empty_occurrences")
    item_occs: set[str] = set()
    for raw_occ in occs:
        oids = _validate_occurrence(req_mapping(raw_occ, "invalid_occ"))
        if oids & seen_occs:
            raise ClaimIntegrityError("duplicate_occurrence_id")
        seen_occs.update(oids)
        item_occs.update(oids)
    return cid, text, item_occs


def _validate_associations(
    row: Mapping[str, Any],
    allowed_occs: set[str],
    *,
    record_kind: str | None = None,
) -> None:
    for assoc in req_list(row.get("associations"), "associations"):
        entry = req_mapping(assoc, "invalid_association")
        source_scope = entry.get("source_scope")
        if source_scope not in _SOURCE_SCOPES or (
            record_kind == "initial" and source_scope == "supplement"
        ):
            raise ClaimIntegrityError("invalid_source_scope")
        occ_id = entry.get("occurrence_id")
        if occ_id is not None and occ_id not in allowed_occs:
            raise ClaimIntegrityError("orphan_occurrence_id")


def _validate_evidence_row(
    row: Mapping[str, Any],
    claims: Mapping[str, tuple[str, str, set[str]]],
    seen_keys: set[tuple[Any, ...]],
    rels_by_claim: dict[str, set[str]],
    *,
    record_kind: str | None = None,
) -> None:
    cid = req_id(row.get("claim_id"), "claim_id")
    if cid not in claims:
        raise ClaimIntegrityError("orphan_claim_id")
    claim_text, check_status, allowed_occs = claims[cid]
    if row.get("text") != claim_text:
        raise ClaimIntegrityError("claim_text_mismatch")
    if check_status in (
        "no_checkable_material",
        "not_requested",
        "out_of_scope",
    ):
        raise ClaimIntegrityError("evidence_on_noncheckable_claim")
    relation = row.get("relation")
    if relation not in _RELATIONS:
        raise ClaimIntegrityError("invalid_relation")
    _check_relation_shape(row, relation, check_status)
    row_key = (cid, row.get("doc_id"), row.get("version"), row.get("locator"))
    if row_key in seen_keys:
        raise ClaimIntegrityError("duplicate_evidence_key")
    seen_keys.add(row_key)
    rels = rels_by_claim.setdefault(cid, set())
    if (relation == "unsupported" and rels) or (
        relation != "unsupported" and "unsupported" in rels
    ):
        raise ClaimIntegrityError("unsupported_conflict")
    rels.add(relation)
    _validate_associations(row, allowed_occs, record_kind=record_kind)


def _check_relation_shape(
    row: Mapping[str, Any], relation: str, check_status: str
) -> None:
    if relation == "unsupported":
        if check_status != "complete":
            raise ClaimIntegrityError("unsupported_on_incomplete")
        if any(row.get(key) is not None for key in _UNSUPPORTED_NULL_KEYS):
            raise ClaimIntegrityError("unsupported_with_doc")
        return
    req_non_blank(row.get("doc_id"), "doc_id")
    req_non_blank(row.get("locator"), "locator")
    _check_version_triplet(row)
    snip = row.get("snippet")
    if snip is not None and (
        not isinstance(snip, str) or len(snip) > MAX_SNIPPET_CODE_POINTS
    ):
        raise ClaimIntegrityError("invalid_snippet")


def validate_two_tables(
    inventory: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    record_kind: str | None = None,
) -> None:
    """Enforce uniqueness, foreign keys, and conflict invariants."""
    seen_claims: set[str] = set()
    seen_occs: set[str] = set()
    claims: dict[str, tuple[str, str, set[str]]] = {}
    for item in inventory:
        cid, text, item_occs = _validate_claim_item(
            item, seen_claims, seen_occs, record_kind=record_kind
        )
        claims[cid] = (text, str(item["check_status"]), item_occs)
    seen_keys: set[tuple[Any, ...]] = set()
    rels_by_claim: dict[str, set[str]] = {}
    for row in evidence:
        _validate_evidence_row(
            row, claims, seen_keys, rels_by_claim, record_kind=record_kind
        )
    for item in inventory:
        if item["has_conflict"]:
            rels = rels_by_claim.get(str(item["claim_id"]), set())
            if not {"supports", "contradicts"}.issubset(rels):
                raise ClaimIntegrityError("invalid_has_conflict")


def _validate_bundle_header(
    data: Mapping[str, Any], expected: ExpectedBundleMeta
) -> None:
    if set(data) != BUNDLE_KEYS:
        raise ClaimIntegrityError("invalid_bundle_keys")
    req_schema_v2(data.get("schema_version"))
    identity = AnswerIdentity.from_mapping(data.get("answer_identity"))
    if (
        expected.answer_identity is not None
        and identity != expected.answer_identity
    ):
        raise ClaimIntegrityError("answer_identity_mismatch")
    ver_id = req_id(data.get("verification_id"), "verification_id")
    if expected.verification_id is not None and (
        ver_id != expected.verification_id
    ):
        raise ClaimIntegrityError("verification_id_mismatch")
    kind = data.get("record_kind")
    if kind not in _RECORD_KINDS:
        raise ClaimIntegrityError("invalid_record_kind")
    raw_parent = data.get("parent_verification_id")
    if kind == "initial":
        if raw_parent is not None:
            raise ClaimIntegrityError("invalid_parent_verification_id")
    else:
        parent_id = req_id(raw_parent, "parent_verification_id")
        if parent_id == ver_id:
            raise ClaimIntegrityError("invalid_parent_verification_id")
    inv_status = data.get("inventory_status")
    ver_status = data.get("verification_status")
    if inv_status not in _INVENTORY_STATUSES:
        raise ClaimIntegrityError("invalid_inventory_status")
    if ver_status not in _VERIFICATION_STATUSES:
        raise ClaimIntegrityError("invalid_verification_status")
    inc_reason = opt_non_blank(
        data.get("incomplete_reason"), "incomplete_reason"
    )
    if (inv_status == "incomplete" or ver_status == "incomplete") and (
        inc_reason is None
    ):
        raise ClaimIntegrityError("missing_incomplete_reason")


def validate_bundle_dict(
    parsed: Any, expected: ExpectedBundleMeta
) -> tuple[dict[str, Any], VerificationSummary]:
    """Validate a decoded C3 v2 bundle mapping against expected metadata."""
    data = req_mapping(parsed, "invalid_bundle")
    reject_legacy_aliases(data)
    _validate_bundle_header(data, expected)
    claim_count = req_non_neg_int(data.get("claim_count"), "claim_count")
    row_count = req_non_neg_int(data.get("row_count"), "row_count")
    inv = [
        dict(req_mapping(it, "invalid_claim_item"))
        for it in req_list(data.get("claim_inventory"), "claim_inventory")
    ]
    ev = [
        dict(req_mapping(it, "invalid_evidence_row"))
        for it in req_list(data.get("claim_evidence"), "claim_evidence")
    ]
    if claim_count != len(inv) or claim_count != expected.claim_count:
        raise ClaimIntegrityError("claim_count_mismatch")
    if row_count != len(ev) or row_count != expected.row_count:
        raise ClaimIntegrityError("row_count_mismatch")
    validate_two_tables(inv, ev, record_kind=str(data["record_kind"]))
    summary = summarize_bundle(data, delivery_state=expected.delivery_state)
    return dict(data), summary


def summarize_bundle(
    bundle: Mapping[str, Any], *, delivery_state: str
) -> VerificationSummary:
    """Compute checked vs supported counts without collapsing dimensions."""
    inv = bundle.get("claim_inventory") or ()
    ev = bundle.get("claim_evidence") or ()
    rels_by_claim: dict[str, set[str]] = {}
    for row in ev:
        rels_by_claim.setdefault(str(row["claim_id"]), set()).add(
            str(row["relation"])
        )
    inaccessible = sum(
        1
        for item in inv
        for occ in item.get("occurrences", ())
        for cit in occ.get("original_citations", ())
        if cit.get("accessibility") == "inaccessible"
    )
    related_only = sum(
        1
        for rels in rels_by_claim.values()
        if "related_only" in rels
        and "supports" not in rels
        and "contradicts" not in rels
    )
    return VerificationSummary(
        delivery_state=delivery_state,
        inventory_status=str(bundle.get("inventory_status", "not_collected")),
        verification_status=str(
            bundle.get("verification_status", "not_requested")
        ),
        incomplete_reason=bundle.get("incomplete_reason"),
        claim_count=int(bundle.get("claim_count", len(inv))),
        row_count=int(bundle.get("row_count", len(ev))),
        checked_claim_count=sum(
            1 for item in inv if item.get("check_status") == "complete"
        ),
        supported_claim_count=sum(
            1 for rels in rels_by_claim.values() if "supports" in rels
        ),
        contradicted_claim_count=sum(
            1 for rels in rels_by_claim.values() if "contradicts" in rels
        ),
        conflict_claim_count=sum(
            1 for item in inv if item.get("has_conflict") is True
        ),
        related_only_claim_count=related_only,
        unsupported_claim_count=sum(
            1 for rels in rels_by_claim.values() if "unsupported" in rels
        ),
        inaccessible_citation_count=inaccessible,
        no_checkable_material_count=sum(
            1
            for item in inv
            if item.get("check_status") == "no_checkable_material"
        ),
        incomplete_claim_count=sum(
            1 for item in inv if item.get("check_status") == "incomplete"
        ),
        out_of_scope_claim_count=sum(
            1 for item in inv if item.get("check_status") == "out_of_scope"
        ),
        not_requested_claim_count=sum(
            1 for item in inv if item.get("check_status") == "not_requested"
        ),
    )


def verify_canonical_bundle_bytes(
    raw: bytes, expected: ExpectedBundleMeta
) -> tuple[dict[str, Any], VerificationSummary]:
    """Verify exact byte length, SHA-256 digest, canonical JSON, and rows."""
    if len(raw) != expected.size_bytes:
        raise ClaimIntegrityError("size_bytes_mismatch")
    if hashlib.sha256(raw).hexdigest() != expected.content_sha256:
        raise ClaimIntegrityError("content_sha256_mismatch")
    parsed = load_strict_json_bytes(raw)
    return validate_bundle_dict(parsed, expected)

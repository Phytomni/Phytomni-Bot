# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Contract-pack tests for docs/contracts/claim-evidence/v2 (C3 v2 Draft)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError
from scripts.contract_manifest import check_manifest
from scripts.export_contract_schemas import REGISTRY
from scripts.export_contract_schemas import main as export_main
from tests.unit.test_public_docs_boundary import (
    ACCEPTANCE_ID as ACCEPTANCE_ID_RE,
)
from tests.unit.test_public_docs_boundary import (
    FORBIDDEN_MARKERS,
)
from tests.unit.test_public_docs_boundary import (
    INTERNAL_HANDOFF_TICKET_ID as INTERNAL_TICKET_RE,
)

from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    load_strict_json_bytes,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimEvidenceContractError,
    ClaimEvidenceContractV2Schema,
    ClaimEvidenceDeliveryEnvelope,
    ClaimExportClaimLine,
    ClaimExportEndLine,
    ClaimExportEvidenceLine,
    ClaimExportHeaderLine,
    ClaimExportLine,
    EvidencePage,
    EvidenceRef,
    LegacyUncollectedEnvelope,
    ReviewVerificationBinding,
    VerificationRequest,
    ViewRenewalResult,
    bundle_sha256,
    canonical_bundle_bytes,
    parse_bundle,
    validate_against_answer,
)

pytestmark = pytest.mark.server

_ROOT = Path(__file__).resolve().parents[2]
_V1_DIR = _ROOT / "docs" / "contracts" / "claim-evidence" / "v1"
_PACK_DIR = _ROOT / "docs" / "contracts" / "claim-evidence" / "v2"
_EXPECTED_PATH = _PACK_DIR / "expected" / "vectors.json"
_V1_DIGESTS = {
    "README.md": (
        "2a2574adf29d03c08a30efa5e14c80ab" + "2fae33bfd7856f148d8ea1619ec6f1b2"
    ),
    "artifact_payload.json": (
        "87989b5ab61bbf436a7a144b7344c773" + "95866c253e6f45aa451df121d63bfd9f"
    ),
}
_REQUIRED_SCENARIOS = frozenset(
    {"S4", "S5", "S6", "S19", "S20", "S21", "D32", "E1", "E2", "E3"}
)
_REQUIRED_KINDS = frozenset(
    {
        "bundle",
        "ref",
        "delivery_envelope",
        "legacy_uncollected",
        "verification_request",
        "evidence_page",
        "view_renewal",
        "review_binding",
        "jsonl_export",
        "s19_recipe",
        "s21_vectors",
        "s21_invalid_json",
    }
)
_SCHEMA_FIELDS = frozenset(
    {
        "bundle",
        "evidence_ref",
        "delivery_envelope",
        "legacy_uncollected",
        "verification_request",
        "evidence_page",
        "view_renewal",
        "review_binding",
        "export_lines",
    }
)
_S21_VECTOR_A = (
    "dd6663387f285c5217540fdca12a6c77" + "bba531ba7b0767bee4495eb8f585cabe"
)
_S21_VECTOR_B = (
    "382d0a49417bc00e5ce3e37696fb9c61" + "b2815f6a512af56bb8e2785c762282d4"
)
_EXPORT_LINE_ADAPTER: TypeAdapter[Any] = TypeAdapter(ClaimExportLine)


def _format_loc(loc: tuple[int | str, ...]) -> str:
    rendered = ""
    for part in loc:
        if isinstance(part, int):
            rendered = f"{rendered}[{part}]"
        else:
            rendered = f"{rendered}.{part}" if rendered else part
    return rendered


def _raise_contract_error(exc: ValidationError) -> None:
    err = exc.errors()[0]
    inner = err.get("ctx", {}).get("error")
    prefix = _format_loc(err["loc"])
    if isinstance(inner, ClaimEvidenceContractError):
        suffix = inner.field_path
        if not prefix:
            path = suffix
        elif not suffix:
            path = prefix
        elif suffix.startswith("["):
            path = f"{prefix}{suffix}"
        else:
            path = f"{prefix}.{suffix}"
        raise ClaimEvidenceContractError(inner.reason_code, path) from None
    raise ClaimEvidenceContractError(
        "invalid_format", prefix or "root"
    ) from None


def _parse_model(raw: bytes, model: type[Any]) -> Any:
    try:
        parsed = load_strict_json_bytes(raw)
    except CanonicalJsonError:
        raise ClaimEvidenceContractError("invalid_format", "root") from None
    if not isinstance(parsed, dict):
        raise ClaimEvidenceContractError("invalid_format", "root")
    try:
        return model.model_validate(parsed)
    except ValidationError as exc:
        _raise_contract_error(exc)
        raise AssertionError("unreachable") from exc


def _validate_record_header(
    line: Any, record_seq: int
) -> ClaimExportHeaderLine:
    if not isinstance(line, ClaimExportHeaderLine):
        raise ClaimEvidenceContractError("invalid_format", "lines[0]")
    if line.record_seq != record_seq or line.line_seq != 1:
        raise ClaimEvidenceContractError(
            "identifier_conflict", "lines[0].line_seq"
        )
    return line


def _validate_record_body(
    record: list[Any], header: ClaimExportHeaderLine
) -> tuple[int, int]:
    claims_seen = 0
    rows_seen = 0
    in_evidence = False
    for offset, line in enumerate(record[1:-1], start=2):
        if line.line_seq != offset:
            raise ClaimEvidenceContractError(
                "identifier_conflict", f"line_seq[{offset}]"
            )
        if (
            line.batch_id != header.batch_id
            or line.provenance_scope != header.provenance_scope
            or line.bundle_state != header.bundle_state
            or line.verification_id != header.verification_id
        ):
            raise ClaimEvidenceContractError(
                "identifier_conflict", f"line[{offset}]"
            )
        if isinstance(line, ClaimExportClaimLine):
            if in_evidence:
                raise ClaimEvidenceContractError(
                    "invalid_format", f"line[{offset}]"
                )
            claims_seen += 1
        elif isinstance(line, ClaimExportEvidenceLine):
            in_evidence = True
            rows_seen += 1
        else:
            raise ClaimEvidenceContractError(
                "invalid_format", f"line[{offset}]"
            )
    return claims_seen, rows_seen


def _validate_record_end(
    end: Any, header: ClaimExportHeaderLine, actual_len: int
) -> None:
    if not isinstance(end, ClaimExportEndLine):
        raise ClaimEvidenceContractError("invalid_format", "end")
    if (
        end.batch_id != header.batch_id
        or end.verification_id != header.verification_id
        or end.provenance_scope != header.provenance_scope
        or end.bundle_state != header.bundle_state
        or end.content_sha256 != header.content_sha256
    ):
        raise ClaimEvidenceContractError("identifier_conflict", "end")
    if end.line_seq != actual_len or end.line_count != actual_len:
        raise ClaimEvidenceContractError("invalid_format", "line_count")
    if (
        end.claim_count != header.claim_count
        or end.row_count != header.row_count
    ):
        raise ClaimEvidenceContractError("invalid_format", "counts")


def _parse_export_records(raw: bytes) -> dict[int, list[Any]]:
    lines_raw = [ln for ln in raw.splitlines() if ln]
    if not lines_raw:
        raise ClaimEvidenceContractError("invalid_format", "export")
    records: dict[int, list[Any]] = {}
    for idx, line_bytes in enumerate(lines_raw):
        try:
            obj = load_strict_json_bytes(line_bytes)
            line = _EXPORT_LINE_ADAPTER.validate_python(obj)
        except CanonicalJsonError:
            raise ClaimEvidenceContractError(
                "invalid_format", f"lines[{idx}]"
            ) from None
        except ValidationError as exc:
            _raise_contract_error(exc)
            raise AssertionError("unreachable") from exc
        records.setdefault(line.record_seq, []).append(line)
    return records


def _validate_export_jsonl(raw: bytes) -> list[list[Any]]:
    records = _parse_export_records(raw)
    ordered: list[list[Any]] = []
    for expected_seq, (seq, record) in enumerate(
        sorted(records.items()), start=1
    ):
        if seq != expected_seq or len(record) < 2:
            raise ClaimEvidenceContractError(
                "invalid_format", f"record_seq[{seq}]"
            )
        header = _validate_record_header(record[0], expected_seq)
        claims_seen, rows_seen = _validate_record_body(record, header)
        _validate_record_end(record[-1], header, len(record))
        if claims_seen != header.claim_count or rows_seen != header.row_count:
            raise ClaimEvidenceContractError("invalid_format", "counts")
        ordered.append(record)
    return ordered


def _reconstruct_s19_bundle(recipe: Mapping[str, Any]) -> tuple[bytes, Any]:
    answer_text = recipe["answer_text"]
    answer_sha = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    quote = recipe["quote"]
    start = answer_text.index(quote)
    end = start + len(quote)
    support_n = int(recipe["supports_count"])
    contra_n = int(recipe["contradicts_count"])
    pad = "x" * int(recipe["snippet_pad_length"])
    rows: list[dict[str, Any]] = []
    for idx in range(support_n):
        rows.append(
            {
                "claim_id": recipe["claim_id"],
                "text": recipe["claim_text"],
                "doc_id": f"doc-s19-sup-{idx:03d}",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": f"section:results#p{idx + 1}",
                "relation": "supports",
                "snippet": f"Support {idx:03d}: {pad}",
                "doc_title": f"Synthetic Support Study {idx:03d}",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": recipe["occurrence_id"],
                        "source_scope": "same_round_other",
                    }
                ],
            }
        )
    for idx in range(contra_n):
        rows.append(
            {
                "claim_id": recipe["claim_id"],
                "text": recipe["claim_text"],
                "doc_id": f"doc-s19-con-{idx:03d}",
                "version": "v1",
                "version_source": "upstream",
                "version_byte_length": None,
                "locator": f"section:results#c{idx + 1}",
                "relation": "contradicts",
                "snippet": f"Contradict {idx:03d}: {pad}",
                "doc_title": f"Synthetic Contradict Study {idx:03d}",
                "verification_origin": "auto_suggested",
                "associations": [
                    {
                        "occurrence_id": recipe["occurrence_id"],
                        "source_scope": "same_round_other",
                    }
                ],
            }
        )
    payload = {
        "schema_version": 2,
        "answer_identity": {
            "kind": "v2",
            "execution_id": recipe["execution_id"],
            "message_id": recipe["message_id"],
            "output_revision": recipe["output_revision"],
            "answer_sha256": answer_sha,
        },
        "verification_id": recipe["verification_id"],
        "record_kind": "initial",
        "parent_verification_id": None,
        "scope_summary": recipe["scope_summary"],
        "inventory_status": "complete",
        "verification_status": "complete",
        "incomplete_reason": None,
        "claim_count": 1,
        "row_count": len(rows),
        "material_summary": [],
        "claim_inventory": [
            {
                "claim_id": recipe["claim_id"],
                "text": recipe["claim_text"],
                "qualifiers": [],
                "in_target_scope": True,
                "scope_status": "in_scope",
                "check_status": "complete",
                "has_conflict": True,
                "incomplete_reason": None,
                "parent_binding": None,
                "occurrences": [
                    {
                        "occurrence_id": recipe["occurrence_id"],
                        "quote": quote,
                        "context": answer_text,
                        "start": start,
                        "end": end,
                        "section_id": "sec-results",
                        "candidate_locators": [],
                        "original_citations": [],
                    }
                ],
            }
        ],
        "claim_evidence": rows,
    }
    raw = canonical_json_bytes(payload)
    bundle = parse_bundle(raw)
    validate_against_answer(bundle, answer_text)
    return raw, bundle


def _validate_by_kind(kind: str, raw: bytes) -> Any:
    models: dict[str, type[Any]] = {
        "ref": EvidenceRef,
        "delivery_envelope": ClaimEvidenceDeliveryEnvelope,
        "legacy_uncollected": LegacyUncollectedEnvelope,
        "verification_request": VerificationRequest,
        "evidence_page": EvidencePage,
        "view_renewal": ViewRenewalResult,
        "review_binding": ReviewVerificationBinding,
    }
    if kind == "bundle":
        return parse_bundle(raw)
    if kind == "jsonl_export":
        return _validate_export_jsonl(raw)
    if kind == "s21_invalid_json":
        try:
            load_strict_json_bytes(raw)
        except CanonicalJsonError:
            raise ClaimEvidenceContractError(
                "invalid_format", "root"
            ) from None
        raise AssertionError("expected strict JSON rejection")
    if kind in models:
        return _parse_model(raw, models[kind])
    return load_strict_json_bytes(raw)


def _check_valid_bundle(
    obj: Any,
    entry: Mapping[str, Any],
    answers: Mapping[str, str],
) -> None:
    if entry.get("validate_answer"):
        validate_against_answer(obj, answers[entry["answer_key"]])
    raw = canonical_bundle_bytes(obj)
    assert obj.claim_count == entry["expected_claim_count"], entry["id"]
    assert obj.row_count == entry["expected_row_count"], entry["id"]
    assert len(raw) == entry["expected_size_bytes"], entry["id"]
    assert bundle_sha256(obj) == entry["expected_content_sha256"], entry["id"]
    if "expected_relations" in entry:
        actual = sorted({row.relation for row in obj.claim_evidence})
        assert actual == entry["expected_relations"], entry["id"]


def _check_valid_entry(
    entry: Mapping[str, Any],
    raw: bytes,
    manifest: Mapping[str, Any],
) -> None:
    kind = entry["kind"]
    obj = _validate_by_kind(kind, raw)
    if kind == "bundle":
        _check_valid_bundle(obj, entry, manifest["answers"])
    elif kind == "delivery_envelope":
        assert obj.delivery_state == entry["expected_delivery_state"]
    elif kind == "evidence_page":
        assert obj.page_sha256 == entry["expected_page_sha256"]
    elif kind == "jsonl_export":
        assert len(obj) == entry["expected_record_count"]
        total_lines = sum(len(rec) for rec in obj)
        assert total_lines == entry["expected_line_count"]
        states = [rec[0].bundle_state for rec in obj]
        assert states == entry["expected_bundle_states"]
    elif kind == "s19_recipe":
        _check_s19_recipe(obj, manifest["s19_recipe_expected"])
    elif kind == "s21_vectors":
        _check_s21_vectors(obj, manifest["s21_benchmark_vectors"])


def _check_s19_recipe(
    recipe: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    raw, bundle = _reconstruct_s19_bundle(recipe)
    assert len(raw) > expected["min_event_boundary_bytes"]
    assert len(raw) == expected["expected_size_bytes"]
    assert hashlib.sha256(raw).hexdigest() == (
        expected["expected_content_sha256"]
    )
    assert bundle.claim_count == expected["expected_claim_count"]
    assert bundle.row_count == expected["expected_row_count"]
    rels = [row.relation for row in bundle.claim_evidence]
    assert rels.count("supports") == expected["supports_row_count"]
    assert rels.count("contradicts") == expected["contradicts_row_count"]
    marker = b'"relation":"contradicts"'
    assert raw.index(marker) > expected["first_contradicts_byte_offset_gt"]


def _check_s21_vectors(
    fixture: Mapping[str, Any], benchmarks: list[Mapping[str, Any]]
) -> None:
    items = fixture["vectors"]
    assert len(items) == len(benchmarks)
    by_id = {item["id"]: item for item in items}
    for exp in benchmarks:
        item = by_id[exp["id"]]
        assert item["raw_json"] == exp["raw_json"]
        parsed = load_strict_json_bytes(item["raw_json"].encode("utf-8"))
        canon = canonical_json_bytes(parsed)
        assert canon.decode("utf-8") == exp["expected_canonical_utf8"]
        digest = hashlib.sha256(canon).hexdigest()
        assert digest == exp["expected_sha256"]
    exp_by_id = {exp["id"]: exp for exp in benchmarks}
    assert exp_by_id["s21_master_vector_a"]["expected_sha256"] == _S21_VECTOR_A
    assert exp_by_id["s21_master_vector_b"]["expected_sha256"] == _S21_VECTOR_B


def _check_invalid_entry(
    entry: Mapping[str, Any],
    raw: bytes,
    answers: Mapping[str, str],
) -> None:
    validator: Callable[[], Any]
    if entry.get("validate_answer"):
        answer_text = answers[entry["answer_key"]]

        def validator() -> Any:
            bundle = parse_bundle(raw)
            validate_against_answer(bundle, answer_text)

    else:

        def validator() -> Any:
            _validate_by_kind(entry["kind"], raw)

    with pytest.raises(ClaimEvidenceContractError) as exc_info:
        validator()
    err = exc_info.value
    assert err.reason_code == entry["expected_reason_code"], (
        f"{entry['id']}: expected {entry['expected_reason_code']}, "
        f"got {err.reason_code} at {err.field_path}"
    )
    assert err.field_path == entry["expected_field_path"], (
        f"{entry['id']}: expected {entry['expected_field_path']}, "
        f"got {err.field_path}"
    )


def _check_s20_sequence(manifest: Mapping[str, Any]) -> None:
    seq = manifest["s20_sequence"]
    active: Any = None
    archived: list[Any] = []
    for rel_path in seq["arrival_order"]:
        bundle = parse_bundle((_PACK_DIR / rel_path).read_bytes())
        assert bundle.answer_identity.kind == "v2"
        if active is None or (
            bundle.answer_identity.output_revision
            > active.answer_identity.output_revision
        ):
            if active is not None:
                archived.append(active)
            active = bundle
        elif (
            bundle.answer_identity.output_revision
            < active.answer_identity.output_revision
        ):
            archived.append(bundle)
    assert active is not None
    assert active.answer_identity.output_revision == seq["active_revision"]
    assert active.verification_id == seq["active_verification_id"]
    assert [b.answer_identity.output_revision for b in archived] == (
        seq["archived_revisions"]
    )
    assert [b.verification_id for b in archived] == (
        seq["archived_verification_ids"]
    )


def test_c3_pack_registered_and_manifest_locked() -> None:
    """Register claim-evidence/v2, lock manifest, and verify public docs."""
    assert "claim-evidence/v2" in REGISTRY
    assert REGISTRY["claim-evidence/v2"] is ClaimEvidenceContractV2Schema
    assert export_main(["--check"]) == 0
    assert check_manifest(_PACK_DIR) == []

    schema = json.loads((_PACK_DIR / "schema.json").read_text("utf-8"))
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == _SCHEMA_FIELDS

    readme = (_PACK_DIR / "README.md").read_text("utf-8")
    semantics = (_PACK_DIR / "semantics.md").read_text("utf-8")
    assert "Draft" in readme
    assert "schema_version = 2" in readme
    assert "<!-- fields:start -->" in readme
    assert "<!-- fields:end -->" in readme
    for name, text in (("README.md", readme), ("semantics.md", semantics)):
        assert all(
            len(line) <= 80 for line in text.splitlines()
        ), f"{name} exceeds 80 columns"
        assert not [m for m in FORBIDDEN_MARKERS if m in text], name
        assert ACCEPTANCE_ID_RE.search(text) is None, name
        assert INTERNAL_TICKET_RE.search(text) is None, name


def test_c3_v1_pack_frozen_unmodified() -> None:
    """Keep frozen docs/contracts/claim-evidence/v1 byte-for-byte intact."""
    actual = sorted(p.name for p in _V1_DIR.iterdir() if p.is_file())
    assert actual == sorted(_V1_DIGESTS)
    for name, expected_sha in _V1_DIGESTS.items():
        digest = hashlib.sha256((_V1_DIR / name).read_bytes()).hexdigest()
        assert digest == expected_sha, name


def test_c3_pack_vectors() -> None:
    """Validate every S4-S6, S19-S21, valid, and invalid vector verbatim."""
    assert _EXPECTED_PATH.is_file()
    manifest = json.loads(_EXPECTED_PATH.read_text(encoding="utf-8"))
    assert manifest["contract"] == "claim-evidence"
    assert manifest["schema_version"] == 2
    assert manifest["status"] == "Draft"

    valid_files = {
        p.relative_to(_PACK_DIR).as_posix()
        for p in (_PACK_DIR / "fixtures" / "valid").iterdir()
        if p.is_file()
    }
    invalid_files = {
        p.relative_to(_PACK_DIR).as_posix()
        for p in (_PACK_DIR / "fixtures" / "invalid").iterdir()
        if p.is_file()
    }
    entries = manifest["vectors"]
    assert {e["path"] for e in entries} == valid_files | invalid_files
    assert len({e["id"] for e in entries}) == len(entries)

    seen_scenarios: set[str] = set()
    seen_kinds: set[str] = set()
    for entry in entries:
        seen_scenarios.update(entry["scenarios"])
        seen_kinds.add(entry["kind"])
        raw = (_PACK_DIR / entry["path"]).read_bytes()
        if entry["expected_valid"]:
            assert entry["path"] in valid_files
            _check_valid_entry(entry, raw, manifest)
        else:
            assert entry["path"] in invalid_files
            _check_invalid_entry(entry, raw, manifest["answers"])

    assert seen_scenarios >= _REQUIRED_SCENARIOS
    assert seen_kinds >= _REQUIRED_KINDS
    _check_s20_sequence(manifest)

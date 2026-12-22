# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Cross-checks keeping C3 v2 public docs and V2 fixtures tied to code."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from mcp_client_phytomni import main as cli_main
from mcp_server_phytomni.api._c3_channel_hooks import (
    resolve_http_verification_plan,
)
from mcp_server_phytomni.api.app import create_app
from mcp_server_phytomni.api.lifecycle_contract import SafeApiError
from mcp_server_phytomni.runtime._execution_c3_http_v2 import (
    map_claim_store_error,
    validate_c3_query,
)
from mcp_server_phytomni.runtime._execution_c3_recheck import (
    recheck_error_status_code,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimNotFoundError,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    ClaimStoreIntegrityError,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionJournalValidationError,
    parse_execution_event_v2,
)

ROOT = Path(__file__).resolve().parents[2]
C3_DOC_PATHS: dict[str, Path] = {
    "http_api": ROOT / "docs/reference/http-api.md",
    "mcp_tools": ROOT / "docs/reference/mcp-tools.md",
    "cli": ROOT / "docs/reference/cli.md",
    "runbook": ROOT / "docs/ops/http-api-runbook.md",
    "changelog": ROOT / "CHANGELOG.md",
}
C3_FIXTURES_PATH = ROOT / "docs/contracts/execution-runtime/v2/fixtures.json"
_FROZEN_S5_REF_PATH = (
    ROOT / "docs/contracts/claim-evidence/v2/fixtures/valid/"
    "evidence_ref_v2.json"
)
_FORBIDDEN_DOC_PATTERNS: tuple[str, ...] = (
    ".codex/",
    ".superpowers/",
    "task-24-brief",
    "2026-12-21-p3-c3-claim-evidence-plan",
    "external acceptance complete",
    "live acceptance complete",
    "production acceptance complete",
)
_INTERNAL_SECTION_LABEL_RE = re.compile(
    r"\btask-\d+\b|\bbatch\s+\d+\b", re.IGNORECASE
)
_REQUIRED_PHRASES: dict[str, tuple[str, ...]] = {
    "http_api": (
        "../contracts/claim-evidence/v2/README.md",
        "schema_version = 2",
        "GET /v1/claim-evidence/{artifact_id}",
        "GET /v1/claim-evidence/records/{verification_id}/view",
        "GET /v2/executions/{execution_id}/targets/artifact/"
        "{target_id}/content",
        "POST /v1/runs/{thread_id}/resume",
        "POST /v1/agents/{agent}/runs",
        "POST /v1/query/route",
        "POST /v1/chat/completions",
        "AgentRunRequest",
        "ExpertQueryRequest",
        "view=inventory",
        "view=detail",
        "view=renew",
        "claim_id",
        "cursor",
        "page_size",
        "X-Claim-Evidence-Sha256",
        "X-Claim-Evidence-View-Id",
        "Cache-Control: no-store",
        "without those three byte-stream headers",
        "AnswerIdentityNonV2",
        "Execution V2 forbids `inline`",
        "claim_evidence_state",
        "claim_evidence_ref",
        "claim_evidence_unavailable_reason",
        "LegacyUncollectedEnvelope",
        "legacy_not_collected",
        "16 MiB",
        "16,777,216",
        "16,384",
        "16 KiB",
        "64 KiB",
        "knowledge",
        "brief_gene",
        "review",
        "agent_default_review",
        "quantitative_comparison",
        "causal_mechanism",
        "decision_advice",
        "recheck_of",
        "claim_evidence.recheck",
        "parent_verification_id",
        "d32_applied",
        "D32",
        "inaccessible_reason",
        "no_checkable_material",
        "ReviewVerificationBinding",
        "verification_binding",
        "StaleApprovalError",
        "S20",
        "External Pending",
    ),
    "mcp_tools": (
        "../contracts/claim-evidence/v2/README.md",
        "KnowledgeAgent",
        "BriefGeneAgent",
        "ReviewAgent",
        "recheck_of",
        "phytomni://claim-evidence/{id}",
        "view=inventory",
        "view=detail",
        "view=renew",
        "phyto.claim_evidence",
        "64 KiB",
        "agent_default_review",
        "quantitative_comparison",
        "causal_mechanism",
        "decision_advice",
        "D32",
        "no_checkable_material",
        "External Pending",
    ),
    "cli": (
        "read_verified",
        'mode="stream"',
        'mode="page"',
        "verification=complete",
        "checked=",
        "supported=",
        "inaccessible_citations",
        "no_checkable_material",
        "pending_fetch",
        "D32",
    ),
    "runbook": (
        "claim_evidence_meta",
        "claim_evidence_records",
        "claim_evidence_views",
        "c3_recheck_manifests",
        "c3_recheck_idempotency",
        "claim_evidence_storage",
        "16 MiB",
        "16,777,216",
        "16,384",
        "16 KiB",
        "cleanup_expired()",
        "purge_orphans(",
        "GET /v1/claim-evidence/records/{verification_id}/view",
        "view=renew",
        "X-Claim-Evidence-Sha256",
        "X-Claim-Evidence-View-Id",
        "Cache-Control: no-store",
        "byte-stream only",
        "AgentRunRequest",
        "POST /v1/query/route",
        ".backup",
        "parent_verification_id",
        "External Pending",
    ),
}
_EXISTING_FIXTURE_KEYS = (
    "schema_version",
    "message_admission",
    "execution_snapshot",
    "durable_event",
    "content_delta",
    "heartbeat",
    "action",
    "cancellation",
    "typed_target",
    "errors",
    "capabilities",
)
_RECHECK_CODES = (
    "recheck_mixed_request",
    "recheck_source_not_found",
    "recheck_source_unmapped",
    "recheck_source_tombstoned",
    "recheck_owner_mismatch",
    "recheck_tenant_mismatch",
    "recheck_access_revoked",
    "recheck_agent_mismatch",
    "recheck_source_expired",
    "recheck_material_access_unavailable",
    "recheck_integrity_failed",
    "recheck_material_missing",
    "recheck_version_mismatch",
    "recheck_answer_mismatch",
    "recheck_source_inaccessible",
    "recheck_source_incomplete",
    "recheck_idempotency_conflict",
)
_DOCUMENTED_C3_ROUTES: tuple[tuple[str, str], ...] = (
    ("get", "/v1/claim-evidence/{artifact_id}"),
    ("get", "/v1/claim-evidence/records/{verification_id}/view"),
    (
        "get",
        "/v2/executions/{execution_id}/targets/{kind}/{target_id}/content",
    ),
    ("post", "/v1/runs/{thread_id}/resume"),
    ("post", "/v1/agents/{agent}/runs"),
    ("post", "/v1/query/route"),
    ("post", "/v1/chat/completions"),
)
_STATUS_BULLET_RE = re.compile(r"^- \*\*`(\d{3})`:\*\*", re.MULTILINE)
_CODE_TOKEN_RE = re.compile(r"`([a-z][a-z0-9_]+)`")
_CLI_FLAG_RE = re.compile(
    r"--(?:verification-[a-z-]+|execution-id|recheck-of)"
)


def load_c3_docs_and_fixtures() -> tuple[dict[str, str], dict[str, Any]]:
    """Load the C3 public documentation corpus and Execution V2 fixtures."""
    docs = {
        key: path.read_text(encoding="utf-8")
        for key, path in C3_DOC_PATHS.items()
    }
    fixtures = json.loads(C3_FIXTURES_PATH.read_text(encoding="utf-8"))
    return docs, fixtures


def _extract_section(text: str, heading: str, end_prefix: str) -> str | None:
    if heading not in text:
        return None
    tail = text.split(heading, 1)[1]
    return tail.split(end_prefix, 1)[0] if end_prefix in tail else tail


def _expected_c3_status_by_code() -> dict[str, int]:
    """Derive authoritative C3 error-code HTTP statuses from runtime code."""
    mapping: dict[str, int] = {}
    for exc in (
        ClaimNotFoundError("not_found"),
        ClaimRecordExpiredError("expired"),
        ClaimCursorError("bad_cursor"),
        ClaimStoreConflictError("conflict"),
        ClaimStoreIntegrityError("integrity"),
        ClaimAccessDeniedError("view_authorization_changed"),
        ClaimAccessDeniedError("material_denied"),
        OSError("io_error"),
    ):
        err: SafeApiError = map_claim_store_error(exc)
        mapping[err.code] = err.status_code
    try:
        validate_c3_query(
            {
                "view": "inventory",
                "claim_id": "claim-1",
                "cursor": None,
                "page_size": None,
            }
        )
    except SafeApiError as exc:
        mapping[exc.code] = exc.status_code
    try:
        resolve_http_verification_plan(
            "knowledge", "verify all and recheck ver-1", None
        )
    except HTTPException as exc:
        detail: Any = exc.detail
        if isinstance(detail, dict) and isinstance(detail.get("code"), str):
            mapping[detail["code"]] = exc.status_code
    for code in _RECHECK_CODES:
        mapping[code] = recheck_error_status_code(code)
    return mapping


def _parse_documented_status_map(section: str) -> dict[str, list[int]]:
    parsed: dict[str, list[int]] = {}
    matches = list(_STATUS_BULLET_RE.finditer(section))
    for idx, match in enumerate(matches):
        status = int(match.group(1))
        end = (
            matches[idx + 1].start()
            if idx + 1 < len(matches)
            else len(section)
        )
        start = match.end()
        block = section[start:end]
        for token in _CODE_TOKEN_RE.findall(block):
            if "_" in token:
                parsed.setdefault(token, []).append(status)
    return parsed


def _c3_status_code_violations(docs: Mapping[str, str]) -> list[str]:
    expected = _expected_c3_status_by_code()
    errors: list[str] = []
    sections = (
        (
            "http_api",
            _extract_section(
                docs["http_api"],
                "Error codes across read, renewal, resume, and recheck",
                "\nSynthetic contract vectors",
            ),
        ),
        (
            "runbook",
            _extract_section(
                docs["runbook"],
                "### C3 error-code triage\n",
                "\n### Rollback guidance",
            ),
        ),
    )
    for key, section in sections:
        if section is None:
            errors.append(f"{key}: missing C3 error-code section")
            continue
        documented = _parse_documented_status_map(section)
        for code, exp_status in sorted(expected.items()):
            found = documented.get(code)
            if found != [exp_status]:
                errors.append(
                    f"{key}: {code} status mismatch "
                    f"(expected [{exp_status}], got {found})"
                )
    return errors


def _expected_cli_c3_flags() -> set[str]:
    parser = getattr(cli_main, "_build_parser")()
    subparsers_cls = getattr(argparse, "_SubParsersAction")
    flags: set[str] = set()
    for action in getattr(parser, "_actions"):
        if not isinstance(action, subparsers_cls):
            continue
        for name in ("call", "submit", "status", "follow"):
            sub = action.choices.get(name)
            if sub is None:
                continue
            for sub_act in getattr(sub, "_actions"):
                for opt in sub_act.option_strings:
                    if opt.startswith("--verification-") or (
                        opt == "--execution-id"
                    ):
                        flags.add(opt)
    return flags


def _c3_cli_flag_violations(cli_text: str) -> list[str]:
    section = _extract_section(
        cli_text,
        "### Claim-evidence verification and readback\n",
        "\nFor full response models,",
    )
    if section is None:
        return ["cli: missing claim-evidence verification section"]
    expected = _expected_cli_c3_flags()
    found = set(_CLI_FLAG_RE.findall(section))
    errors: list[str] = []
    if "--recheck-of" in found:
        errors.append("cli: documents unsupported bare --recheck-of flag")
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing:
        errors.append(f"cli: missing parser flags {missing}")
    if extra:
        errors.append(f"cli: undocumented or invalid flags {extra}")
    return errors


def _c3_openapi_route_violations(http_text: str) -> list[str]:
    schema_paths = create_app().openapi()["paths"]
    errors: list[str] = []
    for method, route in _DOCUMENTED_C3_ROUTES:
        methods = schema_paths.get(route)
        if not isinstance(methods, Mapping) or method not in methods:
            errors.append(f"openapi: missing {method.upper()} {route}")
        doc_route = route.replace("/{kind}/", "/artifact/")
        marker = f"{method.upper()} {doc_route}"
        if marker not in http_text:
            errors.append(f"http_api: missing route {marker}")
    return errors


def _c3_section_label_violations(docs: Mapping[str, str]) -> list[str]:
    targets = (
        (
            "http_api",
            _extract_section(
                docs["http_api"],
                "## Claim-Evidence Verification (C3 v2)\n",
                "\n## Response Projection",
            ),
        ),
        (
            "mcp_tools",
            _extract_section(
                docs["mcp_tools"],
                "## Claim-Evidence Verification (C3 v2)\n",
                "\n## Progress Notifications",
            ),
        ),
        (
            "cli",
            _extract_section(
                docs["cli"],
                "### Claim-evidence verification and readback\n",
                "\nFor full response models,",
            ),
        ),
        (
            "runbook",
            _extract_section(
                docs["runbook"],
                "## Claim-Evidence Operations (C3 v2)\n",
                "\n## Restart and Upgrade",
            ),
        ),
        (
            "changelog",
            _extract_section(docs["changelog"], "## [Unreleased]\n", "\n## ["),
        ),
    )
    errors: list[str] = []
    for key, section in targets:
        if section is None:
            continue
        match = _INTERNAL_SECTION_LABEL_RE.search(section)
        if match is not None:
            errors.append(
                f"{key}: forbidden internal label {match.group(0)!r}"
            )
    return errors


def _c3_doc_phrase_violations(docs: Mapping[str, str]) -> list[str]:
    errors: list[str] = []
    for key, text in docs.items():
        lowered = text.lower()
        errors.extend(
            f"{key}: forbidden marker {bad!r}"
            for bad in _FORBIDDEN_DOC_PATTERNS
            if bad in lowered
        )
    errors.extend(_c3_section_label_violations(docs))
    for key, phrases in _REQUIRED_PHRASES.items():
        errors.extend(
            f"{key}: missing {phrase!r}"
            for phrase in phrases
            if phrase not in docs[key]
        )
    unreleased = _extract_section(
        docs["changelog"], "## [Unreleased]\n", "\n## ["
    )
    if unreleased is None:
        errors.append("changelog: missing '## [Unreleased]' section")
    else:
        errors.extend(
            f"changelog[Unreleased]: missing {phrase!r}"
            for phrase in (
                "claim-evidence",
                "recheck_of",
                "phytomni://claim-evidence/{id}",
                "verification_binding",
                "read_verified",
            )
            if phrase not in unreleased
        )
    errors.extend(_c3_status_code_violations(docs))
    errors.extend(_c3_cli_flag_violations(docs["cli"]))
    errors.extend(_c3_openapi_route_violations(docs["http_api"]))
    return errors


def _c3_single_event_violations(
    fixtures: Mapping[str, Any],
    ev_key: str,
    expected_state: str,
    frozen_ref: Mapping[str, Any],
) -> list[str]:
    raw_ev = fixtures.get(ev_key)
    if not isinstance(raw_ev, Mapping):
        return [f"fixtures: missing event {ev_key!r}"]
    errors: list[str] = []
    encoded = json.dumps(raw_ev, ensure_ascii=False).encode("utf-8")
    if len(encoded) > 16_384:
        errors.append(f"fixtures[{ev_key}]: exceeds 16384 bytes")
    try:
        parsed = parse_execution_event_v2(dict(raw_ev))
    except (ExecutionJournalValidationError, ValueError, TypeError) as exc:
        return [*errors, f"fixtures[{ev_key}]: invalid event ({exc})"]
    if parsed.to_public_dict() != raw_ev:
        errors.append(f"fixtures[{ev_key}]: round-trip mismatch")
    payload = raw_ev["public_payload"]
    if payload.get("claim_evidence_state") != expected_state:
        errors.append(f"fixtures[{ev_key}]: wrong claim_evidence_state")
    if payload.get("total_length") != len(payload["text"]):
        errors.append(f"fixtures[{ev_key}]: total_length mismatch")
    digest = hashlib.sha256(payload["text"].encode("utf-8")).hexdigest()
    if payload.get("content_sha256") != digest:
        errors.append(f"fixtures[{ev_key}]: content_sha256 mismatch")
    if expected_state == "reference":
        ref = payload.get("claim_evidence_ref")
        if ref != frozen_ref:
            errors.append(f"fixtures[{ev_key}]: claim_evidence_ref mismatch")
    elif not payload.get("claim_evidence_unavailable_reason"):
        errors.append(f"fixtures[{ev_key}]: missing unavailable_reason")
    return errors


def c3_doc_contract_violations(
    docs: Mapping[str, str], fixtures: Mapping[str, Any]
) -> list[str]:
    """Return all contract drift findings across C3 v2 docs and fixtures."""
    errors = _c3_doc_phrase_violations(docs)
    errors.extend(
        f"fixtures: missing existing key {base_key!r}"
        for base_key in _EXISTING_FIXTURE_KEYS
        if base_key not in fixtures
    )
    frozen_ref = json.loads(_FROZEN_S5_REF_PATH.read_text(encoding="utf-8"))
    for ev_key, state in (
        ("claim_evidence_reference_event", "reference"),
        ("claim_evidence_unavailable_event", "unavailable"),
    ):
        errors.extend(
            _c3_single_event_violations(fixtures, ev_key, state, frozen_ref)
        )
    return errors

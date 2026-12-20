# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal helpers for C5 evidence validation and two-layer rerank states."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

from mcp_server_phytomni.common.docs import canonical_doc_digest_entry
from mcp_server_phytomni.contracts.bot_run_config import RerankStateV1

from . import recording as rec
from ._scope_ops import require_finite_number
from .recording import fail, word_set

__all__ = [
    "LayerOutcome",
    "RerankIssues",
    "classify_external_layer",
    "classify_internal_layer",
    "collect_autonomous_access",
    "normalize_doc_entry",
    "normalize_truncation_boundary",
    "opt_bool_field",
    "resolve_layer_applicability",
    "scan_forbidden_keys",
    "validate_strict_mapping",
]

_NETWORK_ACCESS_VALUES: Final[frozenset[str]] = word_set(
    "none allowlisted open unknown"
)
_TRUNCATION_KEYS: Final[frozenset[str]] = word_set(
    "max_context_chars top_n score_threshold doc_count truncated"
)
_NON_ENABLED_RAW: Final[frozenset[str]] = word_set(
    "explicit_off degraded_off unmet_unavailable skipped_empty"
)
_VALID_OBS_STRINGS: Final[frozenset[str]] = word_set(
    "applied enabled disabled explicit_off skipped_empty "
    "degraded_off unmet_unavailable unknown"
)
_VALID_CLAIMED_EFFECTIVE: Final[frozenset[str]] = word_set(
    "enabled disabled unknown"
)
_FORBIDDEN_KEYS: Final[frozenset[str]] = rec.FORBIDDEN_PROJECTION_KEYS | (
    word_set("api_key secret password authorization")
)


@dataclass(slots=True)
class RerankIssues:
    """Mutable accumulator for missing-evidence, exclusion, and deviations."""

    missing: list[str]
    non_attr: list[str]
    deviations: list[str]

    def record_deviation(self, code: str) -> None:
        """Append ``code`` to both deviation and non-attributable lists."""
        self.deviations.append(code)
        if code not in self.non_attr:
            self.non_attr.append(code)

    def add_s9_if_contradicted(
        self, claimed: Any, raw_status: str, path: str
    ) -> None:
        """Record an S9 violation when degraded/off state claims enabled."""
        if claimed is None:
            return
        if not isinstance(claimed, str):
            fail("invalid_type", path)
        if claimed not in _VALID_CLAIMED_EFFECTIVE:
            fail("invalid_value", path)
        if claimed == "enabled" and raw_status in _NON_ENABLED_RAW:
            self.record_deviation("s9_degraded_marked_enabled")


@dataclass(frozen=True, slots=True)
class LayerOutcome:
    """Validated ``RerankStateV1`` dict plus explicit-off/skip/call flags."""

    state: dict[str, Any]
    explicit_off: bool
    skipped: bool
    calls: int = 0


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _finite_float_or_none(value: Any, path: str) -> float | None:
    return None if value is None else require_finite_number(value, path)


def opt_bool_field(
    mapping: Mapping[str, Any],
    key: str,
    path: str,
    *,
    default: bool = False,
) -> bool:
    """Read an optional strict boolean field from ``mapping``."""
    raw = mapping.get(key)
    if raw is None:
        return default
    return rec.require_bool(raw, path)


def scan_forbidden_keys(
    node: Any,
    prefix: str,
    *,
    extra_forbidden: frozenset[str] = frozenset(),
) -> None:
    """Recursively reject forbidden evaluation/secret keys in ``node``."""
    blocked = (
        _FORBIDDEN_KEYS | extra_forbidden
        if extra_forbidden
        else _FORBIDDEN_KEYS
    )
    if isinstance(node, Mapping):
        for raw_key, value in node.items():
            if not isinstance(raw_key, str):
                fail("invalid_type", f"{prefix}.<key>")
            if raw_key.lower() in blocked:
                fail("forbidden_field", f"{prefix}.<key>")
            scan_forbidden_keys(value, prefix, extra_forbidden=extra_forbidden)
    elif rec.is_sequence(node):
        for item in node:
            scan_forbidden_keys(item, prefix, extra_forbidden=extra_forbidden)


def validate_strict_mapping(
    raw: Mapping[str, Any],
    *,
    allowed: frozenset[str],
    prefix: str,
    extra_forbidden: frozenset[str] = frozenset(),
) -> None:
    """Reject forbidden keys recursively and unknown top-level keys."""
    scan_forbidden_keys(raw, prefix, extra_forbidden=extra_forbidden)
    rec.validate_option_keys(
        raw,
        required=frozenset(),
        allowed=allowed,
        prefix=prefix,
    )


def normalize_truncation_boundary(
    raw: Any,
    path: str,
    *,
    doc_count: int | None = None,
) -> dict[str, Any] | None:
    """Validate and normalize an optional evidence truncation boundary."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    rec.validate_option_keys(
        raw,
        required=frozenset(),
        allowed=_TRUNCATION_KEYS,
        prefix=path,
    )
    max_chars = (
        None
        if raw.get("max_context_chars") is None
        else rec.require_int(
            raw["max_context_chars"], f"{path}.max_context_chars", minimum=1
        )
    )
    top_n = (
        None
        if raw.get("top_n") is None
        else rec.require_int(raw["top_n"], f"{path}.top_n", minimum=1)
    )
    threshold = _finite_float_or_none(
        raw.get("score_threshold"), f"{path}.score_threshold"
    )
    raw_count = raw.get("doc_count")
    if raw_count is not None:
        count: int | None = rec.require_int(
            raw_count, f"{path}.doc_count", minimum=0
        )
        if doc_count is not None and count != doc_count:
            fail("truncation_boundary_mismatch", f"{path}.doc_count")
    else:
        count = doc_count
    if doc_count is not None and top_n is not None and doc_count > top_n:
        fail("truncation_boundary_mismatch", f"{path}.top_n")
    truncated = opt_bool_field(raw, "truncated", f"{path}.truncated")
    return {
        "max_context_chars": max_chars,
        "top_n": top_n,
        "score_threshold": threshold,
        "doc_count": count,
        "truncated": truncated,
    }


def _validate_doc_text_fields(
    raw: Mapping[str, Any], item_path: str
) -> tuple[str | None, str | None]:
    raw_content = raw.get("content")
    if raw_content is not None and not isinstance(raw_content, str):
        fail("invalid_type", f"{item_path}.content")
    raw_big = raw.get("big_content")
    if raw_big is not None and not isinstance(raw_big, str):
        fail("invalid_type", f"{item_path}.big_content")
    subtitle = raw.get("subtitle")
    if subtitle is not None and not isinstance(subtitle, str):
        fail("invalid_type", f"{item_path}.subtitle")
    rendered = (
        raw_big
        if isinstance(raw_big, str) and raw_big
        else (raw_content if isinstance(raw_content, str) else None)
    )
    raw_sha = raw.get("content_sha256")
    sha: str | None = None
    if raw_sha is not None:
        sha = rec.require_token(
            raw_sha, "sha256", f"{item_path}.content_sha256"
        )
        if rendered is not None and _sha256_text(rendered) != sha:
            fail("evidence_digest_mismatch", f"{item_path}.content_sha256")
    elif rendered is None:
        fail("missing_field", f"{item_path}.content")
    return rendered, sha


def normalize_doc_entry(
    raw: Any, idx: int, path: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate one evidence doc and return ``(detached, digest_entry)``."""
    item_path = f"{path}[{idx}]"
    if not isinstance(raw, Mapping):
        fail("invalid_type", item_path)
    chunk_id = rec.require_str(raw.get("chunk_id"), f"{item_path}.chunk_id")
    if not chunk_id.strip():
        fail("invalid_value", f"{item_path}.chunk_id")
    title = raw.get("title")
    if not isinstance(title, str):
        fail("invalid_type", f"{item_path}.title")
    rendered, sha = _validate_doc_text_fields(raw, item_path)
    _finite_float_or_none(raw.get("score"), f"{item_path}.score")
    doc_id = raw.get("doc_id")
    if doc_id is not None and not isinstance(doc_id, str):
        fail("invalid_type", f"{item_path}.doc_id")
    detached = rec.thaw_strict_json(raw, item_path)
    digest_entry = canonical_doc_digest_entry(
        detached,
        content_sha256_override=sha if rendered is None else None,
    )
    return detached, digest_entry


def _validate_budget_field(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        fail("invalid_type", "evidence.budget_policy")
    required = word_set("turn_tool_cap scenario_tool_cap max_turns unit")
    rec.validate_option_keys(
        raw,
        required=required,
        allowed=required,
        prefix="evidence.budget_policy",
    )
    if raw["unit"] != "actual_outbound_attempt":
        fail("invalid_value", "evidence.budget_policy.unit")
    return {
        "turn_tool_cap": rec.require_int(
            raw["turn_tool_cap"], "evidence.budget_policy.turn_tool_cap"
        ),
        "scenario_tool_cap": rec.require_int(
            raw["scenario_tool_cap"],
            "evidence.budget_policy.scenario_tool_cap",
        ),
        "max_turns": rec.require_int(
            raw["max_turns"], "evidence.budget_policy.max_turns", minimum=1
        ),
        "unit": "actual_outbound_attempt",
    }


def _pick_non_null(
    cell: Mapping[str, Any], stage: Mapping[str, Any], key: str
) -> Any:
    if key in stage and stage[key] is not None:
        return stage[key]
    return cell.get(key)


def _blank_or_none(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def collect_autonomous_access(
    cell: Mapping[str, Any], stage: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Collect autonomous retrieval access conditions and missing reasons."""
    missing: list[str] = []
    window = _pick_non_null(cell, stage, "corpus_window")
    if _blank_or_none(window):
        missing.append("corpus_window_unverified")
    version = _pick_non_null(cell, stage, "corpus_version")
    if _blank_or_none(version):
        missing.append("corpus_version_unverified")
    access_rules = _pick_non_null(cell, stage, "access_rules")
    if _blank_or_none(access_rules):
        missing.append("access_rules_unverified")
    raw_perms = _pick_non_null(cell, stage, "tool_permissions")
    perms: list[str] | None = None
    if raw_perms is None:
        missing.append("tool_permissions_unverified")
    else:
        if not rec.is_sequence(raw_perms):
            fail("invalid_type", "evidence.tool_permissions")
        perms = sorted(
            set(rec.require_id_list(raw_perms, "evidence.tool_permissions"))
        )
    net = _pick_non_null(cell, stage, "network_access")
    if net is None or net == "unknown":
        missing.append("network_access_unverified")
        net_val = "unknown"
    elif isinstance(net, str) and net in _NETWORK_ACCESS_VALUES:
        net_val = net
    else:
        fail("invalid_value", "evidence.network_access")
    budget = _validate_budget_field(
        _pick_non_null(cell, stage, "budget_policy")
    )
    if budget is None:
        missing.append("budget_policy_unverified")
    spec = {
        "corpus_window": (
            rec.thaw_strict_json(window, "evidence.corpus_window")
            if window is not None
            else None
        ),
        "corpus_version": (
            rec.require_str(version, "evidence.corpus_version")
            if version is not None
            else None
        ),
        "access_rules": (
            rec.thaw_strict_json(access_rules, "evidence.access_rules")
            if access_rules is not None
            else None
        ),
        "tool_permissions": perms,
        "network_access": net_val,
        "network_allowlist_digest": rec.opt_token(
            _pick_non_null(cell, stage, "network_allowlist_digest"),
            "sha256",
            "evidence.network_allowlist_digest",
        ),
        "budget_policy": budget,
        "non_target_retrieval_params": rec.opt_mapping(
            _pick_non_null(cell, stage, "non_target_retrieval_params"),
            "evidence.non_target_retrieval_params",
        ),
    }
    return spec, missing


def _normalize_policy_token(raw: Any, path: str, *, allow_auto: bool) -> str:
    if isinstance(raw, bool):
        return "on" if raw else "off"
    if raw is None:
        return "unknown"
    if isinstance(raw, str):
        low = raw.strip().lower()
        allowed = (
            ("on", "off", "auto", "unknown")
            if allow_auto
            else (
                "on",
                "off",
                "unknown",
            )
        )
        if low in allowed:
            return low
    fail("invalid_value", path)


def _safe_reason_code(raw: Any, default: str, path: str) -> str:
    if raw is None:
        return default
    if not isinstance(raw, str):
        fail("invalid_type", path)
    cleaned = raw.strip()
    if not cleaned:
        fail("invalid_value", path)
    return rec.require_token(cleaned, "reason", path)


def _inapplicable_state() -> dict[str, Any]:
    return RerankStateV1(
        applicable=False,
        policy=None,
        raw_status=None,
        effective=None,
        degraded_reason=None,
    ).model_dump()


def _parse_internal_obs(obs: Any) -> str:
    if obs is None:
        return "unknown"
    if isinstance(obs, bool):
        return "applied" if obs else "disabled"
    if not isinstance(obs, str):
        fail("invalid_type", "rerank.internal_rerank_observed")
    if obs not in _VALID_OBS_STRINGS:
        fail("invalid_value", "rerank.internal_rerank_observed")
    return obs


def _resolve_internal_status(
    policy: str,
    obs: Any,
    *,
    confirmed_not_applied: bool,
    reason: Any,
    issues: RerankIssues,
) -> tuple[str, str, str | None]:
    token = _parse_internal_obs(obs)
    reason_path = "rerank.internal_degraded_reason"
    eff_off = "disabled" if confirmed_not_applied else "unknown"
    result: tuple[str, str, str | None] = ("unknown", "unknown", None)
    if token in ("applied", "enabled"):
        if policy == "off":
            issues.record_deviation("internal_rerank_policy_mismatch")
        result = ("applied", "enabled", None)
    elif token == "explicit_off":
        if policy == "off":
            result = ("explicit_off", "disabled", None)
        elif policy == "on":
            issues.record_deviation(
                "internal_rerank_policy_status_contradiction"
            )
        else:
            issues.missing.append("internal_rerank_policy_unverified")
            issues.non_attr.append("internal_rerank_policy_unverified")
    elif token == "disabled" and policy == "off":
        result = ("explicit_off", "disabled", None)
    elif token == "disabled" and policy == "unknown":
        issues.missing.append("internal_rerank_policy_unverified")
        issues.non_attr.append("internal_rerank_policy_unverified")
    elif token == "skipped_empty":
        issues.non_attr.append("internal_rerank_skipped_empty")
        result = ("skipped_empty", "unknown", None)
    elif token in ("disabled", "degraded_off", "unmet_unavailable"):
        raw = "degraded_off" if token == "disabled" else token
        if token != "disabled" and policy == "off":
            issues.record_deviation(
                "internal_rerank_policy_status_contradiction"
            )
        issues.non_attr.append(f"internal_rerank_{raw}")
        default_r = (
            "internal_rerank_not_applied"
            if token == "disabled"
            else f"internal_{raw}"
        )
        result = (
            raw,
            eff_off,
            _safe_reason_code(reason, default_r, reason_path),
        )
    else:
        issues.missing.append("internal_rerank_unverified")
        issues.non_attr.append("internal_rerank_unverified")
    return result


def _require_optional_rerank_map(fact: Mapping[str, Any], key: str) -> Any:
    raw = fact.get(key)
    if raw is not None and not isinstance(raw, Mapping):
        fail("invalid_type", f"rerank.{key}")
    return raw


def classify_internal_layer(
    fact: Mapping[str, Any],
    *,
    applicable: bool,
    issues: RerankIssues,
) -> LayerOutcome:
    """Classify the internal CSS rerank layer strictly from observed facts."""
    if not applicable:
        return LayerOutcome(_inapplicable_state(), False, False)
    policy = _normalize_policy_token(
        fact.get("internal_rerank_policy"),
        "rerank.internal_rerank_policy",
        allow_auto=False,
    )
    obs = fact.get("internal_rerank_observed")
    internal_map = _require_optional_rerank_map(fact, "internal_rerank")
    if obs is None and internal_map is not None:
        obs = internal_map.get("raw_status", internal_map.get("effective"))
    confirmed = opt_bool_field(
        fact,
        "internal_confirmed_not_applied",
        "rerank.internal_confirmed_not_applied",
        default=True,
    )
    raw_reason = fact.get("internal_degraded_reason")
    if raw_reason is not None:
        raw_reason = _safe_reason_code(
            raw_reason, "", "rerank.internal_degraded_reason"
        )
    raw_status, effective, degraded_reason = _resolve_internal_status(
        policy,
        obs,
        confirmed_not_applied=confirmed,
        reason=raw_reason,
        issues=issues,
    )
    issues.add_s9_if_contradicted(
        fact.get("claimed_internal_effective"),
        raw_status,
        "rerank.claimed_internal_effective",
    )
    validated = RerankStateV1(
        applicable=True,
        policy=cast(Any, policy),
        raw_status=cast(Any, raw_status),
        effective=cast(Any, effective),
        degraded_reason=degraded_reason,
    ).model_dump()
    return LayerOutcome(
        state=validated,
        explicit_off=raw_status == "explicit_off",
        skipped=raw_status == "skipped_empty",
    )


def _extract_external_observed(fact: Mapping[str, Any]) -> str | None:
    raw: Any = None
    for key in ("external_rerank_observed", "external_rerank_raw_status"):
        if fact.get(key) is not None:
            raw = fact[key]
            break
    if raw is None:
        ext_map = _require_optional_rerank_map(fact, "external_rerank")
        if ext_map is not None and ext_map.get("raw_status") is not None:
            raw = ext_map["raw_status"]
        else:
            raw = fact.get("external_rerank_effective")
    if raw is None:
        return None
    if not isinstance(raw, str):
        fail("invalid_type", "rerank.external_rerank_observed")
    if raw not in _VALID_OBS_STRINGS:
        fail("invalid_value", "rerank.external_rerank_observed")
    return raw


def _resolve_external_applied_or_off(
    policy: str,
    obs: str | None,
    calls: int,
    issues: RerankIssues,
) -> tuple[str, str, str | None] | None:
    if obs in ("applied", "enabled"):
        if calls <= 0:
            issues.record_deviation("external_rerank_applied_without_calls")
            return "unknown", "unknown", None
        if policy == "off":
            issues.record_deviation("unexpected_external_rerank_call")
        return "applied", "enabled", None
    if obs in ("explicit_off", "disabled"):
        if policy in ("on", "auto"):
            issues.record_deviation(
                "external_rerank_policy_status_contradiction"
            )
            return "unknown", "unknown", None
        if policy == "off":
            if calls > 0:
                issues.record_deviation("unexpected_external_rerank_call")
                return "unknown", "unknown", None
            return "explicit_off", "disabled", None
    return None


def _resolve_external_status(
    policy: str,
    fact: Mapping[str, Any],
    calls: int,
    issues: RerankIssues,
) -> tuple[str, str, str | None]:
    obs = _extract_external_observed(fact)
    direct = _resolve_external_applied_or_off(policy, obs, calls, issues)
    if direct is not None:
        return direct
    cand_count = fact.get("candidate_count")
    if cand_count is not None:
        cand_count = rec.require_int(
            cand_count, "rerank.candidate_count", minimum=0
        )
    confirmed = opt_bool_field(
        fact,
        "external_confirmed_not_applied",
        "rerank.external_confirmed_not_applied",
        default=True,
    )
    raw_reason = fact.get("rerank_degraded_reason")
    reason_path = "rerank.rerank_degraded_reason"
    if obs == "skipped_empty" or (
        obs is None and cand_count == 0 and policy != "off" and calls == 0
    ):
        if calls > 0:
            issues.record_deviation("unexpected_external_rerank_call")
        issues.non_attr.append("external_rerank_skipped_empty")
        return "skipped_empty", "unknown", None
    if obs == "degraded_off":
        if policy in ("off", "on"):
            issues.record_deviation(
                "external_rerank_policy_status_contradiction"
            )
        issues.non_attr.extend(
            ("external_rerank_degraded_off", "not_explicit_off")
        )
        return (
            "degraded_off",
            "disabled" if confirmed else "unknown",
            _safe_reason_code(
                raw_reason, "external_rerank_degraded_off", reason_path
            ),
        )
    if obs == "unmet_unavailable":
        if policy in ("off", "auto"):
            issues.record_deviation(
                "external_rerank_policy_status_contradiction"
            )
        issues.non_attr.append("external_rerank_unmet_unavailable")
        issues.deviations.append("external_rerank_policy_unmet")
        return (
            "unmet_unavailable",
            "disabled" if confirmed else "unknown",
            _safe_reason_code(
                raw_reason,
                "external_rerank_service_unavailable",
                reason_path,
            ),
        )
    issues.missing.append("external_rerank_unverified")
    issues.non_attr.append("external_rerank_unverified")
    return "unknown", "unknown", None


def classify_external_layer(
    fact: Mapping[str, Any],
    *,
    applicable: bool,
    issues: RerankIssues,
) -> LayerOutcome:
    """Classify the external Route-2 rerank layer strictly from facts."""
    calls = rec.require_int(
        fact.get("external_rerank_calls", 0),
        "rerank.external_rerank_calls",
        minimum=0,
    )
    if not applicable:
        if calls > 0:
            issues.record_deviation("unexpected_external_rerank_call")
        return LayerOutcome(_inapplicable_state(), False, False, calls)

    policy = _normalize_policy_token(
        fact.get("external_rerank_policy"),
        "rerank.external_rerank_policy",
        allow_auto=True,
    )
    if fact.get("rerank_degraded_reason") is not None:
        _safe_reason_code(
            fact.get("rerank_degraded_reason"),
            "",
            "rerank.rerank_degraded_reason",
        )
    raw_status, effective, degraded_reason = _resolve_external_status(
        policy, fact, calls, issues
    )
    issues.add_s9_if_contradicted(
        fact.get("claimed_external_effective"),
        raw_status,
        "rerank.claimed_external_effective",
    )
    validated = RerankStateV1(
        applicable=True,
        policy=cast(Any, policy),
        raw_status=cast(Any, raw_status),
        effective=cast(Any, effective),
        degraded_reason=degraded_reason,
    ).model_dump()
    return LayerOutcome(
        state=validated,
        explicit_off=raw_status == "explicit_off",
        skipped=raw_status == "skipped_empty",
        calls=calls,
    )


def resolve_layer_applicability(
    fact: Mapping[str, Any],
    retrieval_mode: str,
    *,
    retrieval_occurred: bool | None,
) -> tuple[bool, bool]:
    """Determine ``(internal_applicable, external_applicable)`` flags."""
    boundary = fact.get("evidence_boundary")
    ev_mode = fact.get("evidence_mode")
    category = fact.get("call_category")
    internal_map = _require_optional_rerank_map(fact, "internal_rerank")
    if boundary == "fixed_final" or (
        ev_mode == "none" and not retrieval_occurred
    ):
        default_int, default_ext = False, False
    elif boundary == "frozen_candidates":
        default_int, default_ext = False, True
    elif category == "retrieval":
        default_int = True
        default_ext = "external_rerank_observed" in fact or (
            "external_rerank_effective" in fact
        )
    elif category == "external_rerank":
        map_app = (
            opt_bool_field(
                internal_map,
                "applicable",
                "rerank.internal_rerank.applicable",
            )
            if internal_map is not None
            else False
        )
        default_int = "internal_rerank_observed" in fact or map_app
        default_ext = True
    elif retrieval_mode == "none":
        default_int, default_ext = False, False
    else:
        default_int, default_ext = True, True

    int_app = opt_bool_field(
        fact,
        "internal_applicable",
        "rerank.internal_applicable",
        default=default_int,
    )
    ext_app = opt_bool_field(
        fact,
        "external_applicable",
        "rerank.external_applicable",
        default=default_ext,
    )
    return int_app, ext_app

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary and cross-parser contract tests for GenomeAgent execution."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.contracts.genome_execution import (
    Capability,
    CompatibilityVoucher,
    GenomeExecutionContractError,
    Policy,
    Requirement,
    RetentionPolicy,
    negotiate,
    validate_policy,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CASES_PATH = (
    REPO_ROOT / "docs" / "contracts" / "genome-execution" / "cases.json"
)

_HEX64 = re.compile(r"^[a-f0-9]{64}$")
_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_IMG = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*(?::[0-9]{1,5})?"
    r"(?:/[A-Za-z0-9._-]+)*@)?sha256:[a-f0-9]{64}$"
)
_BANNED = frozenset({"latest", "default", "auto", "current", "head", "*"})
_CAPS = frozenset(
    {
        "controlled_retry",
        "exclusive_workspace",
        "identity_isolation",
        "quota_enforcement",
        "readonly_input_tree",
        "readonly_program_tree",
        "same_instance_snapshot",
        "separated_publication",
        "supervision_signaling",
        "time_unit_normalization",
    }
)
_MODE_SPECS: tuple[tuple[str, str, frozenset[str], frozenset[str]], ...] = (
    (
        "mount_isolation_mode",
        "mount_isolation",
        frozenset(
            {
                "exclusive_volume_enforced",
                "scoped_storage_grant",
                "shared_writable_unenforced",
                "prompt_convention_only",
            }
        ),
        frozenset({"exclusive_volume_enforced", "scoped_storage_grant"}),
    ),
    (
        "identity_isolation_mode",
        "identity_isolation",
        frozenset(
            {
                "scoped_execution_identity",
                "platform_mediated_no_direct_cred",
                "shared_long_lived_cred",
            }
        ),
        frozenset(
            {"scoped_execution_identity", "platform_mediated_no_direct_cred"}
        ),
    ),
    (
        "snapshot_mode",
        "snapshot_mode",
        frozenset(
            {
                "private_parent_same_instance",
                "shared_history_root",
                "cross_instance_assumed",
            }
        ),
        frozenset({"private_parent_same_instance"}),
    ),
    (
        "retry_controller",
        "retry_controller",
        frozenset(
            {
                "platform_controlled",
                "bot_exclusive_native_off",
                "dual_uncoordinated",
                "uncontrolled_native",
            }
        ),
        frozenset({"platform_controlled", "bot_exclusive_native_off"}),
    ),
    (
        "publication_protocol",
        "publication_protocol",
        frozenset(
            {
                "separated_verified_v1",
                "direct_execution_write",
                "merged_best_effort",
            }
        ),
        frozenset({"separated_verified_v1"}),
    ),
)
_UNITS = frozenset({"seconds", "minutes"})
_SUP_STATES = frozenset({"disabled", "ready", "unready", "unknown"})

# Pure-stdlib peer schema: field name -> type code.
# s=str, os=str|None, i=int(no bool), b=bool, ls=list[str], m=nested.
_SCHEMAS: dict[str, dict[str, str]] = {
    "retention": {
        "continuation_material_days": "i",
        "failed_workspace_days": "i",
        "success_workspace_hours": "i",
        "supervision_aggregates_days": "i",
        "supervision_features_days": "i",
    },
    "policy": {
        "authorized_tiers": "ls",
        "delivery_reserve_seconds": "i",
        "late_delivery_max_attempts": "i",
        "late_delivery_window_seconds": "i",
        "latest_source_selection_offset_seconds": "i",
        "max_remote_execution_seconds": "i",
        "min_remote_dispatch_seconds": "i",
        "parent_deadline_seconds": "i",
        "policy_digest": "s",
        "policy_version": "s",
        "quota_policy_version": "os",
        "retention": "m:retention",
        "stop_reserve_seconds": "i",
        "storage_quota_enabled": "b",
    },
    "voucher": {
        "contract_generation": "i",
        "contract_name": "s",
        "evidence_digest": "s",
        "req_accepts_seen": "b",
        "req_app_spec_digest": "s",
        "req_app_version": "s",
        "req_bot_version": "s",
        "req_runtime_manifest_digest": "s",
        "req_runtime_version": "s",
        "seen_accepts_req": "b",
        "seen_app_spec_digest": "s",
        "seen_app_version": "s",
        "seen_bot_version": "s",
        "seen_runtime_manifest_digest": "s",
        "seen_runtime_version": "s",
        "voucher_digest": "s",
    },
    "requirement": {
        "app_id": "s",
        "app_spec": "s",
        "app_spec_digest": "s",
        "app_version": "s",
        "bot_version": "s",
        "contract_generation": "i",
        "contract_name": "s",
        "identity_isolation_mode": "s",
        "image_digest": "s",
        "mount_isolation_mode": "s",
        "policy": "m:policy",
        "publication_protocol": "s",
        "requested_tier": "s",
        "required_capabilities": "ls",
        "retry_controller": "s",
        "runtime_manifest_digest": "s",
        "runtime_version": "s",
        "snapshot_mode": "s",
        "supervision_required": "b",
        "time_unit": "s",
    },
    "capability": {
        "app_id": "s",
        "app_spec": "s",
        "app_spec_digest": "s",
        "app_version": "s",
        "bot_version": "s",
        "compatibility_voucher": "om:voucher",
        "contract_generation": "i",
        "contract_name": "s",
        "identity_isolation_mode": "s",
        "image_digest": "s",
        "mount_isolation_mode": "s",
        "proven_capabilities": "ls",
        "publication_protocol": "s",
        "quota_policy_version": "os",
        "retry_controller": "s",
        "runtime_manifest_digest": "s",
        "runtime_version": "s",
        "snapshot_mode": "s",
        "supervision_state": "s",
        "supported_tiers": "ls",
        "time_unit": "s",
    },
}


def _load_cases_doc() -> dict[str, Any]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def _get_case(case_id: str) -> dict[str, Any]:
    for case in _load_cases_doc()["cases"]:
        if case["id"] == case_id:
            return case
    raise KeyError(case_id)


def _peer_hash(obj: object) -> str:
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _peer_banned(value: str) -> bool:
    return value.strip().lower() in _BANNED


def _peer_check_field(value: object, kind: str) -> str | None:
    if kind.startswith("m:"):
        return _peer_validate_schema(value, kind[2:])
    if kind.startswith("om:"):
        return (
            None if value is None else _peer_validate_schema(value, kind[3:])
        )
    valid = (
        (kind == "s" and isinstance(value, str))
        or (kind == "os" and (value is None or isinstance(value, str)))
        or (
            kind == "i"
            and isinstance(value, int)
            and not isinstance(value, bool)
        )
        or (kind == "b" and isinstance(value, bool))
        or (
            kind == "ls"
            and isinstance(value, list)
            and all(isinstance(item, str) for item in value)
        )
    )
    return None if valid else "invalid_type"


def _peer_validate_schema(raw: object, name: str) -> str | None:
    if not isinstance(raw, dict):
        return "invalid_type"
    spec = _SCHEMAS[name]
    if set(spec) - set(raw):
        return "missing_field"
    if set(raw) - set(spec):
        return "unknown_field"
    for key, kind in spec.items():
        err = _peer_check_field(raw[key], kind)
        if err is not None:
            return err
    return None


def _peer_policy_reasons(policy: dict[str, Any]) -> list[str]:
    reasons: set[str] = set()
    pver = policy["policy_version"]
    if _peer_banned(pver):
        reasons.add("policy_latest_fallback_forbidden")
    elif not _IDENT.fullmatch(pver):
        reasons.add("policy_invalid_version")

    body = {k: v for k, v in policy.items() if k != "policy_digest"}
    pdigest = policy["policy_digest"]
    if not _HEX64.fullmatch(pdigest):
        reasons.add("policy_digest_invalid")
    elif pdigest != _peer_hash(body):
        reasons.add("policy_digest_mismatch")

    tiers = policy["authorized_tiers"]
    if len(tiers) != len(set(tiers)):
        reasons.add("policy_duplicate_tier")
    elif not tiers:
        reasons.add("policy_empty_authorized_tiers")
    else:
        reasons.update(
            (
                "policy_latest_fallback_forbidden"
                if _peer_banned(t)
                else "policy_invalid_tier"
            )
            for t in tiers
            if _peer_banned(t) or not _IDENT.fullmatch(t)
        )

    _peer_policy_window_reasons(policy, reasons)
    _peer_policy_quota_retention_reasons(policy, reasons)
    return sorted(reasons)


def _peer_policy_window_reasons(
    policy: dict[str, Any], reasons: set[str]
) -> None:
    sr, dr = policy["stop_reserve_seconds"], policy["delivery_reserve_seconds"]
    dl = policy["parent_deadline_seconds"]
    mn, mx = (
        policy["min_remote_dispatch_seconds"],
        policy["max_remote_execution_seconds"],
    )
    lw = policy["late_delivery_window_seconds"]
    ls = policy["latest_source_selection_offset_seconds"]

    if min(sr, dr) < 1:
        reasons.add("policy_invalid_reserve")
    if dl < 1:
        reasons.add("policy_invalid_deadline")
    elif min(sr, dr) >= 1 and dl - sr - dr <= 0:
        reasons.add("policy_deadline_below_reserves")
    elif min(sr, dr) >= 1 and (mn < 1 or mx < mn or mx > dl - sr - dr):
        reasons.add("policy_remote_window_out_of_bounds")
    if min(mn, mx) < 1:
        reasons.add("policy_remote_window_out_of_bounds")
    if lw < 1 or (dr >= 1 and lw <= dr):
        reasons.add("policy_invalid_late_delivery_window")
    elif ls < 0 or ls >= lw - dr:
        reasons.add("policy_latest_selection_out_of_bounds")
    if policy["late_delivery_max_attempts"] < 1:
        reasons.add("policy_invalid_late_delivery_attempts")


def _peer_policy_quota_retention_reasons(
    policy: dict[str, Any], reasons: set[str]
) -> None:
    qv = policy["quota_policy_version"]
    if policy["storage_quota_enabled"] and not qv:
        reasons.add("policy_quota_version_required")
    elif qv is not None and _peer_banned(qv):
        reasons.add("policy_latest_fallback_forbidden")
    elif qv is not None and not _IDENT.fullmatch(qv):
        reasons.add("policy_invalid_quota_version")

    ret = policy["retention"]
    if any(v < 1 for v in ret.values()):
        reasons.add("policy_invalid_retention")
    elif ret["supervision_aggregates_days"] < ret["supervision_features_days"]:
        reasons.add("policy_retention_contradiction")


def _peer_check_caps_and_app(
    req: dict[str, Any], seen: dict[str, Any], reasons: set[str]
) -> None:
    rc, sc = req["required_capabilities"], seen["proven_capabilities"]
    if not rc:
        reasons.add("empty_required_capabilities")
    if len(rc) != len(set(rc)) or len(sc) != len(set(sc)):
        reasons.add("duplicate_capability")
    if not (set(rc) <= _CAPS and set(sc) <= _CAPS):
        reasons.add("unknown_capability")
    if set(rc) - set(sc):
        reasons.add("missing_required_capability")
    if req["app_spec"] != seen["app_spec"]:
        reasons.add("app_spec_mismatch")
    if req["app_id"] != seen["app_id"]:
        reasons.add("app_id_mismatch")


def _peer_check_identity_and_caps(
    req: dict[str, Any], seen: dict[str, Any], reasons: set[str]
) -> None:
    if (
        req["contract_name"] != "genome-execution"
        or seen["contract_name"] != "genome-execution"
    ):
        reasons.add("contract_name_mismatch")
    if req["contract_generation"] != seen["contract_generation"]:
        reasons.add("contract_generation_mismatch")
    elif req["contract_generation"] != 1:
        reasons.add("unsupported_contract_generation")

    common = (
        "bot_version",
        "runtime_version",
        "app_version",
        "app_spec",
        "app_id",
    )
    for val in [req[k] for k in (*common, "requested_tier")] + [
        seen[k] for k in common
    ]:
        if _peer_banned(val):
            reasons.add("latest_fallback_forbidden")
        elif not _IDENT.fullmatch(val):
            reasons.add("invalid_identifier")
    _peer_check_caps_and_app(req, seen, reasons)


def _peer_check_modes_and_supervision(
    req: dict[str, Any], seen: dict[str, Any], reasons: set[str]
) -> None:
    for attr, label, known, ok in _MODE_SPECS:
        rv, sv = req[attr], seen[attr]
        if rv not in known or sv not in known:
            reasons.add(f"unknown_{label}")
        elif rv != sv:
            reasons.add(f"{label}_mismatch")
        elif rv not in ok:
            reasons.add(f"unacceptable_{label}")

    if req["time_unit"] not in _UNITS or seen["time_unit"] not in _UNITS:
        reasons.add("unknown_time_unit")
    elif req["time_unit"] != seen["time_unit"]:
        reasons.add("time_unit_mismatch")

    sup = seen["supervision_state"]
    if sup not in _SUP_STATES:
        reasons.add("unknown_supervision_state")
    elif req["supervision_required"]:
        if sup != "ready":
            reasons.add("supervision_not_ready")
        if "supervision_signaling" not in seen["proven_capabilities"]:
            reasons.add("supervision_signaling_missing")
    elif sup in {"unready", "unknown"}:
        reasons.add("supervision_not_ready")


def _peer_check_digests_and_modes(
    req: dict[str, Any], seen: dict[str, Any], reasons: set[str]
) -> None:
    for field in ("runtime_manifest_digest", "app_spec_digest"):
        if not (
            _HEX64.fullmatch(req[field]) and _HEX64.fullmatch(seen[field])
        ):
            reasons.add(f"invalid_{field}")
    if not (
        _IMG.fullmatch(req["image_digest"])
        and _IMG.fullmatch(seen["image_digest"])
    ):
        reasons.add("invalid_image_digest")
    elif req["image_digest"] != seen["image_digest"]:
        reasons.add("image_digest_mismatch")
    _peer_check_modes_and_supervision(req, seen, reasons)


def _peer_validate_voucher(
    req: dict[str, Any],
    seen: dict[str, Any],
    voucher: dict[str, Any],
    reasons: set[str],
) -> str:
    raw_vdigest = str(voucher["voucher_digest"])
    vbody = {k: v for k, v in voucher.items() if k != "voucher_digest"}
    if not _HEX64.fullmatch(raw_vdigest) or raw_vdigest != _peer_hash(vbody):
        reasons.add("compatibility_voucher_digest_mismatch")
    if (
        voucher["contract_name"] != req["contract_name"]
        or voucher["contract_generation"] != req["contract_generation"]
    ):
        reasons.add("compatibility_generation_mismatch")
    if not _HEX64.fullmatch(voucher["evidence_digest"]):
        reasons.add("compatibility_evidence_digest_invalid")
    if not (voucher["req_accepts_seen"] and voucher["seen_accepts_req"]):
        reasons.add("compatibility_not_bidirectional")
    fields = (
        "bot_version",
        "runtime_version",
        "app_version",
        "runtime_manifest_digest",
        "app_spec_digest",
    )
    attested = tuple(voucher[f"req_{k}"] for k in fields) + tuple(
        voucher[f"seen_{k}"] for k in fields
    )
    expected = tuple(req[k] for k in fields) + tuple(seen[k] for k in fields)
    if attested != expected:
        reasons.add("compatibility_voucher_mismatch")
    return raw_vdigest


def _peer_check_compat(
    req: dict[str, Any], seen: dict[str, Any], reasons: set[str]
) -> tuple[str, str | None]:
    same_ver = all(
        req[k] == seen[k]
        for k in ("bot_version", "runtime_version", "app_version")
    )
    if (
        req["runtime_version"] == seen["runtime_version"]
        and req["runtime_manifest_digest"] != seen["runtime_manifest_digest"]
    ):
        reasons.add("runtime_manifest_digest_mismatch")
    if (
        req["app_version"] == seen["app_version"]
        and req["app_spec_digest"] != seen["app_spec_digest"]
    ):
        reasons.add("app_spec_digest_mismatch")
    voucher = seen["compatibility_voucher"]
    if same_ver:
        if voucher is None:
            return "exact", None
        return "exact", _peer_validate_voucher(req, seen, voucher, reasons)

    if voucher is None:
        reasons.add("missing_compatibility_voucher")
        return "bidirectional_voucher", None
    return (
        "bidirectional_voucher",
        _peer_validate_voucher(req, seen, voucher, reasons),
    )


def _peer_negotiate(
    req: dict[str, Any], seen: dict[str, Any]
) -> dict[str, Any]:
    reasons: set[str] = set()
    _peer_check_identity_and_caps(req, seen, reasons)
    _peer_check_digests_and_modes(req, seen, reasons)
    pol = req["policy"]
    reasons.update(_peer_policy_reasons(pol))
    if req["requested_tier"] not in pol["authorized_tiers"]:
        reasons.add("tier_not_authorized")
    sup_tiers = seen["supported_tiers"]
    if len(sup_tiers) != len(set(sup_tiers)):
        reasons.add("duplicate_supported_tier")
    for tier in sup_tiers:
        if _peer_banned(tier):
            reasons.add("latest_fallback_forbidden")
        elif not _IDENT.fullmatch(tier):
            reasons.add("invalid_identifier")
    if (
        len(sup_tiers) == len(set(sup_tiers))
        and req["requested_tier"] not in sup_tiers
    ):
        reasons.add("tier_not_supported")
    if pol["storage_quota_enabled"]:
        if "quota_enforcement" not in seen["proven_capabilities"]:
            reasons.add("quota_enforcement_missing")
        if seen["quota_policy_version"] != pol["quota_policy_version"]:
            reasons.add("quota_policy_version_mismatch")
    elif seen["quota_policy_version"] is not None and _peer_banned(
        seen["quota_policy_version"]
    ):
        reasons.add("latest_fallback_forbidden")
    mode, vdigest = _peer_check_compat(req, seen, reasons)
    if reasons:
        return {
            "allowed": False,
            "compatibility_mode": "rejected",
            "digest": None,
            "rejection_reasons": sorted(reasons),
        }
    digest_body = {
        "app_id": seen["app_id"],
        "app_spec": seen["app_spec"],
        "app_spec_digest": seen["app_spec_digest"],
        "compatibility_mode": mode,
        "compatibility_voucher_digest": vdigest,
        "contract_generation": req["contract_generation"],
        "contract_name": req["contract_name"],
        "identity_isolation_mode": seen["identity_isolation_mode"],
        "image_digest": seen["image_digest"],
        "mount_isolation_mode": seen["mount_isolation_mode"],
        "policy_digest": pol["policy_digest"],
        "policy_version": pol["policy_version"],
        "proven_capabilities": sorted(set(seen["proven_capabilities"])),
        "publication_protocol": seen["publication_protocol"],
        "quota_policy_version": pol["quota_policy_version"],
        "req_app_spec_digest": req["app_spec_digest"],
        "req_app_version": req["app_version"],
        "req_bot_version": req["bot_version"],
        "req_runtime_manifest_digest": req["runtime_manifest_digest"],
        "req_runtime_version": req["runtime_version"],
        "requested_tier": req["requested_tier"],
        "required_capabilities": sorted(set(req["required_capabilities"])),
        "retry_controller": seen["retry_controller"],
        "seen_app_version": seen["app_version"],
        "seen_bot_version": seen["bot_version"],
        "seen_runtime_manifest_digest": seen["runtime_manifest_digest"],
        "seen_runtime_version": seen["runtime_version"],
        "snapshot_mode": seen["snapshot_mode"],
        "storage_quota_enabled": pol["storage_quota_enabled"],
        "supervision_required": req["supervision_required"],
        "supervision_state": seen["supervision_state"],
        "time_unit": seen["time_unit"],
    }
    return {
        "allowed": True,
        "compatibility_mode": mode,
        "digest": _peer_hash(digest_body),
        "rejection_reasons": [],
    }


def _peer_evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    stage = case["stage"]
    if stage == "negotiate":
        assert (
            _peer_validate_schema(case["requirement"], "requirement") is None
        )
        assert _peer_validate_schema(case["capability"], "capability") is None
        return _peer_negotiate(case["requirement"], case["capability"])
    if stage == "policy":
        assert _peer_validate_schema(case["policy"], "policy") is None
        reasons = _peer_policy_reasons(case["policy"])
        return {"valid": not reasons, "rejection_reasons": reasons}
    if stage == "parse":
        err = _peer_validate_schema(case["payload"], case["target"])
        assert isinstance(err, str)
        return {"error_code": err}
    raise ValueError(f"unknown stage: {stage}")


def _bot_evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    stage = case["stage"]
    if stage == "negotiate":
        req = Requirement.from_dict(case["requirement"])
        seen = Capability.from_dict(case["capability"])
        binding = negotiate(req, seen)
        return {
            "allowed": binding.allowed,
            "compatibility_mode": binding.compatibility_mode,
            "digest": binding.digest,
            "rejection_reasons": list(binding.rejection_reasons),
        }
    if stage == "policy":
        policy = Policy.from_dict(case["policy"])
        reasons = validate_policy(policy)
        return {"valid": not reasons, "rejection_reasons": list(reasons)}
    if stage == "parse":
        parsers = {
            "policy": Policy.from_dict,
            "requirement": Requirement.from_dict,
            "capability": Capability.from_dict,
            "voucher": CompatibilityVoucher.from_dict,
        }
        with pytest.raises(GenomeExecutionContractError) as exc_info:
            parsers[case["target"]](case["payload"])
        return {"error_code": exc_info.value.code}
    raise ValueError(f"unknown stage: {stage}")


def test_contract_boundary() -> None:
    """Reject same-version capability omission and pin exact proven digest."""
    exact_case = _get_case("exact_proven_match")
    pinned = exact_case["expected"]["digest"]
    req = Requirement.from_dict(exact_case["requirement"])
    proven_cap = Capability.from_dict(exact_case["capability"])
    missing_cap = proven_cap.model_copy(
        update={
            "proven_capabilities": tuple(
                cap
                for cap in proven_cap.proven_capabilities
                if cap != "controlled_retry"
            )
        }
    )

    proven = negotiate(req, proven_cap)
    missing = negotiate(req, missing_cap)

    assert missing.allowed is False
    assert "missing_required_capability" in missing.rejection_reasons
    assert missing.digest is None
    assert proven.allowed and proven.digest == pinned


def test_cases_json_dual_independent_parsers() -> None:
    """Ensure Bot and independent stdlib peer agree on every vector."""
    doc = _load_cases_doc()
    assert doc["schema_version"] == 1
    assert doc["contract_name"] == "genome-execution"
    assert doc["contract_generation"] == 1
    assert len(doc["cases"]) >= 30

    seen_ids: set[str] = set()
    for case in doc["cases"]:
        case_id = case["id"]
        assert case_id not in seen_ids
        seen_ids.add(case_id)
        expected = case["expected"]
        bot_out = _bot_evaluate_case(case)
        peer_out = _peer_evaluate_case(case)
        assert bot_out == expected, f"bot mismatch on {case_id}: {bot_out}"
        assert peer_out == expected, f"peer mismatch on {case_id}: {peer_out}"
        assert bot_out == peer_out, f"parser drift on {case_id}"


def test_tampered_expected_digest_and_capability_caught() -> None:
    """Confirm mutations to pinned digests or capabilities fail both checks."""
    exact_case = copy.deepcopy(_get_case("exact_proven_match"))
    orig = exact_case["expected"]["digest"]
    tampered_digest = copy.deepcopy(exact_case)
    tampered_digest["expected"]["digest"] = (
        "0" if orig[0] != "0" else "1"
    ) + orig[1:]
    assert _bot_evaluate_case(tampered_digest) != tampered_digest["expected"]
    assert _peer_evaluate_case(tampered_digest) != tampered_digest["expected"]

    tampered_cap = copy.deepcopy(exact_case)
    tampered_cap["capability"]["proven_capabilities"].pop()
    assert _bot_evaluate_case(tampered_cap) != tampered_cap["expected"]
    assert _peer_evaluate_case(tampered_cap) != tampered_cap["expected"]


def test_round_trip_serialization_and_digest_builders() -> None:
    """Verify canonical JSON round-trips and digest helpers are stable."""
    exact_case = _get_case("exact_proven_match")
    voucher_case = _get_case("same_generation_bidirectional_voucher")
    req = Requirement.from_dict(exact_case["requirement"])
    cap = Capability.from_dict(voucher_case["capability"])

    assert Requirement.from_dict(req.to_dict()) == req
    assert Capability.from_dict(cap.to_dict()) == cap
    assert req.policy.with_digest() == req.policy
    assert cap.compatibility_voucher is not None
    assert cap.compatibility_voucher.with_digest() == cap.compatibility_voucher


def test_direct_python_edge_rejections() -> None:
    """Cover direct Python mutations, parse errors, and policy boundaries."""
    exact_case = _get_case("exact_proven_match")
    req = Requirement.from_dict(exact_case["requirement"])
    cap = Capability.from_dict(exact_case["capability"])

    def _reasons(r_mod: Requirement, c_mod: Capability) -> tuple[str, ...]:
        return negotiate(r_mod, c_mod).rejection_reasons

    assert "unknown_capability" in _reasons(
        req,
        cap.model_copy(
            update={"proven_capabilities": cap.proven_capabilities + ("x",)}
        ),
    )
    assert "duplicate_capability" in _reasons(
        req,
        cap.model_copy(
            update={
                "proven_capabilities": cap.proven_capabilities
                + (cap.proven_capabilities[0],)
            }
        ),
    )
    assert "empty_required_capabilities" in _reasons(
        req.model_copy(update={"required_capabilities": ()}), cap
    )
    assert "contract_name_mismatch" in _reasons(
        req.model_copy(update={"contract_name": "other"}), cap
    )
    assert "app_id_mismatch" in _reasons(
        req, cap.model_copy(update={"app_id": "other-app"})
    )
    assert "time_unit_mismatch" in _reasons(
        req, cap.model_copy(update={"time_unit": "minutes"})
    )
    assert "mount_isolation_mismatch" in _reasons(
        req,
        cap.model_copy(
            update={"mount_isolation_mode": "scoped_storage_grant"}
        ),
    )
    assert "supervision_not_ready" in _reasons(
        req, cap.model_copy(update={"supervision_state": "unready"})
    )
    assert "supervision_signaling_missing" in _reasons(
        req.model_copy(update={"supervision_required": True}),
        cap.model_copy(update={"supervision_state": "ready"}),
    )
    assert "tier_not_supported" in _reasons(
        req, cap.model_copy(update={"supported_tiers": ("medium",)})
    )
    assert "duplicate_supported_tier" in _reasons(
        req, cap.model_copy(update={"supported_tiers": ("small", "small")})
    )
    assert "latest_fallback_forbidden" in _reasons(
        req, cap.model_copy(update={"quota_policy_version": "latest"})
    )

    bad_ret = req.policy.model_copy(
        update={
            "retention": RetentionPolicy(
                success_workspace_hours=24,
                failed_workspace_days=7,
                supervision_features_days=60,
                supervision_aggregates_days=30,
                continuation_material_days=7,
            )
        }
    ).with_digest()
    assert "policy_retention_contradiction" in validate_policy(bad_ret)

    zero_ret = req.policy.model_copy(
        update={
            "retention": RetentionPolicy(
                success_workspace_hours=0,
                failed_workspace_days=7,
                supervision_features_days=30,
                supervision_aggregates_days=180,
                continuation_material_days=7,
            )
        }
    ).with_digest()
    assert "policy_invalid_retention" in validate_policy(zero_ret)
    assert "policy_empty_authorized_tiers" in validate_policy(
        req.policy.model_copy(update={"authorized_tiers": ()}).with_digest()
    )
    assert "policy_duplicate_tier" in validate_policy(
        req.policy.model_copy(
            update={"authorized_tiers": ("small", "small")}
        ).with_digest()
    )
    assert "policy_invalid_late_delivery_attempts" in validate_policy(
        req.policy.model_copy(
            update={"late_delivery_max_attempts": 0}
        ).with_digest()
    )
    assert "policy_invalid_late_delivery_window" in validate_policy(
        req.policy.model_copy(
            update={"late_delivery_window_seconds": 300}
        ).with_digest()
    )
    assert "policy_remote_window_out_of_bounds" in validate_policy(
        req.policy.model_copy(
            update={"max_remote_execution_seconds": 86300}
        ).with_digest()
    )
    assert "policy_digest_invalid" in validate_policy(
        req.policy.model_copy(update={"policy_digest": "not-sha256"})
    )

    with pytest.raises(GenomeExecutionContractError) as exc_bool:
        bad_raw = copy.deepcopy(exact_case["requirement"])
        bad_raw["contract_generation"] = True
        Requirement.from_dict(bad_raw)
    assert exc_bool.value.code == "invalid_type"

    with pytest.raises(GenomeExecutionContractError) as exc_non_dict:
        Policy.from_dict(["not", "a", "dict"])
    assert exc_non_dict.value.code == "invalid_type"

    voucher_case = _get_case("same_generation_bidirectional_voucher")
    v_req = Requirement.from_dict(voucher_case["requirement"])
    v_cap = Capability.from_dict(voucher_case["capability"])
    assert v_cap.compatibility_voucher is not None
    wrong_gen = v_cap.compatibility_voucher.model_copy(
        update={"contract_generation": 2}
    ).with_digest()
    assert "compatibility_generation_mismatch" in _reasons(
        v_req, v_cap.model_copy(update={"compatibility_voucher": wrong_gen})
    )
    bad_ev = v_cap.compatibility_voucher.model_copy(
        update={"evidence_digest": "bad"}
    ).with_digest()
    assert "compatibility_evidence_digest_invalid" in _reasons(
        v_req, v_cap.model_copy(update={"compatibility_voucher": bad_ev})
    )
    assert "runtime_manifest_digest_mismatch" in _reasons(
        v_req,
        v_cap.model_copy(
            update={
                "runtime_version": v_req.runtime_version,
                "runtime_manifest_digest": "a" * 64,
            }
        ),
    )
    assert "app_spec_digest_mismatch" in _reasons(
        v_req,
        v_cap.model_copy(
            update={
                "app_version": v_req.app_version,
                "app_spec_digest": "b" * 64,
            }
        ),
    )

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Strict 5-hop provenance chain verifier for C5 intervention observations.

Verifies ``profile_field -> wrapper -> branch -> final_request -> witness``
with strict JSON/UTF-8 decoding, exact ``(stage_key, role)`` binding match,
non-null model/digest/deployment enforcement, and non-masking coupling checks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import (
    ID_PATTERN,
    SHA256_PATTERN,
    Row,
    Rows,
    freeze_row,
)

from . import recording as rec
from ._intervention_catalog import scan_score_blind
from .recording import fail, word_set

__all__ = [
    "CONTINUED_ALLOWED",
    "CONTINUED_REQ",
    "EXECUTED_STATUSES",
    "OBSERVATION_STATUSES",
    "index_bindings",
    "match_binding",
    "verify_provenance_chain",
]

CONTINUED_REQ: Final[frozenset[str]] = word_set(
    "unit_index work_unit_id stage_key source_run_id bound_model verified "
    "unit_status checkpoint_ref output_digest provenance_digest"
)
CONTINUED_ALLOWED: Final[frozenset[str]] = CONTINUED_REQ | word_set(
    "source_cell_id role expected_output_digest "
    "consumed_upstream_output_digest"
)

OBSERVATION_STATUSES: Final[tuple[str, ...]] = (
    "unreachable",
    "skipped",
    "missing",
    "failed",
    "succeeded",
    "substituted",
)
_STATUS_SET: Final[frozenset[str]] = frozenset(OBSERVATION_STATUSES)
EXECUTED_STATUSES: Final[frozenset[str]] = word_set(
    "succeeded failed substituted"
)
_OBS_REQ: Final[frozenset[str]] = word_set("stage_key unit_status")
_OBS_ALLOWED: Final[frozenset[str]] = _OBS_REQ | word_set(
    "stage_id stage_entry_seq node_name role unit_index work_unit_id "
    "profile_field wrapper branch final_request witness"
)
_HOP_NAMES: Final[tuple[str, ...]] = (
    "profile_field",
    "wrapper",
    "branch",
    "final_request",
    "witness",
)
_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def index_bindings(
    bindings: Rows,
) -> tuple[Row, dict[tuple[str, str], Row], dict[str, list[Row]]]:
    """Index validated binding rows by ``(stage_key, role)`` and stage."""
    if not rec.is_sequence(bindings) or not bindings:
        fail("empty_bindings", "bindings")
    by_pair: dict[tuple[str, str], Row] = {}
    by_stage: dict[str, list[Row]] = {}
    for idx, row in enumerate(bindings):
        if not isinstance(row, Mapping):
            fail("invalid_type", f"bindings[{idx}]")
        s_key = rec.require_token(
            row.get("stage_key"), "id", f"bindings[{idx}].stage_key"
        )
        role = rec.require_token(
            row.get("role"), "id", f"bindings[{idx}].role"
        )
        by_pair[(s_key, role)] = row
        by_stage.setdefault(s_key, []).append(row)
    return bindings[0], by_pair, by_stage


def match_binding(
    obs: Mapping[str, Any],
    by_pair: Mapping[tuple[str, str], Row],
    by_stage: Mapping[str, list[Row]],
) -> Row | None:
    """Resolve an unambiguous catalog binding strictly by ``(stage, role)``."""
    s_key = str(obs["stage_key"])
    role = obs.get("role")
    if role is not None:
        if not isinstance(role, str):
            return None
        return by_pair.get((s_key, role))
    candidates = by_stage.get(s_key, ())
    return candidates[0] if len(candidates) == 1 else None


def _check_coupling_flags(
    obs: Mapping[str, Any], binding: Row, breaks: list[str]
) -> None:
    prof = obs.get("profile_field")
    branch = obs.get("branch")
    wrapper = obs.get("wrapper")
    final_req = obs.get("final_request")
    if isinstance(wrapper, Mapping) and wrapper.get("coupled_overrides"):
        breaks.append("wrapper_coupled_override")
    if isinstance(branch, Mapping):
        for flag, code in (
            (
                "external_service_changed",
                "external_service_coupling_violation",
            ),
            ("routing_changed", "routing_coupling_violation"),
            ("rerank_changed", "rerank_coupling_violation"),
        ):
            if branch.get(flag) is True:
                breaks.append(code)
    if not isinstance(final_req, Mapping):
        return
    ret_raw = final_req.get("retrieval_calls")
    ret_calls = (
        0
        if ret_raw is None
        else rec.require_int(
            ret_raw, "observation.final_request.retrieval_calls", minimum=0
        )
    )
    if str(binding.get("workflow_family")) == "chat" and ret_calls > 0:
        breaks.append("unexpected_retrieval_coupling")
    ext_raw = final_req.get("external_rerank_calls")
    ext_calls = (
        0
        if ext_raw is None
        else rec.require_int(
            ext_raw,
            "observation.final_request.external_rerank_calls",
            minimum=0,
        )
    )
    if ext_calls > 0:
        is_rerank = str(binding.get("component_kind")) == "rerank"
        pol = (
            prof.get("external_rerank_policy")
            if isinstance(prof, Mapping)
            else None
        )
        if not is_rerank or pol == "off":
            breaks.append("rerank_coupling_violation")


def _extract_five_hops(
    obs: Mapping[str, Any], breaks: list[str]
) -> tuple[Mapping[str, Any], ...] | None:
    hops = tuple(obs.get(k) for k in _HOP_NAMES)
    if isinstance(hops[0], Mapping) and not any(
        isinstance(x, Mapping) for x in (hops[1], hops[3], hops[4])
    ):
        breaks.append("profile_only_unverified")
        return None
    missing = [
        f"missing_hop_{name}"
        for name, hop in zip(_HOP_NAMES, hops, strict=True)
        if not isinstance(hop, Mapping)
    ]
    if missing:
        breaks.extend(missing)
        return None
    return tuple(h for h in hops if isinstance(h, Mapping))


def _check_profile_and_wrapper(
    obs: Mapping[str, Any],
    hops: tuple[Mapping[str, Any], ...],
    binding: Row,
    breaks: list[str],
) -> None:
    prof, wrap = hops[0], hops[1]
    is_model = str(binding["component_kind"]) == "model_stage"
    prof_m, wrap_m = prof.get("expected_bound_model"), wrap.get("bound_model")
    checks = (
        (
            prof.get("workflow_family") != binding["workflow_family"],
            "profile_workflow_family_mismatch",
        ),
        (
            prof.get("stage_key") != binding["stage_key"],
            "profile_stage_mismatch",
        ),
        (
            prof.get("role") != binding["role"],
            "profile_role_mismatch",
        ),
        (
            prof.get("node_name") != binding["node_name"],
            "profile_node_mismatch",
        ),
        (
            obs.get("node_name") is not None
            and obs.get("node_name") != binding["node_name"],
            "branch_node_mismatch",
        ),
        (
            prof.get("workflow_version") != binding["workflow_version"],
            "profile_workflow_version_mismatch",
        ),
        (
            wrap.get("workflow_version") is not None
            and wrap.get("workflow_version") != binding["workflow_version"],
            "wrapper_workflow_version_mismatch",
        ),
        (
            wrap.get("stage_key") != prof.get("stage_key"),
            "wrapper_stage_mismatch",
        ),
        (wrap.get("role") != prof.get("role"), "wrapper_role_mismatch"),
        (is_model and not _is_id(prof_m), "missing_profile_bound_model"),
        (is_model and not _is_id(wrap_m), "missing_wrapper_bound_model"),
        (wrap_m != prof_m, "wrapper_model_mismatch"),
        (
            wrap.get("cache_isolation_active") is not True,
            "wrapper_cache_not_isolated",
        ),
    )
    breaks.extend(code for failed, code in checks if failed)


def _check_branch_hop(
    obs: Mapping[str, Any],
    hops: tuple[Mapping[str, Any], ...],
    binding: Row,
    breaks: list[str],
) -> None:
    wrap, branch = hops[1], hops[2]
    b_uidx = branch.get("unit_index")
    b_seq = branch.get("stage_entry_seq")
    checks = (
        (
            branch.get("node_name") != binding["node_name"],
            "branch_node_mismatch",
        ),
        (
            branch.get("stage_key") != wrap.get("stage_key"),
            "branch_stage_mismatch",
        ),
        (
            branch.get("unit_status") != str(obs["unit_status"]),
            "branch_status_mismatch",
        ),
        (
            b_uidx is not None
            and (
                isinstance(b_uidx, bool) or b_uidx != obs.get("unit_index", 1)
            ),
            "branch_unit_index_mismatch",
        ),
        (
            b_seq is not None
            and (
                isinstance(b_seq, bool)
                or b_seq != obs.get("stage_entry_seq", 1)
            ),
            "branch_entry_seq_mismatch",
        ),
        (
            branch.get("execution_occurred") is not True,
            "branch_execution_flag_mismatch",
        ),
    )
    breaks.extend(code for failed, code in checks if failed)


def _check_request_witness(
    obs: Mapping[str, Any],
    hops: tuple[Mapping[str, Any], ...],
    binding: Row,
    breaks: list[str],
) -> tuple[str | None, str | None]:
    req, wit = hops[3], hops[4]
    is_model = str(binding["component_kind"]) == "model_stage"
    req_m, req_d = req.get("bound_model"), req.get("request_digest")
    req_dep = req.get("deployment_verified_version")
    wit_dep = wit.get("deployment_verified_version")
    bind_dep = binding.get("expected_deployment_version")
    prof_dep = hops[0].get("expected_deployment_version")
    checks = (
        (not _is_id(req.get("dispatch_id")), "missing_dispatch_id"),
        (is_model and not _is_id(req_m), "missing_final_request_model"),
        (req_m != hops[1].get("bound_model"), "final_request_model_mismatch"),
        (not _is_sha256(req_d), "missing_request_digest"),
        (
            wit.get("dispatch_id") != req.get("dispatch_id"),
            "witness_dispatch_mismatch",
        ),
        (
            not _is_sha256(wit.get("request_digest"))
            or wit.get("request_digest") != req_d,
            "witness_digest_mismatch",
        ),
        (
            (is_model or req_m is not None)
            and (
                not _is_id(wit.get("observed_model"))
                or wit.get("observed_model") != req_m
            ),
            "witness_model_mismatch",
        ),
        (
            obs["unit_status"] == "succeeded"
            and wit.get("dispatch_confirmation") != "confirmed_sent",
            "witness_unconfirmed",
        ),
        (
            prof_dep is not None and req_dep != prof_dep,
            "deployment_version_mismatch",
        ),
        (
            req_dep is not None and wit_dep != req_dep,
            "witness_deployment_mismatch",
        ),
        (
            bind_dep is not None
            and (req_dep != bind_dep or wit_dep != bind_dep),
            "deployment_version_mismatch",
        ),
    )
    breaks.extend(code for failed, code in checks if failed)
    return (
        req_m if _is_id(req_m) else None,
        req_dep if _is_id(req_dep) else None,
    )


def _check_non_executed_hops(
    obs: Mapping[str, Any], breaks: list[str]
) -> None:
    branch = obs.get("branch")
    req = obs.get("final_request")
    wit = obs.get("witness")
    conflict = (
        (
            isinstance(branch, Mapping)
            and branch.get("execution_occurred") is True
        )
        or (
            isinstance(wit, Mapping)
            and wit.get("dispatch_confirmation") == "confirmed_sent"
        )
        or (isinstance(req, Mapping) and req.get("dispatch_id") is not None)
    )
    if conflict:
        breaks.append("non_executed_status_conflict")


def verify_provenance_chain(observation: Row, bindings: Rows) -> Row:
    """Verify the 5-hop provenance chain for one stage/unit observation."""
    if not isinstance(observation, Mapping):
        fail("invalid_type", "observation")
    scan_score_blind(observation, "observation")
    obj = rec.thaw_strict_json(observation, "observation")
    rec.encode_canonical_json(obj, "observation")
    rec.validate_option_keys(
        obj, required=_OBS_REQ, allowed=_OBS_ALLOWED, prefix="observation"
    )
    status = obj["unit_status"]
    if not isinstance(status, str) or status not in _STATUS_SET:
        fail("invalid_value", "observation.unit_status")
    s_key = rec.require_token(obj["stage_key"], "id", "observation.stage_key")
    entry_seq = rec.require_int(
        obj.get("stage_entry_seq", 1), "observation.stage_entry_seq", minimum=1
    )
    unit_idx = rec.require_int(
        obj.get("unit_index", 1), "observation.unit_index", minimum=0
    )
    _, by_pair, by_stage = index_bindings(bindings)
    binding = match_binding(obj, by_pair, by_stage)
    breaks: list[str] = []
    obs_model: str | None = None
    obs_dep: str | None = None
    if binding is None:
        breaks.append("unregistered_stage_observation")
    else:
        _check_coupling_flags(obj, binding, breaks)
        if status in EXECUTED_STATUSES:
            hops = _extract_five_hops(obj, breaks)
            if hops is not None:
                _check_profile_and_wrapper(obj, hops, binding, breaks)
                _check_branch_hop(obj, hops, binding, breaks)
                obs_model, obs_dep = _check_request_witness(
                    obj, hops, binding, breaks
                )
        else:
            _check_non_executed_hops(obj, breaks)
    dedup_breaks = tuple(dict.fromkeys(breaks))
    return freeze_row(
        {
            "verified": len(dedup_breaks) == 0,
            "breaks": dedup_breaks,
            "stage_key": s_key,
            "stage_id": obj.get("stage_id"),
            "stage_entry_seq": entry_seq,
            "unit_index": unit_idx,
            "work_unit_id": obj.get("work_unit_id"),
            "unit_status": status,
            "observed_bound_model": obs_model,
            "observed_deployment_version": obs_dep,
            "expected_bound_model": (
                None
                if binding is None
                else binding.get("expected_bound_model")
            ),
            "expected_deployment_version": (
                None
                if binding is None
                else binding.get("expected_deployment_version")
            ),
            "targeted": (
                False if binding is None else bool(binding["targeted"])
            ),
            "expected_action": (
                "unknown"
                if binding is None
                else str(binding["expected_action"])
            ),
            "component_kind": (
                "unknown"
                if binding is None
                else str(binding["component_kind"])
            ),
        }
    )

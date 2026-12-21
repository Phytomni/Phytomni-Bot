# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 blind projection reader and single-turn cell runner.

Validates ``c5-plan-v1`` projections against external bindings and
pre-registered trust locks prior to dispatch, enforces server-side profile
allowlists and blinding/visibility boundaries, and schedules cell runs over
the shared ``Recorder`` and optional independent ``WitnessSink``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any, Final, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    SHA256_PATTERN,
    Row,
    Rows,
    RunConfigContractError,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    load_strict_json_bytes,
)
from mcp_server_phytomni.contracts.run_digests import (
    assigned_cell_set_digest,
    context_digest,
    input_digest,
)

from . import recording as rec
from ._intervention_catalog import build_cell_intervention_spec
from ._recovery_types import reject_blind_keys, reject_secret_keys
from ._runner_dispatch import (
    dispatch_cell,
    notify_witness,
    run_controlled_data_agent,
)
from .dialogue import advance_turn, route_turn
from .export import record_cell_facts
from .intervention import bind_intervention, replay_stage
from .recording import RunContext, fail, word_set
from .recovery import check_holder_boundary

__all__ = [
    "ProjectionOptions",
    "advance_turn",
    "read_projection",
    "replay_stage",
    "route_turn",
    "run_cell",
    "run_controlled_data_agent",
    "run_projection",
]

_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)
_PROJ_OPTION_KEYS: Final[frozenset[str]] = word_set(
    "allowed_profiles expected_shas now_ts trust_registry "
    "min_authority_generation revoked_generations"
)
_SHA_FIELDS: Final[frozenset[str]] = word_set(
    "def_sha plan_sha producer_sha reader_sha"
)
_SCHEMAS: Final[dict[str, frozenset[str]]] = {
    "trust": word_set(
        "schema_version experiment_id executor_repo batch_id observation_id "
        "authority_generation holder_ref def_sha plan_sha producer_sha "
        "reader_sha contract_version projection_protocol_version plan_digest "
        "projection_digest allowed_scope valid_from_ts valid_until_ts revoked"
    ),
    "binding": word_set(
        "schema_version projection_protocol_version experiment_id "
        "executor_repo batch_id observation_id plan_digest projection_digest"
    ),
    "projection": word_set(
        "schema_version projection_protocol_version experiment_id plan_digest "
        "executor_repo batch_id assigned_cell_set_digest assigned_cells arms "
        "scenarios retry_and_output_rules stopping_rules projection_digest"
    ),
    "arm": word_set(
        "arm_id requested_config workflow_profile model_profile "
        "intervention_scope stage_key evidence_mode execution_mode entry_mode "
        "randomness_protocol"
    ),
    "scenario": word_set(
        "scenario_id question_id input_source_stratum initial_goal_id "
        "initial_goal_digest material_refs script_digest script_rules "
        "budget_policy"
    ),
    "cell": word_set(
        "cell_id scenario_id replicate_id arm_id cohort_tier sampling_rule_id "
        "seed_requested"
    ),
    "budget": word_set("turn_tool_cap scenario_tool_cap max_turns unit"),
    "retry": word_set(
        "allow_unplanned_rerun canonical_output_role max_business_attempts"
    ),
    "stopping": word_set(
        "halt_on_drift halt_on_budget_unknown max_consecutive_infra_failures"
    ),
}
_OVERRIDE_KEYS: Final[frozenset[str]] = word_set(
    "api_base api_key base_url credentials endpoint headers model_url "
    "observation_mode override overrides provider secret token"
)
_FUTURE_BRANCH_KEYS: Final[frozenset[str]] = word_set(
    "branch_prompts_in_input embed_branches_in_prompt embed_future_branches "
    "expose_future_branches future_branch_prompts future_branches "
    "future_turns include_future_branches inject_future_turns "
    "inject_into_prompt next_turn_prompt prompt_append prompt_future_branches "
    "prompt_inject visible_future_turns"
)
_ENUMS: Final[dict[str, str]] = {
    "allowed_scope": "offline_synthetic controlled_real",
    "intervention_scope": "none full_workflow single_stage external_nl2sql",
    "evidence_mode": "none fixed_evidence matched_retrieval_autonomous",
    "execution_mode": "product_baseline controlled_experiment",
    "entry_mode": "direct_agent expert_auto",
    "randomness_protocol": "seed_controlled natural_random",
    "input_source_stratum": "baseline candidate independent none",
    "cohort_tier": "core stratified_extension",
}
_TRUST_MATCH_FIELDS: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo batch_id projection_protocol_version "
    "plan_digest projection_digest"
)
_SAFE_PROJECTION_SCHEMA_KEYS: Final[frozenset[str]] = frozenset().union(
    *(
        _SCHEMAS[k]
        for k in word_set("projection arm scenario cell budget retry stopping")
    )
)
_TRUST_PART_KEYS: Final[tuple[str, ...]] = (
    "experiment_id",
    "executor_repo",
    "batch_id",
    "observation_id",
)
_TRUST_BODY_KEYS: Final[frozenset[str]] = _SCHEMAS["trust"] - {"revoked"}


class ProjectionOptions(TypedDict, total=False):
    """Optional verification controls for ``read_projection``."""

    allowed_profiles: Mapping[str, Row] | None
    expected_shas: Mapping[str, str] | None
    now_ts: str | None
    trust_registry: Sequence[Row] | None
    min_authority_generation: int | None
    revoked_generations: Collection[int]


def _require_exact_keys(raw: Any, schema: str, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    obj = rec.thaw_strict_json(raw, path)
    req = _SCHEMAS[schema]
    rec.validate_option_keys(obj, required=req, allowed=req, prefix=path)
    return obj


def _require_header(
    obj: Mapping[str, Any], path: str, *, allow_any_executor: bool = False
) -> None:
    sv = obj["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", f"{path}.schema_version")
    if obj["projection_protocol_version"] != rec.PROJECTION_PROTOCOL_VERSION:
        fail("invalid_protocol_version", f"{path}.projection_protocol_version")
    valid_exec = ("bot", "manuscript") if allow_any_executor else ("bot",)
    if obj["executor_repo"] not in valid_exec:
        fail("invalid_executor", f"{path}.executor_repo")


def _check_fields(obj: Mapping[str, Any], path: str, **groups: str) -> None:
    for kind, gkey in (
        ("id", "ids"),
        ("sha256", "shas"),
        ("commit", "commits"),
        ("ts", "ts"),
    ):
        for key in groups.get(gkey, "").split():
            rec.require_token(obj[key], kind, f"{path}.{key}")
    for key in groups.get("bools", "").split():
        rec.require_bool(obj[key], f"{path}.{key}")
    for key in groups.get("non_neg", "").split():
        rec.require_int(obj[key], f"{path}.{key}", minimum=0)
    for key in groups.get("pos_ints", "").split():
        rec.require_int(obj[key], f"{path}.{key}", minimum=1)
    for key in groups.get("enums", "").split():
        val = obj[key]
        if not isinstance(val, str) or val not in _ENUMS[key].split():
            fail(f"invalid_{key.replace('_source_', '_')}", f"{path}.{key}")


def _iter_ordered(
    raw: Any,
    schema: str,
    id_key: str,
    dup_code: str,
    path: str,
) -> list[tuple[str, str, dict[str, Any]]]:
    if not rec.is_sequence(raw):
        fail("invalid_type", path)
    items: list[tuple[str, str, dict[str, Any]]] = []
    seen: set[str] = set()
    prev: str | None = None
    for idx, entry in enumerate(raw):
        p = f"{path}[{idx}]"
        obj = _require_exact_keys(entry, schema, p)
        item_id = rec.require_token(obj[id_key], "id", f"{p}.{id_key}")
        if item_id in seen:
            fail(dup_code, f"{p}.{id_key}")
        if prev is not None and item_id < prev:
            fail("projection_order_invalid", f"{p}.{id_key}")
        seen.add(item_id)
        prev = item_id
        items.append((p, item_id, obj))
    return items


def _check_cond_id(
    needed: bool, value: Any, codes: tuple[str, str], path: str
) -> None:
    if needed:
        if value is None:
            fail(codes[0], path)
        rec.require_token(value, "id", path)
    elif value is not None:
        fail(codes[1], path)


def _validate_trust_lock(
    raw: Any, path: str = "trust", *, allow_any_executor: bool = False
) -> dict[str, Any]:
    trust = _require_exact_keys(raw, "trust", path)
    _require_header(trust, path, allow_any_executor=allow_any_executor)
    _check_fields(
        trust,
        path,
        ids="experiment_id batch_id observation_id holder_ref",
        shas="plan_digest projection_digest",
        commits="def_sha plan_sha producer_sha reader_sha",
        ts="valid_from_ts valid_until_ts",
        pos_ints="authority_generation contract_version",
        bools="revoked",
        enums="allowed_scope",
    )
    if trust["valid_from_ts"] >= trust["valid_until_ts"]:
        fail("invalid_validity_window", f"{path}.valid_until_ts")
    return trust


def _index_trust_registry(
    registry: Sequence[Row],
) -> tuple[
    dict[tuple[tuple[str, ...], int], dict[str, Any]],
    dict[tuple[str, ...], int],
]:
    if not rec.is_sequence(registry):
        fail("invalid_type", "trust_registry")
    by_claim: dict[tuple[tuple[str, ...], int], dict[str, Any]] = {}
    max_gen: dict[tuple[str, ...], int] = {}
    for idx, entry_raw in enumerate(registry):
        entry = _validate_trust_lock(
            entry_raw, f"trust_registry[{idx}]", allow_any_executor=True
        )
        part = tuple(str(entry[k]) for k in _TRUST_PART_KEYS)
        egen = int(entry["authority_generation"])
        prev = by_claim.get((part, egen))
        if prev is not None:
            if any(prev[k] != entry[k] for k in _TRUST_BODY_KEYS):
                fail("trust_lock_conflict", f"trust_registry[{idx}]")
            if entry["revoked"]:
                prev["revoked"] = True
        else:
            by_claim[(part, egen)] = dict(entry)
        max_gen[part] = max(max_gen.get(part, 0), egen)
    return by_claim, max_gen


def _check_trust_registry(
    trust: Mapping[str, Any], registry: Sequence[Row]
) -> None:
    by_claim, max_gen = _index_trust_registry(registry)
    part = tuple(str(trust[k]) for k in _TRUST_PART_KEYS)
    gen = int(trust["authority_generation"])
    reg = by_claim.get((part, gen))
    if reg is not None and any(reg[k] != trust[k] for k in _TRUST_BODY_KEYS):
        fail("trust_lock_conflict", "trust")
    if (reg is not None and reg["revoked"]) or trust["revoked"]:
        fail("revoked_trust_lock", "trust.revoked")
    if max_gen.get(part, 0) > gen:
        fail("stale_authority_generation", "trust.authority_generation")


def _check_trust_controls(
    trust: Mapping[str, Any], options: Mapping[str, Any]
) -> None:
    if options.get("trust_registry") is not None:
        _check_trust_registry(trust, options["trust_registry"])
    elif trust["revoked"]:
        fail("revoked_trust_lock", "trust.revoked")
    gen = int(trust["authority_generation"])
    min_gen = options.get("min_authority_generation")
    if min_gen is not None and gen < rec.require_int(
        min_gen, "min_authority_generation", minimum=1
    ):
        fail("stale_authority_generation", "trust.authority_generation")
    rgens = options.get("revoked_generations", ())
    if not rec.is_collection(rgens):
        fail("invalid_type", "revoked_generations")
    for idx, rg in enumerate(rgens):
        if (
            rec.require_int(rg, f"revoked_generations[{idx}]", minimum=1)
            == gen
        ):
            fail("revoked_trust_lock", "trust.authority_generation")
    _check_shas_and_window(trust, options)


def _check_shas_and_window(
    trust: Mapping[str, Any], options: Mapping[str, Any]
) -> None:
    exp_shas = options.get("expected_shas")
    if exp_shas is not None:
        if not isinstance(exp_shas, Mapping):
            fail("invalid_type", "expected_shas")
        if not exp_shas:
            fail("empty_collection", "expected_shas")
        for key, val in exp_shas.items():
            if key not in _SHA_FIELDS:
                fail("unexpected_field", "expected_shas.<key>")
            if trust[key] != rec.require_token(
                val, "commit", f"expected_shas.{key}"
            ):
                fail("commit_sha_mismatch", f"trust.{key}")
    now_ts = options.get("now_ts")
    if now_ts is not None:
        now = rec.require_token(now_ts, "ts", "now_ts")
        if now < trust["valid_from_ts"]:
            fail("trust_lock_not_yet_valid", "trust.valid_from_ts")
        if now > trust["valid_until_ts"]:
            fail("trust_lock_expired", "trust.valid_until_ts")


def _validate_binding(raw: Any, trust: Mapping[str, Any]) -> None:
    binding = _require_exact_keys(raw, "binding", "binding")
    _require_header(binding, "binding")
    _check_fields(
        binding,
        "binding",
        ids="experiment_id batch_id observation_id",
        shas="plan_digest projection_digest",
    )
    for field in sorted(_TRUST_MATCH_FIELDS | {"observation_id"}):
        if binding[field] != trust[field]:
            fail("trust_binding_mismatch", f"binding.{field}")


def _scan_forbidden_keys(
    node: Any, path: str, *, redact_open: bool = False
) -> None:
    if isinstance(node, Mapping):
        for raw_key, item in node.items():
            key, low = str(raw_key), str(raw_key).lower()
            if low in rec.FORBIDDEN_PROJECTION_KEYS:
                fail("forbidden_projection_key", f"{path}.{low}")
            if low in _OVERRIDE_KEYS:
                fail("forbidden_override", f"{path}.{low}")
            is_safe = not redact_open and key in _SAFE_PROJECTION_SCHEMA_KEYS
            seg = key if is_safe else "<key>"
            _scan_forbidden_keys(
                item,
                f"{path}.{seg}",
                redact_open=not is_safe or key == "script_rules",
            )
    elif rec.is_sequence(node):
        for idx, item in enumerate(node):
            _scan_forbidden_keys(
                item, f"{path}[{idx}]", redact_open=redact_open
            )


def _is_empty_branch_flag(item: Any) -> bool:
    if item is None or item is False:
        return True
    if isinstance(item, (int, float)):
        return False
    return item in ("", [], (), {})


def _check_script_rules_visibility(
    rules: Any, path: str, *, max_turns: int
) -> None:
    if rules is None:
        return
    if not isinstance(rules, Mapping):
        fail("invalid_type", path)
    stack: list[tuple[Any, str]] = [(rules, path)]
    while stack:
        node, cur = stack.pop()
        if isinstance(node, Mapping):
            for key, item in node.items():
                low = str(key).lower()
                if low in _FUTURE_BRANCH_KEYS and not _is_empty_branch_flag(
                    item
                ):
                    fail("future_branch_leak", cur)
                if low == "allowed_visible_turns":
                    _validate_visible_turns(
                        item, f"{cur}.allowed_visible_turns", max_turns
                    )
                else:
                    stack.append((item, f"{cur}.<key>"))
        elif rec.is_sequence(node):
            stack.extend((item, f"{cur}[{i}]") for i, item in enumerate(node))


def _validate_visible_turns(value: Any, path: str, max_turns: int) -> None:
    if not rec.is_sequence(value) or not value:
        fail("future_branch_leak", path)
    for item in value:
        if isinstance(item, bool) or (
            item != "current"
            and not (isinstance(item, int) and item == 1 and max_turns >= 1)
        ):
            fail("future_branch_leak", path)


def _validate_arms(
    raw_arms: Any, allowed_profiles: Mapping[str, Row] | None
) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for p, arm_id, arm in _iter_ordered(
        raw_arms, "arm", "arm_id", "duplicate_arm_id", "projection.arms"
    ):
        _check_fields(
            arm,
            p,
            ids="requested_config workflow_profile model_profile",
            enums=(
                "intervention_scope evidence_mode execution_mode "
                "entry_mode randomness_protocol"
            ),
        )
        _check_cond_id(
            arm["intervention_scope"] == "single_stage",
            arm["stage_key"],
            ("stage_key_required", "stage_key_forbidden"),
            f"{p}.stage_key",
        )
        if allowed_profiles is not None:
            prof = allowed_profiles.get(str(arm["requested_config"]))
            if not isinstance(prof, Mapping):
                fail("unknown_profile", f"{p}.requested_config")
            for key in ("workflow_profile", "model_profile"):
                if prof.get(key) != arm[key]:
                    fail("unknown_profile", f"{p}.{key}")
        by_id[arm_id] = arm
    return by_id


def _validate_scenarios(raw_scenarios: Any) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for p, sc_id, sc in _iter_ordered(
        raw_scenarios,
        "scenario",
        "scenario_id",
        "duplicate_scenario_id",
        "projection.scenarios",
    ):
        _check_fields(
            sc,
            p,
            ids="question_id initial_goal_id",
            shas="initial_goal_digest",
            enums="input_source_stratum",
        )
        rec.require_id_list(sc["material_refs"], f"{p}.material_refs")
        if sc["script_digest"] is not None:
            rec.require_token(
                sc["script_digest"], "sha256", f"{p}.script_digest"
            )
        bp = f"{p}.budget_policy"
        budget = _require_exact_keys(sc["budget_policy"], "budget", bp)
        _check_fields(
            budget,
            bp,
            non_neg="turn_tool_cap scenario_tool_cap",
            pos_ints="max_turns",
        )
        if budget["unit"] != "actual_outbound_attempt":
            fail("invalid_budget_unit", f"{bp}.unit")
        _check_script_rules_visibility(
            sc["script_rules"],
            f"{p}.script_rules",
            max_turns=int(budget["max_turns"]),
        )
        by_id[sc_id] = sc
    return by_id


def _validate_cells(
    projection: Mapping[str, Any],
    arms: Mapping[str, Mapping[str, Any]],
    scenarios: Mapping[str, Mapping[str, Any]],
) -> None:
    seen_keys: set[tuple[str, str, str]] = set()
    used_arms, used_scenarios, cell_ids = set(), set(), []
    for p, cid, cell in _iter_ordered(
        projection["assigned_cells"],
        "cell",
        "cell_id",
        "duplicate_cell_id",
        "projection.assigned_cells",
    ):
        _check_fields(
            cell, p, ids="scenario_id replicate_id arm_id", enums="cohort_tier"
        )
        sc_id, arm_id = str(cell["scenario_id"]), str(cell["arm_id"])
        if sc_id not in scenarios:
            fail("unknown_scenario_id", f"{p}.scenario_id")
        if arm_id not in arms:
            fail("unknown_arm_id", f"{p}.arm_id")
        ckey = (sc_id, str(cell["replicate_id"]), arm_id)
        if ckey in seen_keys:
            fail("duplicate_cell_key", p)
        _check_cond_id(
            cell["cohort_tier"] == "stratified_extension",
            cell["sampling_rule_id"],
            ("sampling_rule_required", "sampling_rule_forbidden"),
            f"{p}.sampling_rule_id",
        )
        seed = cell["seed_requested"]
        if arms[arm_id]["randomness_protocol"] == "seed_controlled":
            if seed is None:
                fail("seed_required", f"{p}.seed_requested")
            rec.require_int(seed, f"{p}.seed_requested", minimum=0)
        elif seed is not None:
            fail("seed_forbidden", f"{p}.seed_requested")
        seen_keys.add(ckey)
        used_arms.add(arm_id)
        used_scenarios.add(sc_id)
        cell_ids.append(cid)
    if used_arms != set(arms) or used_scenarios != set(scenarios):
        fail("projection_reference_mismatch", "projection")
    if (
        assigned_cell_set_digest(cell_ids)
        != projection["assigned_cell_set_digest"]
    ):
        fail(
            "assigned_cell_set_digest_mismatch",
            "projection.assigned_cell_set_digest",
        )


def _validate_rules(projection: Mapping[str, Any]) -> None:
    rp, sp = "projection.retry_and_output_rules", "projection.stopping_rules"
    retry = _require_exact_keys(
        projection["retry_and_output_rules"], "retry", rp
    )
    _check_fields(
        retry,
        rp,
        ids="canonical_output_role",
        pos_ints="max_business_attempts",
        bools="allow_unplanned_rerun",
    )
    if retry["allow_unplanned_rerun"]:
        fail("unplanned_rerun_forbidden", f"{rp}.allow_unplanned_rerun")
    stopping = _require_exact_keys(
        projection["stopping_rules"], "stopping", sp
    )
    _check_fields(
        stopping,
        sp,
        bools="halt_on_drift halt_on_budget_unknown",
        pos_ints="max_consecutive_infra_failures",
    )


def _decode_projection_bytes(data: bytes) -> dict[str, Any]:
    if not isinstance(data, bytes):
        fail("invalid_type", "projection")
    try:
        parsed = load_strict_json_bytes(data)
    except CanonicalJsonError as exc:
        fail(
            "duplicate_key" if "duplicate key" in str(exc) else "invalid_json",
            "projection",
        )
    if not isinstance(parsed, dict):
        fail("invalid_type", "projection")
    return parsed


def read_projection(
    data: bytes,
    binding: Row,
    trust: Row,
    **options: Unpack[ProjectionOptions],
) -> Row:
    """Strictly validate a blind ``c5-plan-v1`` projection before dispatch."""
    rec.validate_option_keys(
        options,
        required=frozenset(),
        allowed=_PROJ_OPTION_KEYS,
        prefix="options",
    )
    raw_projection = _decode_projection_bytes(data)
    clean_trust = _validate_trust_lock(trust, "trust")
    _check_trust_controls(clean_trust, options)
    _validate_binding(binding, clean_trust)
    _scan_forbidden_keys(raw_projection, "projection")

    projection = _require_exact_keys(
        raw_projection, "projection", "projection"
    )
    _require_header(projection, "projection")
    _check_fields(
        projection,
        "projection",
        ids="experiment_id batch_id",
        shas="plan_digest assigned_cell_set_digest projection_digest",
    )
    body = {k: v for k, v in projection.items() if k != "projection_digest"}
    if (
        rec.hash_canonical_json(body, "projection")
        != projection["projection_digest"]
    ):
        fail("projection_digest_mismatch", "projection.projection_digest")
    for field in sorted(_TRUST_MATCH_FIELDS):
        if projection[field] != clean_trust[field]:
            fail("trust_projection_mismatch", f"projection.{field}")
    allowed_profiles = options.get("allowed_profiles")
    if allowed_profiles is not None and not isinstance(
        allowed_profiles, Mapping
    ):
        fail("invalid_type", "allowed_profiles")
    _validate_rules(projection)
    arms = _validate_arms(projection["arms"], allowed_profiles)
    scenarios = _validate_scenarios(projection["scenarios"])
    _validate_cells(projection, arms, scenarios)
    return freeze_row(projection)


def _find_row(items: Any, key: str, value: Any) -> Row | None:
    return next(
        (c for c in items if isinstance(c, Mapping) and c.get(key) == value),
        None,
    )


def _lookup_cell_entities(cell: Row, context: RunContext) -> rec.CellExec:
    if not isinstance(cell, Mapping):
        fail("invalid_type", "cell")
    cid = rec.require_token(cell.get("cell_id"), "id", "cell.cell_id")
    proj = context.projection
    matched = _find_row(proj.get("assigned_cells", ()), "cell_id", cid)
    if matched is None or thaw_row(matched) != thaw_row(cell):
        fail("foreign_cell", "cell.cell_id")
    arm = _find_row(proj["arms"], "arm_id", matched["arm_id"])
    sc = _find_row(proj["scenarios"], "scenario_id", matched["scenario_id"])
    if arm is None or sc is None:
        fail("foreign_cell", "cell.cell_id")
    prof = context.allowed_profiles.get(str(arm["requested_config"]))
    if not isinstance(prof, Mapping) or any(
        prof.get(k) != arm[k] for k in ("workflow_profile", "model_profile")
    ):
        fail("unknown_profile", "cell.arm_id")
    if (
        prof.get("observation_mode", context.observation_mode)
        != context.observation_mode
    ):
        fail("forbidden_override", "profile.observation_mode")
    return rec.CellExec(matched, arm, sc, prof)


def _build_cell_input(
    exec_ctx: rec.CellExec, ids: rec.CellIds, context: RunContext
) -> tuple[Row, str, str]:
    sc = exec_ctx.scenario
    if context.prompt_resolver is None:
        question = rec.require_str(sc["question_id"], "scenario.question_id")
    else:
        q_k = word_set(
            "scenario_id question_id initial_goal_id initial_goal_digest"
        )
        req = {
            "cell_id": exec_ctx.cell["cell_id"],
            "turn_seq": 1,
            **{k: sc[k] for k in q_k},
        }
        question = rec.require_str(
            context.prompt_resolver(freeze_row(req)), "prompt_resolver"
        )
    mat_digs = [
        (
            str(r)
            if _SHA256_RE.fullmatch(str(r))
            else rec.hash_canonical_json({"material_ref": str(r)}, "mats")
        )
        for r in sc["material_refs"]
    ]
    ev_snap = rec.opt_token(
        exec_ctx.profile.get("evidence_snapshot"),
        "sha256",
        "profile.evidence_snapshot",
    )
    try:
        history = context_digest(())
        in_dig = input_digest(
            {
                "question": question,
                "materials": mat_digs,
                "evidence_snapshot": ev_snap,
                "context_digest": history,
            }
        )
    except RunConfigContractError as exc:
        fail(exc.code, exc.path)
    sc_k = ("scenario_id", "question_id", "material_refs", "budget_policy")
    payload = {
        **{k: v for k, v in asdict(ids).items() if k != "bot_run_id"},
        **{k: sc[k] for k in sc_k},
        "experiment_id": context.projection["experiment_id"],
        "cell_id": exec_ctx.cell["cell_id"],
        "arm_id": exec_ctx.arm["arm_id"],
        "turn_seq": 1,
        "question": question,
        "material_digests": mat_digs,
        "evidence_snapshot": ev_snap,
        "history_digest": history,
        "input_digest": in_dig,
        "seed_requested": exec_ctx.cell["seed_requested"],
        "arm": exec_ctx.arm,
        "profile": exec_ctx.profile,
    }
    return freeze_row(payload), history, in_dig


def _bind_cell_catalog(
    exec_ctx: rec.CellExec,
    context: RunContext,
    intervention_catalog: Rows | None,
) -> Rows | None:
    if intervention_catalog is None:
        return None
    if not rec.is_sequence(intervention_catalog) or not intervention_catalog:
        fail("empty_catalog", "intervention_catalog")
    first = intervention_catalog[0]
    if not isinstance(first, Mapping):
        fail("invalid_type", "intervention_catalog[0]")
    cat_ver = rec.require_token(
        first.get("catalog_version"), "id", "intervention_catalog[0]"
    )
    spec = build_cell_intervention_spec(
        exec_ctx,
        experiment_id=str(context.projection["experiment_id"]),
        catalog_version=cat_ver,
    )
    bindings = bind_intervention(spec, tuple(intervention_catalog))
    context.recorder.record_intervention_bindings(bindings)
    return bindings


_GUARD_REQ: Final[frozenset[str]] = word_set(
    "holder expected_versions observed_versions"
)
_GUARD_ALL: Final[frozenset[str]] = _GUARD_REQ | word_set(
    "pause_order scope_verified now_ts"
)


def _enforce_runner_boundary(
    boundary: str,
    holder_guard: Row | None,
    *,
    expected_exp_id: str,
    cell_id: str | None = None,
) -> None:
    """Enforce holder version lock and pause order when a guard is bound."""
    if holder_guard is None:
        return
    if not isinstance(holder_guard, Mapping):
        fail("invalid_type", "holder_guard")
    skip = frozenset({"holder"})
    reject_secret_keys(holder_guard, "holder_guard", skip_keys=skip)
    reject_blind_keys(holder_guard, "holder_guard", skip_keys=skip)
    rec.validate_option_keys(
        holder_guard,
        required=_GUARD_REQ,
        allowed=_GUARD_ALL,
        prefix="holder_guard",
    )
    raw_holder = holder_guard["holder"]
    if not isinstance(raw_holder, Mapping):
        fail("invalid_type", "holder_guard.holder")
    holder = dict(raw_holder)
    if holder.get("experiment_id") != expected_exp_id:
        fail("experiment_mismatch", "holder_guard.holder.experiment_id")
    if cell_id is not None:
        holder["cell_id"] = cell_id
    res = check_holder_boundary(
        boundary,
        holder,
        expected_versions=holder_guard["expected_versions"],
        observed_versions=holder_guard["observed_versions"],
        pause_order=holder_guard.get("pause_order"),
        scope_verified=rec.require_bool(
            holder_guard.get("scope_verified", True),
            "holder_guard.scope_verified",
        ),
        now_ts=holder_guard.get("now_ts"),
    )
    if not res.may_send:
        code = (
            str(res.blocking_reasons[0])
            if res.blocking_reasons
            else "holder_boundary_blocked"
        )
        fail(code, f"holder_guard.{boundary}")


async def run_cell(
    cell: Row,
    context: RunContext,
    *,
    intervention_catalog: Rows | None = None,
    holder_guard: Row | None = None,
) -> Row:
    """Execute one projected C5 cell and append layered facts to Recorder."""
    exec_ctx = _lookup_cell_entities(cell, context)
    exp_id = str(context.projection["experiment_id"])
    cid, d = str(exec_ctx.cell["cell_id"]), rec.derive_scoped_id
    _enforce_runner_boundary(
        "stage_boundary", holder_guard, expected_exp_id=exp_id, cell_id=cid
    )
    bindings = _bind_cell_catalog(exec_ctx, context, intervention_catalog)
    if bindings is not None:
        exec_ctx = replace(exec_ctx, intervention_bindings=bindings)
    run_id, sid = d("run", cid, "-1"), d("stream", cid)
    ids = rec.CellIds(
        d("turn", cid, "-1"),
        run_id,
        d("bot", run_id),
        *(d(k, cid, "-1") for k in ("stage", "unit", "call", "disp")),
    )
    _enforce_runner_boundary(
        "dispatch", holder_guard, expected_exp_id=exp_id, cell_id=cid
    )
    bundle = await dispatch_cell(
        exec_ctx,
        ids,
        sid,
        context,
        cell_input_parts=_build_cell_input(exec_ctx, ids, context),
    )
    summary, events = record_cell_facts(exec_ctx, context, bundle)
    notify_witness(cid, context, bundle, events)
    _enforce_runner_boundary(
        "receipt", holder_guard, expected_exp_id=exp_id, cell_id=cid
    )
    return summary


async def run_projection(
    projection: Row,
    context: RunContext,
    *,
    intervention_catalog: Rows | None = None,
    holder_guard: Row | None = None,
) -> Row:
    """Run every assigned cell in projection and return a frozen snapshot."""
    if not isinstance(projection, Mapping):
        fail("invalid_type", "projection")
    enc = rec.encode_canonical_json
    if enc(
        rec.thaw_strict_json(projection, "projection"), "projection"
    ) != enc(
        rec.thaw_strict_json(context.projection, "projection"), "projection"
    ):
        fail("trust_projection_mismatch", "projection")
    trusted = context.projection
    _enforce_runner_boundary(
        "startup",
        holder_guard,
        expected_exp_id=str(trusted["experiment_id"]),
    )
    for cell in trusted["assigned_cells"]:
        await run_cell(
            cell,
            context,
            intervention_catalog=intervention_catalog,
            holder_guard=holder_guard,
        )
    return context.recorder.snapshot(
        experiment_id=str(trusted["experiment_id"]),
        batch_id=str(trusted["batch_id"]),
        plan_digest=str(trusted["plan_digest"]),
        projection_digest=str(trusted["projection_digest"]),
        assigned_cell_ids=[
            str(cell["cell_id"]) for cell in trusted["assigned_cells"]
        ],
    )

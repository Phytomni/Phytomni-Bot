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

import hashlib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict
from typing import Any, Final, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    REASON_CODE_PATTERN,
    SCHEMA_VERSION,
    SHA256_PATTERN,
    Row,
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
from .export import record_cell_facts
from .recording import RunContext, fail, word_set
from .scope import cell_scope

__all__ = [
    "ProjectionOptions",
    "read_projection",
    "run_cell",
    "run_projection",
]

_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)
_REASON_RE: Final[re.Pattern[str]] = re.compile(REASON_CODE_PATTERN)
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


def _extract_usage(
    result: Mapping[str, Any], conf: str, cat: str
) -> dict[str, Any]:
    raw_u = result.get("usage")
    if raw_u is None:
        return {
            **rec.null_fields(
                "prompt_tokens completion_tokens cost_usd duration_ms"
            ),
            "tool_attempts_charged": 0,
            "tool_attempts_pending": 0,
            "model_calls": int(conf == "confirmed_sent" and cat == "model"),
            "has_unknown_usage": True,
        }
    if not isinstance(raw_u, Mapping):
        fail("invalid_type", "executor.usage")
    return rec.thaw_strict_json(raw_u, "executor.usage")


def _resolve_outcome_digests(
    result: Mapping[str, Any], outcome: str, *, unconfirmed: bool
) -> tuple[str | None, str | None, str | None]:
    raw_err = result.get("error_code")
    if raw_err is not None and not isinstance(raw_err, str):
        fail("invalid_type", "executor.error_code")
    err_code: str | None = (
        raw_err
        if isinstance(raw_err, str) and _REASON_RE.fullmatch(raw_err)
        else (
            None
            if outcome == "succeeded" or unconfirmed
            else "execution_failed"
        )
    )
    out_dig: str | None = None
    if outcome == "succeeded":
        out_dig = rec.opt_token(
            result.get("output_digest"), "sha256", "executor.output_digest"
        )
        if out_dig is None and result.get("output_text") is not None:
            txt = rec.require_str(
                result["output_text"], "executor.output_text", allow_empty=True
            )
            try:
                out_dig = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            except UnicodeEncodeError:
                fail("invalid_format", "executor.output_text")
    resp_dig = (
        rec.opt_token(
            result.get("response_digest"), "sha256", "executor.response_digest"
        )
        or out_dig
    )
    return err_code, out_dig, resp_dig


def _extract_budget_flag(result: Mapping[str, Any], cat: str) -> bool:
    if "counts_against_tool_budget" not in result:
        return cat not in ("model", "relay_gateway")
    flag = rec.require_bool(
        result["counts_against_tool_budget"],
        "executor.counts_against_tool_budget",
    )
    if flag and cat in ("model", "relay_gateway"):
        fail("invalid_value", "executor.counts_against_tool_budget")
    return flag


def _extract_candidate_meta(
    result: Mapping[str, Any],
) -> tuple[str, int] | None:
    raw_dig, raw_cnt = (
        result.get("candidate_set_digest"),
        result.get("candidate_count"),
    )
    if raw_dig is None and raw_cnt is None:
        return None
    if raw_dig is None or raw_cnt is None:
        fail("missing_candidate_metadata", "executor.candidate_set_digest")
    return (
        rec.require_token(raw_dig, "sha256", "executor.candidate_set_digest"),
        rec.require_int(raw_cnt, "executor.candidate_count", minimum=0),
    )


def _extract_outcome(
    result: Any, *, context: RunContext, seed_sent: int | None
) -> rec.AttemptOutcome:
    if not isinstance(result, Mapping):
        fail("invalid_type", "executor.result")
    if (
        result.get("observation_mode", context.observation_mode)
        != context.observation_mode
    ):
        fail("forbidden_override", "executor.observation_mode")
    cat = rec.require_str(
        result.get("call_category", "model"), "executor.call_category"
    )
    conf = rec.require_str(
        result.get("dispatch_confirmation", "confirmed_sent"),
        "executor.dispatch_confirmation",
    )
    raw_out = rec.require_str(
        result.get("outcome", "succeeded"), "executor.outcome"
    )
    unconf = conf in ("reserved_unconfirmed", "send_unknown")
    outcome = (
        raw_out
        if not unconf or raw_out in ("unconfirmed", "unknown")
        else "unconfirmed"
    )
    err_code, out_dig, resp_dig = _resolve_outcome_digests(
        result, outcome, unconfirmed=unconf or outcome == "unconfirmed"
    )
    seed_ver = (
        "not_applicable"
        if seed_sent is None
        else rec.require_str(
            result.get("seed_verification", "unverified"),
            "executor.seed_verification",
        )
    )
    return rec.AttemptOutcome(
        cat,
        _extract_budget_flag(result, cat),
        conf,
        outcome,
        err_code,
        out_dig,
        resp_dig,
        rec.opt_token(
            result.get("reported_model"), "id", "executor.reported_model"
        ),
        seed_ver,
        _extract_usage(result, conf, cat),
        _extract_candidate_meta(result),
    )


def _notify_witness(
    cell_id: str,
    context: RunContext,
    bundle: rec.RunOutcomeBundle,
    events: Sequence[Mapping[str, Any]],
) -> None:
    if context.witness is None:
        return
    stream_row = {
        "cell_id": cell_id,
        "producer_id": context.producer_id,
        "stream_id": bundle.stream_id,
        "last_seq": int(events[-1]["seq"]) if events else 0,
    }
    context.witness.register_stream(freeze_row(stream_row))
    out, ids = bundle.outcome, bundle.ids
    if out.dispatch_confirmation == "proved_unsent":
        return
    disp_row = {
        "experiment_id": context.projection["experiment_id"],
        "cell_id": cell_id,
        "attempt_no": 1,
        "ts": bundle.started_ts,
        "producer_id": context.producer_id,
        "stream_id": bundle.stream_id,
        "run_id": ids.run_id,
        "dispatch_id": ids.dispatch_id,
        "call_id": ids.call_id,
        "call_category": out.call_category,
        "dispatch_confirmation": out.dispatch_confirmation,
        "outcome": out.outcome,
    }
    context.witness.record_dispatch(freeze_row(disp_row))


async def _dispatch_cell(
    exec_ctx: rec.CellExec,
    ids: rec.CellIds,
    stream_id: str,
    context: RunContext,
) -> rec.RunOutcomeBundle:
    cell_input, history, in_dig = _build_cell_input(exec_ctx, ids, context)
    t0 = rec.require_token(context.clock(), "ts", "clock.started_ts")
    seed = (
        exec_ctx.cell["seed_requested"]
        if exec_ctx.arm["randomness_protocol"] == "seed_controlled"
        else None
    )
    try:
        with cell_scope(
            context, cell=exec_ctx.cell, stage_input_digest=in_dig
        ):
            raw: Any = await context.executor(cell_input, context)
    except rec.ExecutionFailedError as exc:
        raw = {
            "outcome": "failed",
            "error_code": exc.error_code,
            "dispatch_confirmation": exc.dispatch_confirmation,
        }
    except TimeoutError:
        raw = {"outcome": "timed_out", "error_code": "execution_timeout"}
    except (RuntimeError, OSError):
        raw = {"outcome": "failed", "error_code": "execution_failed"}
    outcome = _extract_outcome(raw, context=context, seed_sent=seed)
    t1 = rec.require_token(context.clock(), "ts", "clock.finished_ts")
    return rec.RunOutcomeBundle(
        ids, stream_id, in_dig, history, t0, t1, outcome
    )


async def run_cell(cell: Row, context: RunContext) -> Row:
    """Execute one projected C5 cell and append layered facts to Recorder."""
    exec_ctx = _lookup_cell_entities(cell, context)
    cid, d = str(exec_ctx.cell["cell_id"]), rec.derive_scoped_id
    run_id, sid = d("run", cid, "-1"), d("stream", cid)
    ids = rec.CellIds(
        d("turn", cid, "-1"),
        run_id,
        d("bot", run_id),
        *(d(k, cid, "-1") for k in ("stage", "unit", "call", "disp")),
    )
    bundle = await _dispatch_cell(exec_ctx, ids, sid, context)
    summary, events = record_cell_facts(exec_ctx, context, bundle)
    _notify_witness(cid, context, bundle, events)
    return summary


async def run_projection(projection: Row, context: RunContext) -> Row:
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
    for cell in trusted["assigned_cells"]:
        await run_cell(cell, context)
    return context.recorder.snapshot(
        experiment_id=str(trusted["experiment_id"]),
        batch_id=str(trusted["batch_id"]),
        plan_digest=str(trusted["plan_digest"]),
        projection_digest=str(trusted["projection_digest"]),
        assigned_cell_ids=[
            str(cell["cell_id"]) for cell in trusted["assigned_cells"]
        ],
    )

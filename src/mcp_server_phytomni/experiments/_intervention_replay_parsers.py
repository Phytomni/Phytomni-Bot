# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Strict parsers for C5 stage replay sections, authorization, and budgets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    Rows,
    RunConfigContractError,
    freeze_row,
)
from mcp_server_phytomni.contracts.run_digests import stage_section_digest

from . import _scope_ops as scope_ops
from . import recording as rec
from ._intervention_catalog import (
    SCORE_RULE_FRAGMENTS,
    scan_score_blind,
    validate_scope_intervention_bindings,
)
from ._intervention_defaults import DEFAULT_PROFILE_WF_VERSIONS
from ._intervention_provenance import CONTINUED_ALLOWED, CONTINUED_REQ
from ._intervention_store import BudgetCaps
from .recording import RunContext, fail, word_set

__all__ = [
    "REPLAY_KINDS",
    "SECTION_KINDS",
    "ParsedBudget",
    "ParsedSection",
    "SectionCoords",
    "SectionPayload",
    "SectionUnits",
    "parse_replay_section",
]

SECTION_KINDS: Final[tuple[str, ...]] = (
    "baseline",
    "candidate",
    "independent",
)
REPLAY_KINDS: Final[tuple[str, ...]] = ("local_replay", "downstream_replay")
_SECTION_REQ: Final[frozenset[str]] = word_set(
    "section_id section_kind replay_kind cell_id target_stage_key boundary "
    "ordered_inputs section_digest bindings source_chain usage_authorization "
    "replay_budget"
)
_SECTION_ALLOWED: Final[frozenset[str]] = _SECTION_REQ | word_set(
    "expected_unit_indices target_unit_indices continued_units "
    "downstream_spec non_target_observations reentry_observations "
    "adds_independent_sample append_to_planned_samples"
)
_SOURCE_REQ: Final[frozenset[str]] = word_set(
    "source_experiment_id source_run_id source_stage_key source_stage_id "
    "source_stratum parent_receipt_digest"
)
_SOURCE_ALLOWED: Final[frozenset[str]] = _SOURCE_REQ | word_set(
    "source_cell_id source_arm_id"
)
_INPUT_REQ: Final[frozenset[str]] = word_set(
    "position unit_index work_unit_id role input_digest"
)
_INPUT_ALLOWED: Final[frozenset[str]] = _INPUT_REQ | word_set(
    "source_unit_id verified"
)
_AUTH_REQ: Final[frozenset[str]] = word_set(
    "authorized allowed_replay_kinds allowed_stages selection_rule "
    "selected_before_scoring"
)
_AUTH_ALLOWED: Final[frozenset[str]] = _AUTH_REQ | word_set(
    "allowed_arms valid_from_ts expires_at"
)
_BUDGET_REQ: Final[frozenset[str]] = word_set(
    "budget_id independent_of_source max_unit_executions max_tool_calls"
)
_BUDGET_ALLOWED: Final[frozenset[str]] = _BUDGET_REQ | word_set(
    "source_budget_id max_cost_usd"
)
_DS_REQ: Final[frozenset[str]] = word_set(
    "upstream_stage_key downstream_stage_key old_upstream_output_digest "
    "new_upstream_output_digest local_output_observed "
    "frozen_downstream_rules_digest"
)
_DS_ALLOWED: Final[frozenset[str]] = _DS_REQ | word_set(
    "require_distinct_upstream"
)


@dataclass(frozen=True, slots=True)
class ParsedBudget:
    """Validated independent replay budget configuration."""

    budget_id: str
    caps: BudgetCaps

    @property
    def max_units(self) -> int:
        """Return max unit executions ceiling."""
        return self.caps.max_units

    @property
    def max_tool_calls(self) -> int:
        """Return max tool calls ceiling."""
        return self.caps.max_tool_calls

    @property
    def max_cost_usd(self) -> float | None:
        """Return optional max USD cost ceiling."""
        return self.caps.max_cost_usd


@dataclass(frozen=True, slots=True)
class SectionCoords:
    """Validated cross-section identity, kind, and digest."""

    section_id: str
    section_kind: Literal["baseline", "candidate", "independent"]
    replay_kind: Literal["local_replay", "downstream_replay"]
    cell_id: str
    target_stage_key: str
    boundary: str
    section_digest: str


@dataclass(frozen=True, slots=True)
class SectionUnits:
    """Validated unit index schedule and verified continued units."""

    ordered_inputs: Rows
    expected_indices: tuple[int, ...]
    target_indices: tuple[int, ...]
    continued_units: Rows


@dataclass(frozen=True, slots=True)
class SectionPayload:
    """Validated bindings, provenance chain, downstream spec, and extras."""

    bindings: Rows
    source_chain: Row
    downstream_spec: Row | None
    non_target_obs: Rows
    reentry_obs: Rows


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """Validated cross-section bundle ready for derived replay execution."""

    coords: SectionCoords
    units: SectionUnits
    payload: SectionPayload
    budget: ParsedBudget


@dataclass(slots=True)
class _ContinuedContext:
    """Shared validation state for parsing ``continued_units``."""

    source_chain: Row
    target_stage: str
    by_pair: Mapping[tuple[str, str], Row]
    inputs_by_idx: Mapping[int, Row]
    required_upstream_digest: str | None
    seen: tuple[set[int], set[str], list[str | None]]


def _parse_source_chain(raw: Any, section_kind: str) -> Row:
    if not isinstance(raw, Mapping):
        fail("invalid_type", "section.source_chain")
    obj = rec.thaw_strict_json(raw, "section.source_chain")
    rec.validate_option_keys(
        obj,
        required=_SOURCE_REQ,
        allowed=_SOURCE_ALLOWED,
        prefix="section.source_chain",
    )
    if obj["source_stratum"] != section_kind:
        fail("section_source_mismatch", "section.source_chain.source_stratum")
    src_cell = rec.opt_token(
        obj.get("source_cell_id"), "id", "section.source_chain.source_cell_id"
    )
    if section_kind in ("baseline", "candidate") and src_cell is None:
        fail("missing_field", "section.source_chain.source_cell_id")
    return freeze_row(
        {
            "source_experiment_id": rec.require_token(
                obj["source_experiment_id"],
                "id",
                "section.source_chain.source_experiment_id",
            ),
            "source_run_id": rec.require_token(
                obj["source_run_id"],
                "id",
                "section.source_chain.source_run_id",
            ),
            "source_cell_id": src_cell,
            "source_stage_key": rec.require_token(
                obj["source_stage_key"],
                "id",
                "section.source_chain.source_stage_key",
            ),
            "source_stage_id": rec.require_token(
                obj["source_stage_id"],
                "id",
                "section.source_chain.source_stage_id",
            ),
            "source_arm_id": rec.opt_token(
                obj.get("source_arm_id"),
                "id",
                "section.source_chain.source_arm_id",
            ),
            "source_stratum": section_kind,
            "parent_receipt_digest": rec.require_token(
                obj["parent_receipt_digest"],
                "sha256",
                "section.source_chain.parent_receipt_digest",
            ),
        }
    )


def _parse_single_input(
    item: Any, pos: int, seen: tuple[set[int], set[str]]
) -> tuple[Row, str]:
    seen_units, seen_wids = seen
    p = f"section.ordered_inputs[{pos - 1}]"
    if not isinstance(item, Mapping):
        fail("invalid_type", p)
    obj = rec.thaw_strict_json(item, p)
    rec.validate_option_keys(
        obj, required=_INPUT_REQ, allowed=_INPUT_ALLOWED, prefix=p
    )
    if rec.require_int(obj["position"], f"{p}.position", minimum=1) != pos:
        fail("section_order_mismatch", f"{p}.position")
    u_idx = rec.require_int(obj["unit_index"], f"{p}.unit_index", minimum=0)
    if u_idx in seen_units:
        fail("duplicate_key", f"{p}.unit_index")
    seen_units.add(u_idx)
    wid = rec.require_token(obj["work_unit_id"], "id", f"{p}.work_unit_id")
    if wid in seen_wids:
        fail("duplicate_key", f"{p}.work_unit_id")
    seen_wids.add(wid)
    if not rec.require_bool(obj.get("verified", True), f"{p}.verified"):
        fail("unverified_section_input", f"{p}.verified")
    in_dig = rec.require_token(
        obj["input_digest"], "sha256", f"{p}.input_digest"
    )
    row = freeze_row(
        {
            "position": pos,
            "unit_index": u_idx,
            "work_unit_id": wid,
            "role": rec.require_token(obj["role"], "id", f"{p}.role"),
            "input_digest": in_dig,
            "source_unit_id": rec.opt_token(
                obj.get("source_unit_id"), "id", f"{p}.source_unit_id"
            ),
            "verified": True,
        }
    )
    return row, in_dig


def _parse_ordered_inputs(
    raw: Any,
    boundary: str,
    expected_digest: str,
    target_roles: tuple[str, Mapping[tuple[str, str], Row]],
) -> Rows:
    if not rec.is_sequence(raw) or not raw:
        fail("empty_section_inputs", "section.ordered_inputs")
    target_stage, by_pair = target_roles
    parsed: list[Row] = []
    digests: list[str] = []
    seen: tuple[set[int], set[str]] = (set(), set())
    for pos, item in enumerate(raw, start=1):
        row, in_dig = _parse_single_input(item, pos, seen)
        if (target_stage, str(row["role"])) not in by_pair:
            fail("unknown_role", f"section.ordered_inputs[{pos - 1}].role")
        parsed.append(row)
        digests.append(in_dig)
    try:
        computed = stage_section_digest(boundary, digests)
    except RunConfigContractError as exc:
        fail(exc.code, exc.path)
    if computed != expected_digest:
        fail("section_digest_mismatch", "section.section_digest")
    return tuple(parsed)


def _parse_authorization(
    raw: Any,
    *,
    replay_kind: str,
    target_stage: str,
    arm_id: str,
    now_ts: str,
) -> None:
    if not isinstance(raw, Mapping):
        fail("invalid_type", "section.usage_authorization")
    obj = rec.thaw_strict_json(raw, "section.usage_authorization")
    rec.validate_option_keys(
        obj,
        required=_AUTH_REQ,
        allowed=_AUTH_ALLOWED,
        prefix="section.usage_authorization",
    )
    if not rec.require_bool(
        obj["authorized"], "section.usage_authorization.authorized"
    ):
        fail("section_not_authorized", "section.usage_authorization")
    if not rec.require_bool(
        obj["selected_before_scoring"],
        "section.usage_authorization.selected_before_scoring",
    ):
        fail(
            "score_based_section_selection",
            "section.usage_authorization.selected_before_scoring",
        )
    rule = rec.require_token(
        obj["selection_rule"],
        "id",
        "section.usage_authorization.selection_rule",
    )
    if any(frag in rule.lower() for frag in SCORE_RULE_FRAGMENTS):
        fail(
            "score_based_section_selection",
            "section.usage_authorization.selection_rule",
        )
    kinds, stages = obj["allowed_replay_kinds"], obj["allowed_stages"]
    if not rec.is_sequence(kinds) or replay_kind not in kinds:
        fail("section_usage_forbidden", "section.usage_authorization")
    if not rec.is_sequence(stages) or target_stage not in stages:
        fail("section_usage_forbidden", "section.usage_authorization")
    arms = obj.get("allowed_arms")
    if arms is not None and (not rec.is_sequence(arms) or arm_id not in arms):
        fail("section_usage_forbidden", "section.usage_authorization")
    vf = rec.opt_token(
        obj.get("valid_from_ts"), "ts", "section.usage_authorization"
    )
    exp = rec.opt_token(
        obj.get("expires_at"), "ts", "section.usage_authorization"
    )
    if vf is not None and exp is not None and vf >= exp:
        fail("invalid_validity_window", "section.usage_authorization")
    if (vf is not None and now_ts < vf) or (exp is not None and now_ts > exp):
        fail("section_not_authorized", "section.usage_authorization")


def _parse_budget(
    raw: Any, *, source_run_id: str, cell_id: str
) -> ParsedBudget:
    if not isinstance(raw, Mapping):
        fail("invalid_type", "section.replay_budget")
    obj = rec.thaw_strict_json(raw, "section.replay_budget")
    rec.validate_option_keys(
        obj,
        required=_BUDGET_REQ,
        allowed=_BUDGET_ALLOWED,
        prefix="section.replay_budget",
    )
    if not rec.require_bool(
        obj["independent_of_source"],
        "section.replay_budget.independent_of_source",
    ):
        fail("shared_budget_forbidden", "section.replay_budget")
    bid = rec.require_token(
        obj["budget_id"], "id", "section.replay_budget.budget_id"
    )
    src_bid = rec.opt_token(
        obj.get("source_budget_id"),
        "id",
        "section.replay_budget.source_budget_id",
    )
    if bid in (source_run_id, cell_id) or (
        src_bid is not None and bid == src_bid
    ):
        fail("shared_budget_forbidden", "section.replay_budget.budget_id")
    raw_cost = obj.get("max_cost_usd")
    max_cost: float | None = None
    if raw_cost is not None:
        max_cost = scope_ops.require_finite_number(
            raw_cost, "section.replay_budget.max_cost_usd"
        )
        if max_cost < 0.0:
            fail("invalid_value", "section.replay_budget.max_cost_usd")
    return ParsedBudget(
        budget_id=bid,
        caps=BudgetCaps(
            max_units=rec.require_int(
                obj["max_unit_executions"],
                "section.replay_budget.max_unit_executions",
                minimum=0,
            ),
            max_tool_calls=rec.require_int(
                obj["max_tool_calls"],
                "section.replay_budget.max_tool_calls",
                minimum=0,
            ),
            max_cost_usd=max_cost,
        ),
    )


def _check_continued_cell_and_digests(
    obj: Mapping[str, Any], p: str, ctx: _ContinuedContext
) -> None:
    if str(obj["source_run_id"]) != str(ctx.source_chain["source_run_id"]):
        fail("cross_run_continuation_forbidden", f"{p}.source_run_id")
    u_cell = rec.opt_token(
        obj.get("source_cell_id"), "id", f"{p}.source_cell_id"
    )
    src_cell = ctx.source_chain["source_cell_id"]
    if src_cell is not None and (u_cell is None or u_cell != src_cell):
        fail("cross_cell_continuation_forbidden", f"{p}.source_cell_id")
    seen_cell = ctx.seen[2]
    if not seen_cell:
        seen_cell.append(u_cell)
    elif u_cell != seen_cell[0]:
        fail("cross_cell_continuation_forbidden", f"{p}.source_cell_id")
    out_dig = rec.require_token(
        obj["output_digest"], "sha256", f"{p}.output_digest"
    )
    exp_dig = rec.opt_token(
        obj.get("expected_output_digest"),
        "sha256",
        f"{p}.expected_output_digest",
    )
    if exp_dig is not None and exp_dig != out_dig:
        fail("continuation_digest_mismatch", f"{p}.output_digest")
    if ctx.required_upstream_digest is not None:
        cons = rec.opt_token(
            obj.get("consumed_upstream_output_digest"),
            "sha256",
            f"{p}.consumed_upstream_output_digest",
        )
        if cons != ctx.required_upstream_digest:
            fail(
                "stale_continuation_unit",
                f"{p}.consumed_upstream_output_digest",
            )


def _parse_one_continued(item: Any, idx: int, ctx: _ContinuedContext) -> Row:
    p = f"section.continued_units[{idx}]"
    if not isinstance(item, Mapping):
        fail("invalid_type", p)
    obj = rec.thaw_strict_json(item, p)
    rec.validate_option_keys(
        obj, required=CONTINUED_REQ, allowed=CONTINUED_ALLOWED, prefix=p
    )
    _check_continued_cell_and_digests(obj, p, ctx)
    if str(obj["stage_key"]) != ctx.target_stage:
        fail("parent_mismatch", f"{p}.stage_key")
    if not rec.require_bool(obj["verified"], f"{p}.verified"):
        fail("unverified_continuation_unit", f"{p}.verified")
    if obj["unit_status"] != "succeeded":
        fail("invalid_continuation_status", f"{p}.unit_status")
    u_idx = rec.require_int(obj["unit_index"], f"{p}.unit_index", minimum=0)
    if u_idx in ctx.seen[0]:
        fail("duplicate_key", f"{p}.unit_index")
    ctx.seen[0].add(u_idx)
    wid = rec.require_token(obj["work_unit_id"], "id", f"{p}.work_unit_id")
    if wid in ctx.seen[1]:
        fail("duplicate_key", f"{p}.work_unit_id")
    ctx.seen[1].add(wid)
    in_row = ctx.inputs_by_idx.get(u_idx)
    if in_row is None:
        fail("unknown_unit_index", f"{p}.unit_index")
    if str(in_row["work_unit_id"]) != wid:
        fail("parent_mismatch", f"{p}.work_unit_id")
    role = rec.opt_token(obj.get("role"), "id", f"{p}.role") or str(
        in_row["role"]
    )
    binding = ctx.by_pair.get((ctx.target_stage, role))
    if binding is None:
        fail("unknown_role", f"{p}.role")
    if binding.get("expected_bound_model") is not None and (
        rec.require_token(obj["bound_model"], "id", f"{p}.bound_model")
        != binding["expected_bound_model"]
    ):
        fail("continuation_config_mismatch", f"{p}.bound_model")
    rec.require_token(obj["checkpoint_ref"], "id", f"{p}.checkpoint_ref")
    rec.require_token(obj["provenance_digest"], "sha256", f"{p}.provenance")
    return freeze_row({**obj, "role": role})


def _parse_continued_units(raw: Any, ctx: _ContinuedContext) -> Rows:
    if raw is None:
        return ()
    if not rec.is_sequence(raw):
        fail("invalid_type", "section.continued_units")
    out = [
        _parse_one_continued(item, idx, ctx) for idx, item in enumerate(raw)
    ]
    out.sort(key=lambda r: int(r["unit_index"]))
    return tuple(out)


def _parse_downstream_spec(
    raw: Any,
    *,
    replay_kind: str,
    target_stage: str,
    stage_orders: Mapping[str, int],
) -> Row | None:
    if replay_kind == "local_replay":
        if raw is not None:
            fail("unexpected_field", "section.downstream_spec")
        return None
    if not isinstance(raw, Mapping):
        fail("missing_field", "section.downstream_spec")
    obj = rec.thaw_strict_json(raw, "section.downstream_spec")
    rec.validate_option_keys(
        obj,
        required=_DS_REQ,
        allowed=_DS_ALLOWED,
        prefix="section.downstream_spec",
    )
    up_stage = rec.require_token(
        obj["upstream_stage_key"],
        "id",
        "section.downstream_spec.upstream_stage_key",
    )
    ds_stage = rec.require_token(
        obj["downstream_stage_key"],
        "id",
        "section.downstream_spec.downstream_stage_key",
    )
    if ds_stage != target_stage:
        fail("parent_mismatch", "section.downstream_spec.downstream_stage_key")
    if up_stage not in stage_orders:
        fail("unknown_stage", "section.downstream_spec.upstream_stage_key")
    if stage_orders[up_stage] >= stage_orders[ds_stage]:
        fail(
            "invalid_stage_order",
            "section.downstream_spec.upstream_stage_key",
        )
    return freeze_row(
        {
            "upstream_stage_key": up_stage,
            "downstream_stage_key": ds_stage,
            "old_upstream_output_digest": rec.require_token(
                obj["old_upstream_output_digest"],
                "sha256",
                "section.downstream_spec.old_upstream_output_digest",
            ),
            "new_upstream_output_digest": rec.require_token(
                obj["new_upstream_output_digest"],
                "sha256",
                "section.downstream_spec.new_upstream_output_digest",
            ),
            "local_output_observed": rec.require_bool(
                obj["local_output_observed"],
                "section.downstream_spec.local_output_observed",
            ),
            "frozen_downstream_rules_digest": rec.require_token(
                obj["frozen_downstream_rules_digest"],
                "sha256",
                "section.downstream_spec.frozen_downstream_rules_digest",
            ),
            "require_distinct_upstream": rec.require_bool(
                obj.get("require_distinct_upstream", True),
                "section.downstream_spec.require_distinct_upstream",
            ),
        }
    )


def _resolve_indices(
    obj: Mapping[str, Any], ordered_inputs: Rows, continued_units: Rows
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    input_indices = tuple(int(i["unit_index"]) for i in ordered_inputs)
    cont_set = {int(c["unit_index"]) for c in continued_units}

    def _parse_seq(
        raw_val: Any, path: str, *, allow_empty: bool = False
    ) -> tuple[int, ...]:
        if not rec.is_sequence(raw_val) or (not allow_empty and not raw_val):
            fail("invalid_type", path)
        vals = [
            rec.require_int(v, f"{path}[{i}]", minimum=0)
            for i, v in enumerate(raw_val)
        ]
        if len(set(vals)) != len(vals):
            fail("duplicate_key", path)
        return tuple(vals)

    expected = (
        _parse_seq(
            obj["expected_unit_indices"], "section.expected_unit_indices"
        )
        if "expected_unit_indices" in obj
        else input_indices
    )
    targets = (
        _parse_seq(
            obj["target_unit_indices"],
            "section.target_unit_indices",
            allow_empty=True,
        )
        if "target_unit_indices" in obj
        else tuple(idx for idx in expected if idx not in cont_set)
    )
    if cont_set & set(targets):
        fail("continuation_overlap_forbidden", "section.target_unit_indices")
    input_set, exp_set = set(input_indices), set(expected)
    if not set(targets).issubset(input_set) or not set(targets).issubset(
        exp_set
    ):
        fail("unknown_unit_index", "section.target_unit_indices")
    if not cont_set.issubset(exp_set) or not cont_set.issubset(input_set):
        fail("unknown_unit_index", "section.continued_units")
    return expected, targets


def _parse_coords(obj: Mapping[str, Any]) -> SectionCoords:
    sec_kind = obj["section_kind"]
    if not isinstance(sec_kind, str) or sec_kind not in SECTION_KINDS:
        fail("invalid_value", "section.section_kind")
    rep_kind = obj["replay_kind"]
    if not isinstance(rep_kind, str) or rep_kind not in REPLAY_KINDS:
        fail("invalid_value", "section.replay_kind")
    sec_lit: Literal["baseline", "candidate", "independent"] = (
        "baseline"
        if sec_kind == "baseline"
        else ("candidate" if sec_kind == "candidate" else "independent")
    )
    rep_lit: Literal["local_replay", "downstream_replay"] = (
        "local_replay" if rep_kind == "local_replay" else "downstream_replay"
    )
    return SectionCoords(
        section_id=rec.require_token(
            obj["section_id"], "id", "section.section_id"
        ),
        section_kind=sec_lit,
        replay_kind=rep_lit,
        cell_id=rec.require_token(obj["cell_id"], "id", "section.cell_id"),
        target_stage_key=rec.require_token(
            obj["target_stage_key"], "id", "section.target_stage_key"
        ),
        boundary=rec.require_str(obj["boundary"], "section.boundary"),
        section_digest=rec.require_token(
            obj["section_digest"], "sha256", "section.section_digest"
        ),
    )


def _validate_section_bindings(
    obj: Mapping[str, Any],
    coords: SectionCoords,
    exec_ctx: rec.CellExec,
    experiment_id: str,
) -> tuple[Rows, dict[tuple[str, str], Row], dict[str, int]]:
    raw_bindings = obj["bindings"]
    if not rec.is_sequence(raw_bindings) or not raw_bindings:
        fail("empty_bindings", "section.bindings")
    wf_name = str(exec_ctx.arm["workflow_profile"])
    exp_wf_ver = str(
        exec_ctx.profile.get("workflow_version")
        or DEFAULT_PROFILE_WF_VERSIONS.get(wf_name, wf_name)
    )
    bindings = validate_scope_intervention_bindings(
        raw_bindings,
        cell_id=coords.cell_id,
        workflow_version=exp_wf_ver,
        experiment_id=experiment_id,
        arm_id=str(exec_ctx.arm["arm_id"]),
    )
    by_pair: dict[tuple[str, str], Row] = {}
    stage_orders: dict[str, int] = {}
    for row in bindings:
        s_k = str(row["stage_key"])
        by_pair[(s_k, str(row["role"]))] = row
        order = rec.require_int(
            row.get("stage_order", 0),
            "section.bindings.stage_order",
            minimum=0,
        )
        stage_orders.setdefault(s_k, order)
    if coords.target_stage_key not in stage_orders:
        fail("unknown_stage", "section.target_stage_key")
    return bindings, by_pair, stage_orders


def _parse_extra_obs(obj: Mapping[str, Any], key: str) -> Rows:
    raw = obj.get(key)
    if raw is None:
        return ()
    if not rec.is_sequence(raw):
        fail("invalid_type", f"section.{key}")
    return tuple(freeze_row(x) for x in raw)


def _check_sample_flags(obj: Mapping[str, Any]) -> None:
    for key in ("adds_independent_sample", "append_to_planned_samples"):
        if (
            key in obj
            and obj[key] is not None
            and rec.require_bool(obj[key], f"section.{key}")
        ):
            fail("replay_cannot_add_sample", f"section.{key}")


def parse_replay_section(
    section: Row, context: RunContext
) -> tuple[ParsedSection, rec.CellExec]:
    """Strictly validate one cross-section request prior to derived replay."""
    if not isinstance(context, RunContext):
        fail("invalid_type", "context")
    if not isinstance(section, Mapping):
        fail("invalid_type", "section")
    scan_score_blind(
        section, "section", error_code="score_based_section_selection"
    )
    obj = rec.thaw_strict_json(section, "section")
    rec.validate_option_keys(
        obj, required=_SECTION_REQ, allowed=_SECTION_ALLOWED, prefix="section"
    )
    _check_sample_flags(obj)
    coords = _parse_coords(obj)
    exec_ctx = scope_ops.resolve_target_cell(context, coords.cell_id)
    bindings, by_pair, stage_orders = _validate_section_bindings(
        obj, coords, exec_ctx, str(context.projection["experiment_id"])
    )
    src = _parse_source_chain(obj["source_chain"], coords.section_kind)
    ordered = _parse_ordered_inputs(
        obj["ordered_inputs"],
        coords.boundary,
        coords.section_digest,
        (coords.target_stage_key, by_pair),
    )
    _parse_authorization(
        obj["usage_authorization"],
        replay_kind=coords.replay_kind,
        target_stage=coords.target_stage_key,
        arm_id=str(exec_ctx.arm["arm_id"]),
        now_ts=rec.require_token(context.clock(), "ts", "clock"),
    )
    ds_spec = _parse_downstream_spec(
        obj.get("downstream_spec"),
        replay_kind=coords.replay_kind,
        target_stage=coords.target_stage_key,
        stage_orders=stage_orders,
    )
    cont = _parse_continued_units(
        obj.get("continued_units"),
        _ContinuedContext(
            source_chain=src,
            target_stage=coords.target_stage_key,
            by_pair=by_pair,
            inputs_by_idx={int(i["unit_index"]): i for i in ordered},
            required_upstream_digest=(
                None
                if ds_spec is None
                else str(ds_spec["new_upstream_output_digest"])
            ),
            seen=(set(), set(), []),
        ),
    )
    exp_idx, tgt_idx = _resolve_indices(obj, ordered, cont)
    return (
        ParsedSection(
            coords=coords,
            units=SectionUnits(
                ordered_inputs=ordered,
                expected_indices=exp_idx,
                target_indices=tgt_idx,
                continued_units=cont,
            ),
            payload=SectionPayload(
                bindings=bindings,
                source_chain=src,
                downstream_spec=ds_spec,
                non_target_obs=_parse_extra_obs(
                    obj, "non_target_observations"
                ),
                reentry_obs=_parse_extra_obs(obj, "reentry_observations"),
            ),
            budget=_parse_budget(
                obj["replay_budget"],
                source_run_id=str(src["source_run_id"]),
                cell_id=coords.cell_id,
            ),
        ),
        exec_ctx,
    )

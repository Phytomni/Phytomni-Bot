# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Versioned logical stage/node/role catalog and intervention binding.

Enforces closed versioned catalog registration across Chat, Knowledge, Data,
and Review; locks swappable dimensions; prevents implicit coupling of external
services (NL2SQL), routing, or rerank; and separates 2x2 single-factor edges
from combined diagonal cells.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, Rows, freeze_row

from . import recording as rec
from ._intervention_defaults import (
    DEFAULT_PROFILE_WF_VERSIONS,
    WORKFLOW_FAMILIES,
    default_stage_catalog,
)
from .recording import fail, word_set

__all__ = [
    "COMPONENT_KINDS",
    "DESIGN_ROLES",
    "NON_COUPLABLE_KINDS",
    "SCORE_BLIND_KEYS",
    "SCORE_RULE_FRAGMENTS",
    "SWAPPABLE_DIMENSIONS",
    "WORKFLOW_FAMILIES",
    "bind_intervention",
    "build_cell_intervention_spec",
    "default_stage_catalog",
    "partition_2x2_bindings",
    "scan_score_blind",
    "validate_scope_intervention_bindings",
]

DESIGN_ROLES: Final[tuple[str, ...]] = (
    "baseline",
    "model_only",
    "workflow_only",
    "model_and_workflow",
)
SWAPPABLE_DIMENSIONS: Final[tuple[str, ...]] = ("model", "workflow")
COMPONENT_KINDS: Final[tuple[str, ...]] = (
    "model_stage",
    "external_service",
    "routing",
    "rerank",
    "retrieval",
    "deterministic",
)
NON_COUPLABLE_KINDS: Final[frozenset[str]] = word_set(
    "external_service routing rerank"
)
_INTERVENTION_SCOPES: Final[frozenset[str]] = word_set(
    "none whole_chain full_workflow single_stage external_nl2sql"
)
_UNIT_GRANULARITIES: Final[frozenset[str]] = word_set("single per_unit")
_OVERRIDE_KEYS: Final[frozenset[str]] = word_set(
    "api_base api_key base_url credentials endpoint headers model_url "
    "observation_mode override overrides provider secret token"
)
SCORE_BLIND_KEYS: Final[frozenset[str]] = rec.FORBIDDEN_PROJECTION_KEYS | (
    word_set(
        "best_score cherry_pick final_score judge_score judge_verdict "
        "max_score min_score outcome_score post_hoc_selection preference_rank "
        "score score_rank score_threshold select_by_score selected_by_score "
        "top_score win_rate"
    )
)
SCORE_RULE_FRAGMENTS: Final[tuple[str, ...]] = (
    "score",
    "best_",
    "top_",
    "verdict",
    "judge",
    "post_hoc",
    "cherry",
    "win_rate",
)
_CATALOG_REQ: Final[frozenset[str]] = word_set(
    "catalog_version workflow_family workflow_version stage_key stage_order "
    "node_name role swappable_dimensions"
)
_CATALOG_ALLOWED: Final[frozenset[str]] = _CATALOG_REQ | word_set(
    "workflow_profile component_kind unit_granularity supports_reentry "
    "optional_branch coupled_external_services required_for_whole_chain"
)
_CELL_REQ: Final[frozenset[str]] = word_set(
    "cell_id workflow_family workflow_version catalog_version "
    "intervention_scope"
)
_CELL_ALLOWED: Final[frozenset[str]] = _CELL_REQ | word_set(
    "experiment_id arm_id stage_key workflow_profile "
    "baseline_workflow_profile baseline_workflow_version model_profile "
    "baseline_model_profile bound_model baseline_bound_model "
    "deployment_verified_version baseline_deployment_version design_role "
    "swappable_dimensions couple_external_services couple_routing "
    "couple_rerank coupled_changes external_nl2sql_version allow_reentry"
)
_COUPLE_FLAGS: Final[tuple[str, ...]] = (
    "couple_external_services",
    "couple_routing",
    "couple_rerank",
)
_ISOLATED_ACTION_BY_KIND: Final[dict[str, str]] = {
    "external_service": "isolated_external",
    "routing": "isolated_routing",
    "rerank": "isolated_rerank",
}
_ROLE_MATRIX_MAP: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    "baseline": ("baseline", ()),
    "model_only": ("single_factor_edge", ("model",)),
    "workflow_only": ("single_factor_edge", ("workflow",)),
    "model_and_workflow": ("diagonal", ("model", "workflow")),
}


@dataclass(frozen=True, slots=True)
class _CatalogIdentity:
    """Versioned workflow and stage/node/role coordinates."""

    catalog_version: str
    workflow_family: str
    workflow_version: str
    workflow_profile: str | None
    stage_key: str
    stage_order: int


@dataclass(frozen=True, slots=True)
class _CatalogBehavior:
    """Swappability, granularity, and external-service isolation rules."""

    node_name: str
    role: str
    component_kind: str
    swappable_dimensions: tuple[str, ...]
    unit_granularity: str
    flags: tuple[bool, bool, bool]
    coupled_external_services: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _CatalogEntry:
    """Validated versioned stage/node/role entry."""

    ident: _CatalogIdentity
    beh: _CatalogBehavior


@dataclass(frozen=True, slots=True)
class _CellCoords:
    """Cell, workflow, and catalog coordinates for intervention binding."""

    cell_id: str
    experiment_id: str | None
    arm_id: str | None
    workflow_family: str
    workflow_profile: str | None
    workflow_version: str
    catalog_version: str


@dataclass(frozen=True, slots=True)
class _CellTargeting:
    """Intervention scope, 2x2 role, and requested swappable dimensions."""

    raw_scope: str
    scope_kind: str
    stage_key: str | None
    design_role: str
    matrix_position: str
    requested_dims: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _CellModels:
    """Target and baseline model/deployment identifiers for one cell."""

    model_profile: str | None
    baseline_model_profile: str | None
    bound_model: str | None
    baseline_bound_model: str | None
    deployment_version: str | None
    baseline_deployment_version: str | None


@dataclass(frozen=True, slots=True)
class _CellBindingSpec:
    """Validated cell-level intervention request."""

    coords: _CellCoords
    target: _CellTargeting
    models: _CellModels


def scan_score_blind(
    node: Any,
    path: str,
    *,
    error_code: str = "score_based_selection_forbidden",
) -> None:
    """Recursively reject score/verdict/blind keys and provider overrides."""
    if isinstance(node, Mapping):
        for raw_key, item in node.items():
            low = str(raw_key).lower()
            if low in SCORE_BLIND_KEYS:
                fail(error_code, f"{path}.{low}")
            if low in _OVERRIDE_KEYS:
                fail("forbidden_override", f"{path}.{low}")
            scan_score_blind(item, f"{path}.<key>", error_code=error_code)
    elif rec.is_sequence(node):
        for idx, item in enumerate(node):
            scan_score_blind(item, f"{path}[{idx}]", error_code=error_code)


def _parse_dims(raw: Any, path: str) -> tuple[str, ...]:
    if not rec.is_sequence(raw):
        fail("invalid_type", path)
    seen: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or item not in SWAPPABLE_DIMENSIONS:
            fail("invalid_value", f"{path}[{idx}]")
        if item not in seen:
            seen.append(item)
    return tuple(seen)


def _parse_catalog_entry(raw: Any, idx: int) -> _CatalogEntry:
    path = f"catalog[{idx}]"
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    scan_score_blind(raw, path)
    obj = rec.thaw_strict_json(raw, path)
    rec.validate_option_keys(
        obj, required=_CATALOG_REQ, allowed=_CATALOG_ALLOWED, prefix=path
    )
    fam = obj["workflow_family"]
    if not isinstance(fam, str) or fam not in WORKFLOW_FAMILIES:
        fail("unknown_workflow_family", f"{path}.workflow_family")
    dims = _parse_dims(
        obj["swappable_dimensions"], f"{path}.swappable_dimensions"
    )
    kind = obj.get(
        "component_kind", "model_stage" if "model" in dims else "deterministic"
    )
    if not isinstance(kind, str) or kind not in COMPONENT_KINDS:
        fail("invalid_value", f"{path}.component_kind")
    coupled = tuple(
        rec.require_id_list(
            obj.get("coupled_external_services", ()),
            f"{path}.coupled_external_services",
            unique=True,
        )
    )
    if (kind in NON_COUPLABLE_KINDS or coupled) and dims:
        fail("implicit_coupling_forbidden", f"{path}.swappable_dimensions")
    gran = obj.get("unit_granularity", "single")
    if not isinstance(gran, str) or gran not in _UNIT_GRANULARITIES:
        fail("invalid_value", f"{path}.unit_granularity")
    reentry = rec.require_bool(
        obj.get("supports_reentry", False), f"{path}.supports_reentry"
    )
    opt_b = rec.require_bool(
        obj.get("optional_branch", False), f"{path}.optional_branch"
    )
    req_wc = rec.require_bool(
        obj.get("required_for_whole_chain", bool(dims) and not opt_b),
        f"{path}.required_for_whole_chain",
    )
    return _CatalogEntry(
        ident=_CatalogIdentity(
            catalog_version=rec.require_token(
                obj["catalog_version"], "id", f"{path}.catalog_version"
            ),
            workflow_family=fam,
            workflow_version=rec.require_token(
                obj["workflow_version"], "id", f"{path}.workflow_version"
            ),
            workflow_profile=rec.opt_token(
                obj.get("workflow_profile"), "id", f"{path}.workflow_profile"
            ),
            stage_key=rec.require_token(
                obj["stage_key"], "id", f"{path}.stage_key"
            ),
            stage_order=rec.require_int(
                obj["stage_order"], f"{path}.stage_order", minimum=0
            ),
        ),
        beh=_CatalogBehavior(
            node_name=rec.require_token(
                obj["node_name"], "id", f"{path}.node_name"
            ),
            role=rec.require_token(obj["role"], "id", f"{path}.role"),
            component_kind=kind,
            swappable_dimensions=dims,
            unit_granularity=gran,
            flags=(reentry, opt_b, req_wc),
            coupled_external_services=coupled,
        ),
    )


def _parse_catalog(catalog: Rows) -> tuple[str, tuple[_CatalogEntry, ...]]:
    if not rec.is_sequence(catalog) or not catalog:
        fail("empty_catalog", "catalog")
    entries: list[_CatalogEntry] = []
    seen_keys: set[tuple[str, str, str, str, str]] = set()
    version: str | None = None
    for idx, raw in enumerate(catalog):
        entry = _parse_catalog_entry(raw, idx)
        if version is None:
            version = entry.ident.catalog_version
        elif entry.ident.catalog_version != version:
            fail("catalog_version_mismatch", f"catalog[{idx}].catalog_version")
        key = (
            entry.ident.workflow_family,
            entry.ident.workflow_version,
            entry.ident.stage_key,
            entry.beh.node_name,
            entry.beh.role,
        )
        if key in seen_keys:
            fail("duplicate_catalog_entry", f"catalog[{idx}]")
        seen_keys.add(key)
        entries.append(entry)
    assert version is not None
    entries.sort(
        key=lambda e: (
            e.ident.stage_order,
            e.ident.stage_key,
            e.beh.node_name,
            e.beh.role,
        )
    )
    return version, tuple(entries)


def _detect_factor_changes(obj: Mapping[str, Any]) -> tuple[bool, bool]:
    m_changed = (
        (
            obj.get("baseline_bound_model") is not None
            and obj.get("bound_model") is not None
            and obj["bound_model"] != obj["baseline_bound_model"]
        )
        or (
            obj.get("baseline_model_profile") is not None
            and obj.get("model_profile") is not None
            and obj["model_profile"] != obj["baseline_model_profile"]
        )
        or (
            obj.get("baseline_deployment_version") is not None
            and obj.get("deployment_verified_version") is not None
            and obj["deployment_verified_version"]
            != obj["baseline_deployment_version"]
        )
    )
    w_changed = (
        obj.get("baseline_workflow_version") is not None
        and obj["workflow_version"] != obj["baseline_workflow_version"]
    ) or (
        obj.get("baseline_workflow_profile") is not None
        and obj.get("workflow_profile") is not None
        and obj["workflow_profile"] != obj["baseline_workflow_profile"]
    )
    return m_changed, w_changed


def _resolve_design_role(
    obj: Mapping[str, Any], scope_kind: str
) -> tuple[str, str, tuple[str, ...]]:
    m_changed, w_changed = _detect_factor_changes(obj)
    raw_role = obj.get("design_role")
    if raw_role is None:
        inferred_map = {
            (False, False): "baseline",
            (True, False): "model_only",
            (False, True): "workflow_only",
            (True, True): "model_and_workflow",
        }
        role = (
            "baseline"
            if scope_kind in ("none", "external_nl2sql")
            else inferred_map[(m_changed, w_changed)]
        )
    else:
        if not isinstance(raw_role, str) or raw_role not in DESIGN_ROLES:
            fail("invalid_value", "cell.design_role")
        role = raw_role
        conflated = (
            (scope_kind == "none" and role != "baseline")
            or (role == "baseline" and (m_changed or w_changed))
            or (role == "model_only" and w_changed)
            or (role == "workflow_only" and m_changed)
            or (role == "model_and_workflow" and not (m_changed and w_changed))
        )
        if conflated:
            fail("factor_conflation", "cell.design_role")
    pos, dims = _ROLE_MATRIX_MAP[role]
    return role, pos, dims


def _check_coupling_forbidden(obj: Mapping[str, Any], scope_kind: str) -> None:
    for flag in _COUPLE_FLAGS:
        if flag in obj and rec.require_bool(obj[flag], f"cell.{flag}"):
            fail("implicit_coupling_forbidden", f"cell.{flag}")
    if obj.get("coupled_changes"):
        if not rec.is_sequence(obj["coupled_changes"]):
            fail("invalid_type", "cell.coupled_changes")
        fail("implicit_coupling_forbidden", "cell.coupled_changes")
    ext_ver = rec.opt_token(
        obj.get("external_nl2sql_version"),
        "id",
        "cell.external_nl2sql_version",
    )
    if ext_ver is not None and scope_kind != "external_nl2sql":
        fail("implicit_coupling_forbidden", "cell.external_nl2sql_version")
    if scope_kind == "external_nl2sql" and ext_ver is None:
        fail("missing_field", "cell.external_nl2sql_version")


def _validate_optional_cell_tokens(
    obj: Mapping[str, Any], scope_kind: str, stage_key: str | None
) -> None:
    if "allow_reentry" in obj and obj["allow_reentry"] is not None:
        rec.require_bool(obj["allow_reentry"], "cell.allow_reentry")
    rec.opt_token(
        obj.get("baseline_workflow_profile"),
        "id",
        "cell.baseline_workflow_profile",
    )
    rec.opt_token(
        obj.get("baseline_workflow_version"),
        "id",
        "cell.baseline_workflow_version",
    )
    if scope_kind == "single_stage" and stage_key is None:
        fail("stage_key_required", "cell.stage_key")
    if scope_kind in ("whole_chain", "none") and stage_key is not None:
        fail("stage_key_forbidden", "cell.stage_key")
    if scope_kind == "external_nl2sql" and stage_key not in (None, "nl2sql"):
        fail("stage_key_forbidden", "cell.stage_key")


def _parse_cell_spec(cell: Row) -> _CellBindingSpec:
    if not isinstance(cell, Mapping):
        fail("invalid_type", "cell")
    scan_score_blind(cell, "cell")
    obj = rec.thaw_strict_json(cell, "cell")
    rec.validate_option_keys(
        obj, required=_CELL_REQ, allowed=_CELL_ALLOWED, prefix="cell"
    )
    fam = obj["workflow_family"]
    if not isinstance(fam, str) or fam not in WORKFLOW_FAMILIES:
        fail("unknown_workflow_family", "cell.workflow_family")
    raw_scope = obj["intervention_scope"]
    if not isinstance(raw_scope, str) or raw_scope not in _INTERVENTION_SCOPES:
        fail("invalid_value", "cell.intervention_scope")
    scope_kind = "whole_chain" if raw_scope == "full_workflow" else raw_scope
    _check_coupling_forbidden(obj, scope_kind)
    stage_key = rec.opt_token(obj.get("stage_key"), "id", "cell.stage_key")
    _validate_optional_cell_tokens(obj, scope_kind, stage_key)
    role, pos, role_dims = _resolve_design_role(obj, scope_kind)
    if obj.get("swappable_dimensions") is not None:
        req_dims = _parse_dims(
            obj["swappable_dimensions"], "cell.swappable_dimensions"
        )
        if set(req_dims) != set(role_dims):
            fail("factor_conflation", "cell.swappable_dimensions")
    else:
        req_dims = role_dims
    b_bound = rec.opt_token(
        obj.get("baseline_bound_model"), "id", "cell.baseline_bound_model"
    )
    b_prof = rec.opt_token(
        obj.get("baseline_model_profile"), "id", "cell.baseline_model_profile"
    )
    if (
        scope_kind == "single_stage"
        and "model" in req_dims
        and b_bound is None
        and b_prof is None
    ):
        fail("missing_field", "cell.baseline_bound_model")
    return _CellBindingSpec(
        coords=_CellCoords(
            cell_id=rec.require_token(obj["cell_id"], "id", "cell.cell_id"),
            experiment_id=rec.opt_token(
                obj.get("experiment_id"), "id", "cell.experiment_id"
            ),
            arm_id=rec.opt_token(obj.get("arm_id"), "id", "cell.arm_id"),
            workflow_family=fam,
            workflow_profile=rec.opt_token(
                obj.get("workflow_profile"), "id", "cell.workflow_profile"
            ),
            workflow_version=rec.require_token(
                obj["workflow_version"], "id", "cell.workflow_version"
            ),
            catalog_version=rec.require_token(
                obj["catalog_version"], "id", "cell.catalog_version"
            ),
        ),
        target=_CellTargeting(
            raw_scope=raw_scope,
            scope_kind=scope_kind,
            stage_key=stage_key,
            design_role=role,
            matrix_position=pos,
            requested_dims=req_dims,
        ),
        models=_CellModels(
            model_profile=rec.opt_token(
                obj.get("model_profile"), "id", "cell.model_profile"
            ),
            baseline_model_profile=b_prof,
            bound_model=rec.opt_token(
                obj.get("bound_model"), "id", "cell.bound_model"
            ),
            baseline_bound_model=b_bound,
            deployment_version=rec.opt_token(
                obj.get("deployment_verified_version"),
                "id",
                "cell.deployment_verified_version",
            ),
            baseline_deployment_version=rec.opt_token(
                obj.get("baseline_deployment_version"),
                "id",
                "cell.baseline_deployment_version",
            ),
        ),
    )


def _action_for_entry(
    spec: _CellBindingSpec, entry: _CatalogEntry
) -> tuple[bool, str]:
    kind = entry.beh.component_kind
    tgt = spec.target
    if tgt.scope_kind == "external_nl2sql":
        if kind == "external_service":
            return True, "external_service_only"
        action = _ISOLATED_ACTION_BY_KIND.get(kind, "hold_baseline")
        return False, action
    if kind in NON_COUPLABLE_KINDS:
        return False, _ISOLATED_ACTION_BY_KIND[kind]
    is_target = (
        tgt.scope_kind == "whole_chain"
        and bool(entry.beh.swappable_dimensions)
    ) or (
        tgt.scope_kind == "single_stage"
        and entry.ident.stage_key == tgt.stage_key
    )
    can_swap = (
        tgt.scope_kind != "none"
        and bool(tgt.requested_dims)
        and is_target
        and set(tgt.requested_dims).issubset(
            set(entry.beh.swappable_dimensions)
        )
    )
    if not can_swap:
        return False, "hold_baseline"
    if tgt.design_role == "model_and_workflow":
        return True, "swap_model_and_workflow"
    return (
        True,
        "swap_model" if "model" in tgt.requested_dims else "swap_workflow",
    )


def _expected_model_triplet(
    spec: _CellBindingSpec, entry: _CatalogEntry, targeted: bool
) -> tuple[str | None, str | None, str | None]:
    if entry.beh.component_kind != "model_stage":
        return None, None, None
    mods = spec.models
    if targeted and "model" in spec.target.requested_dims:
        return (
            mods.model_profile,
            mods.bound_model or mods.model_profile,
            mods.deployment_version,
        )
    return (
        mods.baseline_model_profile or mods.model_profile,
        mods.baseline_bound_model or mods.bound_model or mods.model_profile,
        mods.baseline_deployment_version or mods.deployment_version,
    )


def _build_binding_row(spec: _CellBindingSpec, entry: _CatalogEntry) -> Row:
    targeted, action = _action_for_entry(spec, entry)
    exp_mp, exp_bm, exp_dep = _expected_model_triplet(spec, entry, targeted)
    coords, tgt = spec.coords, spec.target
    ident, beh = entry.ident, entry.beh
    locked = tuple(
        d
        for d in SWAPPABLE_DIMENSIONS
        if not targeted or d not in tgt.requested_dims
    )
    isolated = beh.coupled_external_services or (
        "external_service",
        "routing",
        "external_rerank",
        "internal_rerank",
    )
    body: dict[str, Any] = {
        "cell_id": coords.cell_id,
        "experiment_id": coords.experiment_id,
        "arm_id": coords.arm_id,
        "catalog_version": coords.catalog_version,
        "workflow_family": coords.workflow_family,
        "workflow_profile": coords.workflow_profile or ident.workflow_profile,
        "workflow_version": coords.workflow_version,
        "intervention_scope": tgt.raw_scope,
        "scope_kind": tgt.scope_kind,
        "design_role": tgt.design_role,
        "matrix_position": tgt.matrix_position,
        "is_single_factor": tgt.matrix_position == "single_factor_edge",
        "is_diagonal": tgt.matrix_position == "diagonal",
        "stage_key": ident.stage_key,
        "stage_order": ident.stage_order,
        "node_name": beh.node_name,
        "role": beh.role,
        "component_kind": beh.component_kind,
        "unit_granularity": beh.unit_granularity,
        "supports_reentry": beh.flags[0],
        "optional_branch": beh.flags[1],
        "required_for_whole_chain": beh.flags[2],
        "targeted": targeted,
        "expected_action": action,
        "swappable_dimensions": beh.swappable_dimensions,
        "locked_dimensions": locked,
        "expected_model_profile": exp_mp,
        "expected_bound_model": exp_bm,
        "expected_deployment_version": exp_dep,
        "expected_workflow_profile": (
            coords.workflow_profile or ident.workflow_profile
        ),
        "expected_workflow_version": coords.workflow_version,
        "isolated_components": isolated,
    }
    body["binding_digest"] = rec.hash_canonical_json(body, "binding")
    return freeze_row(body)


def bind_intervention(cell: Row, catalog: Rows) -> Rows:
    """Bind a cell intervention strictly against a versioned stage catalog."""
    spec = _parse_cell_spec(cell)
    cat_ver, entries = _parse_catalog(catalog)
    if spec.coords.catalog_version != cat_ver:
        fail("catalog_version_mismatch", "cell.catalog_version")
    matched = tuple(
        e
        for e in entries
        if e.ident.workflow_family == spec.coords.workflow_family
        and e.ident.workflow_version == spec.coords.workflow_version
    )
    if not matched:
        fail("unknown_workflow_version", "cell.workflow_version")
    if spec.target.scope_kind == "external_nl2sql" and not any(
        e.beh.component_kind == "external_service" for e in matched
    ):
        fail("unknown_stage", "cell.intervention_scope")
    if spec.target.scope_kind == "single_stage":
        stage_entries = [
            e for e in matched if e.ident.stage_key == spec.target.stage_key
        ]
        if not stage_entries:
            fail("unknown_stage", "cell.stage_key")
        if any(
            e.beh.component_kind in NON_COUPLABLE_KINDS for e in stage_entries
        ):
            fail("implicit_coupling_forbidden", "cell.stage_key")
        req_set = set(spec.target.requested_dims)
        if req_set and not any(
            req_set.issubset(set(e.beh.swappable_dimensions))
            for e in stage_entries
        ):
            fail("stage_not_swappable", "cell.stage_key")
    return tuple(_build_binding_row(spec, e) for e in matched)


def _verify_one_binding_row(
    row: Any,
    path: str,
    expected: Mapping[str, str | None],
) -> tuple[Row, str, str | None, str | None]:
    if not isinstance(row, Mapping):
        fail("invalid_type", path)
    scan_score_blind(row, path)
    obj = rec.thaw_strict_json(row, path)
    if str(obj.get("cell_id")) != expected["cell_id"]:
        fail("parent_mismatch", f"{path}.cell_id")
    wf_ver = rec.require_token(
        obj.get("workflow_version"), "id", f"{path}.workflow_version"
    )
    if (
        expected["workflow_version"] is not None
        and wf_ver != expected["workflow_version"]
    ):
        fail("workflow_version_mismatch", f"{path}.workflow_version")
    exp_id = rec.opt_token(
        obj.get("experiment_id"), "id", f"{path}.experiment_id"
    )
    arm_id = rec.opt_token(obj.get("arm_id"), "id", f"{path}.arm_id")
    if (
        expected["experiment_id"] is not None
        and exp_id is not None
        and exp_id != expected["experiment_id"]
    ):
        fail("parent_mismatch", f"{path}.experiment_id")
    if (
        expected["arm_id"] is not None
        and arm_id is not None
        and arm_id != expected["arm_id"]
    ):
        fail("parent_mismatch", f"{path}.arm_id")
    rec.require_token(obj.get("stage_key"), "id", f"{path}.stage_key")
    rec.require_token(obj.get("role"), "id", f"{path}.role")
    claimed = rec.require_token(
        obj.get("binding_digest"), "sha256", f"{path}.binding_digest"
    )
    body = {k: v for k, v in obj.items() if k != "binding_digest"}
    if rec.hash_canonical_json(body, f"{path}.binding_digest") != claimed:
        fail("binding_digest_mismatch", f"{path}.binding_digest")
    return freeze_row(obj), wf_ver, exp_id, arm_id


def validate_scope_intervention_bindings(
    bindings: Any,
    *,
    cell_id: str,
    workflow_version: str | None,
    experiment_id: str | None = None,
    arm_id: str | None = None,
) -> Rows:
    """Validate and verify digest integrity of intervention bindings."""
    if bindings is None:
        return ()
    if not rec.is_sequence(bindings) or not bindings:
        fail("invalid_type", "scope.intervention_bindings")
    expected = {
        "cell_id": cell_id,
        "workflow_version": workflow_version,
        "experiment_id": experiment_id,
        "arm_id": arm_id,
    }
    out: list[Row] = []
    seen_meta: set[tuple[str, str | None, str | None]] = set()
    for idx, row in enumerate(bindings):
        frozen, wf_v, exp_v, arm_v = _verify_one_binding_row(
            row, f"scope.intervention_bindings[{idx}]", expected
        )
        seen_meta.add((wf_v, exp_v, arm_v))
        out.append(frozen)
    if len(seen_meta) != 1:
        fail("parent_mismatch", "scope.intervention_bindings")
    return tuple(out)


def partition_2x2_bindings(cell_bindings: Sequence[Rows]) -> Row:
    """Partition 2x2 cell bindings separating single-factor edges/diagonal."""
    if not rec.is_sequence(cell_bindings) or not cell_bindings:
        fail("invalid_type", "cell_bindings")
    buckets: dict[str, list[str]] = {role: [] for role in DESIGN_ROLES}
    seen: set[str] = set()
    for idx, group in enumerate(cell_bindings):
        if not rec.is_sequence(group) or not group:
            fail("invalid_type", f"cell_bindings[{idx}]")
        cids: set[str] = set()
        roles: set[str] = set()
        for r_idx, row in enumerate(group):
            p = f"cell_bindings[{idx}][{r_idx}]"
            if not isinstance(row, Mapping):
                fail("invalid_type", p)
            cids.add(
                rec.require_token(row.get("cell_id"), "id", f"{p}.cell_id")
            )
            role_val = row.get("design_role")
            if not isinstance(role_val, str) or role_val not in buckets:
                fail("invalid_value", f"{p}.design_role")
            roles.add(role_val)
        if len(cids) != 1 or len(roles) != 1:
            fail("invalid_value", f"cell_bindings[{idx}]")
        cid, role = next(iter(cids)), next(iter(roles))
        if cid in seen:
            fail("duplicate_cell_id", f"cell_bindings[{idx}]")
        seen.add(cid)
        buckets[role].append(cid)
    return freeze_row(
        {
            "baseline": tuple(sorted(buckets["baseline"])),
            "single_factor_edges": {
                "model_only": tuple(sorted(buckets["model_only"])),
                "workflow_only": tuple(sorted(buckets["workflow_only"])),
            },
            "combined_diagonal": tuple(sorted(buckets["model_and_workflow"])),
            "single_factor_cell_ids": tuple(
                sorted((*buckets["model_only"], *buckets["workflow_only"]))
            ),
            "diagonal_cell_ids": tuple(sorted(buckets["model_and_workflow"])),
        }
    )


def build_cell_intervention_spec(
    exec_ctx: rec.CellExec,
    *,
    experiment_id: str,
    catalog_version: str,
) -> Row:
    """Build a ``bind_intervention`` cell input mapping from ``CellExec``."""
    prof, arm = exec_ctx.profile, exec_ctx.arm
    wf_name = str(arm["workflow_profile"])
    sel = str(prof.get("selected_agent") or "")
    if sel in WORKFLOW_FAMILIES:
        fam = sel
    else:
        matched_fam = next(
            (f for f in WORKFLOW_FAMILIES if wf_name.startswith(f)), None
        )
        if matched_fam is None:
            fail("unknown_workflow_family", "cell.workflow_family")
        fam = matched_fam
    wf_ver = str(
        prof.get("workflow_version")
        or DEFAULT_PROFILE_WF_VERSIONS.get(wf_name, wf_name)
    )
    payload: dict[str, Any] = {
        "cell_id": str(exec_ctx.cell["cell_id"]),
        "experiment_id": experiment_id,
        "arm_id": str(arm["arm_id"]),
        "workflow_family": fam,
        "workflow_profile": wf_name,
        "workflow_version": wf_ver,
        "catalog_version": catalog_version,
        "intervention_scope": str(arm["intervention_scope"]),
        "stage_key": arm["stage_key"],
        "model_profile": str(arm["model_profile"]),
        "baseline_model_profile": prof.get("baseline_model_profile"),
        "bound_model": prof.get("bound_model"),
        "baseline_bound_model": prof.get("baseline_bound_model"),
        "deployment_verified_version": prof.get("deployment_verified_version"),
        "baseline_deployment_version": prof.get("baseline_deployment_version"),
        "baseline_workflow_profile": prof.get("baseline_workflow_profile"),
        "baseline_workflow_version": prof.get("baseline_workflow_version"),
    }
    if prof.get("design_role") is not None:
        payload["design_role"] = prof["design_role"]
    return freeze_row(payload)

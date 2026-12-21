# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server-owned profile catalog and synthetic double for the C5 matrix CLI."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

_AbortFn = Callable[[str, str], NoReturn]

if TYPE_CHECKING:
    from mcp_server_phytomni.contracts.bot_run_config import Row
    from mcp_server_phytomni.experiments import RunContext

__all__ = [
    "build_matrix_profiles_impl",
    "compute_cell_request_digests",
    "default_synthetic_matrix_executor_impl",
    "resolve_trust_for_binding",
    "revise_matrix_pack_impl",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_MAX_PACK_FILE_BYTES = 16 * 1024 * 1024
_SAFE_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_TRUST_BUNDLE_KEYS: frozenset[str] = frozenset({"schema_version", "locks"})
_BINDING_MATCH_KEYS: tuple[str, ...] = (
    "experiment_id",
    "executor_repo",
    "batch_id",
    "observation_id",
    "projection_digest",
)
_PROTECTED_SEAL_OPTS: frozenset[str] = frozenset(
    {
        "producer_commit",
        "contract_manifest_sha256",
        "witness_ref",
        "witness_manifest_sha256",
    }
)
_SECRET_KEY_TOKENS: tuple[str, ...] = (
    "api_key",
    "access_key",
    "secret",
    "password",
    "token",
    "credential",
    "authorization",
    "cookie",
    "private_key",
    "license_key",
    "dsn",
)
_BLIND_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "scores",
        "gold",
        "judgments",
        "verdicts",
        "arm_label_private",
        "private_plan",
        "blind_key",
        "rubric",
    }
)


def _profile_entry(
    model: Any,
    workflow: Any,
    *,
    deployment_manifest: Mapping[str, Mapping[str, Any]] | None,
    deps: Any,
) -> dict[str, Any]:
    services = (
        deployment_manifest.get("services", deployment_manifest)
        if isinstance(deployment_manifest, Mapping)
        else {}
    )
    svc_info = (
        services.get(model.service_alias)
        if isinstance(services, Mapping)
        else None
    )
    dep_ver: str | None = None
    dep_dig: str | None = None
    if isinstance(svc_info, Mapping) and svc_info.get("deployment_digest"):
        dep_ver = str(svc_info["deployment_digest"])
        dep_dig = deps.rec.hash_canonical_json(
            {"service_alias": model.service_alias, "deployment": dep_ver},
            "deployment_evidence_digest",
        )
    tpl_sha = deps.rec.hash_canonical_json(
        {
            "workflow_profile": workflow.name,
            "prompt_path": workflow.prompt_path or "system/ai4ps",
        },
        "prompt_template",
    )
    use_ret = bool(workflow.use_retrieval)
    gen = model.generation
    return {
        "workflow_profile": workflow.name,
        "model_profile": model.name,
        "workflow_version": workflow.workflow_version,
        "selected_agent": workflow.agent_name,
        "stage_key": ("retrieve_and_generate" if use_ret else "chat_generate"),
        "role_key": "generator",
        "requested_model": model.model_id,
        "bound_model": model.model_id,
        "service_alias": model.service_alias,
        "deployment_verified_version": dep_ver,
        "deployment_evidence_digest": dep_dig,
        "prompt_templates": (
            {"template_id": f"tpl-{workflow.name}", "sha256": tpl_sha},
        ),
        "tool_permissions": ("css_search",) if use_ret else (),
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
        "retrieval_policy": workflow.query_type if use_ret else None,
        "internal_rerank_policy": bool(workflow.internal_rerank_policy),
        "external_rerank_policy": (
            workflow.external_rerank_policy if use_ret else "off"
        ),
        "generation_params": {
            "temperature": gen.temperature,
            "top_p": gen.top_p,
            "frequency_penalty": gen.frequency_penalty,
            "presence_penalty": gen.presence_penalty,
            "n": 1,
            "max_tokens": gen.max_tokens or 256,
            "reasoning_effort": gen.reasoning_effort,
            "response_format_type": "text",
            "missing_evidence_reasons": (),
        },
    }


def _extra_workflows(deps: Any) -> dict[str, Any]:
    p = deps.profiles
    return {
        "data-nl2sql-v1": p.WorkflowProfile(
            name="data-nl2sql-v1",
            workflow_version="wf-data-nl2sql-v1",
            graph=p.WorkflowGraphOptions(
                agent_name="DataAgent",
                evidence_mode="matched_retrieval_autonomous",
                subgraph_id="data",
            ),
            retrieval=p.WorkflowRetrievalPolicy(
                use_retrieval=False,
                internal_rerank_policy=False,
                external_rerank_policy="off",
            ),
        ),
        "knowledge-auto-v1": p.WorkflowProfile(
            name="knowledge-auto-v1",
            workflow_version="wf-knowledge-auto-v1",
            graph=p.WorkflowGraphOptions(
                agent_name="KnowledgeAgent",
                evidence_mode="matched_retrieval_autonomous",
                subgraph_id="knowledge",
            ),
            retrieval=p.WorkflowRetrievalPolicy(
                use_retrieval=True,
                internal_rerank_policy=True,
                external_rerank_policy="auto",
                query_type="hybrid",
            ),
        ),
    }


def build_matrix_profiles_impl(
    deps: Any,
    *,
    registry: Any | None = None,
    deployment_manifest: Mapping[str, Mapping[str, Any]] | None = None,
) -> Row:
    """Build the finite server-owned C5 matrix profile catalog."""
    reg = registry or deps.profiles.DEFAULT_PROFILE_REGISTRY
    workflows = {**_extra_workflows(deps), **reg.workflows}
    short_wf = {
        "chat-direct-v1": "chat",
        "knowledge-hybrid-v1": "know",
        "knowledge-auto-v1": "know-auto",
        "data-nl2sql-v1": "data",
        "review-deep-v1": "review",
    }
    short_m = {"model-profile-a": "a", "model-profile-b": "b"}
    catalog: dict[str, Any] = {}
    for m_name, model in reg.models.items():
        for w_name, wf in workflows.items():
            entry = _profile_entry(
                model, wf, deployment_manifest=deployment_manifest, deps=deps
            )
            catalog[f"cfg-{w_name}--{m_name}"] = entry
            if w_name in short_wf and m_name in short_m:
                catalog[f"cfg-{short_wf[w_name]}-{short_m[m_name]}-v1"] = entry
    return deps.cfg.freeze_row(catalog)


def _rerank_state_dict(
    applicable: bool, policy: str | None, enabled: bool
) -> dict[str, Any]:
    raw_status = (
        ("applied" if enabled else "explicit_off") if applicable else None
    )
    effective = ("enabled" if enabled else "disabled") if applicable else None
    return {
        "applicable": applicable,
        "policy": (policy or "off") if applicable else None,
        "raw_status": raw_status,
        "effective": effective,
        "degraded_reason": None,
    }


def default_synthetic_matrix_executor_impl(
    cell_input: Row,
    context: RunContext,
    deps: Any,
    abort_fn: Any,
) -> Row:
    """Deterministic offline double sharing ``execute_projection``."""
    if context.observation_mode != "synthetic":
        abort_fn("forbidden_override", "context.observation_mode")
    prof = cell_input["profile"]
    bound = prof.get("bound_model")
    use_ret = prof.get("retrieval_policy") is not None
    int_pol = (
        ("on" if bool(prof.get("internal_rerank_policy", False)) else "off")
        if use_ret
        else None
    )
    ext_pol = (
        str(prof.get("external_rerank_policy") or "off") if use_ret else None
    )
    out_dig = deps.rec.hash_canonical_json(
        {
            "cell_id": cell_input["cell_id"],
            "input_digest": cell_input["input_digest"],
            "bound_model": bound,
            "workflow_profile": prof["workflow_profile"],
        },
        "synthetic.output",
    )
    dep_ver = prof.get("deployment_verified_version")
    ev_mode = str(
        cell_input["arm"]["evidence_mode"]
        if "arm" in cell_input
        else ("matched_retrieval_autonomous" if use_ret else "none")
    )
    ret_mode = deps.exp.map_retrieval_mode(
        prof.get("retrieval_policy"),
        evidence_mode=ev_mode,
        evidence_boundary=(
            "fixed_final" if ev_mode == "fixed_evidence" else None
        ),
        retrieval_occurred=use_ret,
    )
    return deps.cfg.freeze_row(
        {
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "output_digest": out_dig,
            "response_digest": out_dig,
            "bound_model": bound,
            "reported_model": bound,
            "deployment_verified_version": dep_ver,
            "deployment_evidence_digest": prof.get(
                "deployment_evidence_digest"
            ),
            "seed_verification": "unverified",
            "retrieval_mode": ret_mode,
            "retrieval_policy": prof.get("retrieval_policy"),
            "internal_rerank_policy": int_pol,
            "external_rerank_policy": ext_pol,
            "internal_rerank": _rerank_state_dict(
                use_ret, int_pol, int_pol == "on"
            ),
            "external_rerank": _rerank_state_dict(
                use_ret, ext_pol, ext_pol != "off"
            ),
            "missing_evidence_reasons": (
                ()
                if dep_ver is not None
                else ("deployment_manifest_unavailable",)
            ),
            "usage": {
                "tool_attempts_charged": 0,
                "tool_attempts_pending": 0,
                "model_calls": 1,
                "prompt_tokens": 24,
                "completion_tokens": 12,
                "cost_usd": 0.002,
                "duration_ms": 40,
                "has_unknown_usage": False,
            },
        }
    )


def compute_cell_request_digests(
    plan: Row,
    profs: Mapping[str, Row],
    deps: Any,
) -> dict[str, str]:
    """Compute canonical per-cell attempt ``request_digest`` values."""
    arms_by_id = {str(a["arm_id"]): a for a in plan["arms"]}
    scs_by_id = {str(s["scenario_id"]): s for s in plan["scenarios"]}
    history = deps.digests.context_digest(())
    out: dict[str, str] = {}
    for cell in plan["assigned_cells"]:
        cid = str(cell["cell_id"])
        arm = arms_by_id[str(cell["arm_id"])]
        sc = scs_by_id[str(cell["scenario_id"])]
        prof = profs[str(arm["requested_config"])]
        mat_digs = [
            (
                str(r)
                if _SHA256_RE.fullmatch(str(r))
                else deps.rec.hash_canonical_json(
                    {"material_ref": str(r)}, "mats"
                )
            )
            for r in sc["material_refs"]
        ]
        in_dig = deps.digests.input_digest(
            {
                "question": str(sc["question_id"]),
                "materials": mat_digs,
                "evidence_snapshot": prof.get("evidence_snapshot"),
                "context_digest": history,
            }
        )
        seed = (
            cell["seed_requested"]
            if arm["randomness_protocol"] == "seed_controlled"
            else None
        )
        out[cid] = deps.rec.hash_canonical_json(
            {
                "input_digest": in_dig,
                "bound_model": prof.get("bound_model"),
                "seed_sent": seed,
            },
            "attempt.request_digest",
        )
    return out


def resolve_trust_for_binding(
    trust_obj: Mapping[str, Any],
    binding: Mapping[str, Any],
    deps: Any,
    abort_fn: _AbortFn,
) -> tuple[dict[str, Any], tuple[Row, ...] | None]:
    """Resolve either a single trust lock or a multi-lock bundle by binding."""
    if "locks" not in trust_obj:
        return dict(trust_obj), None
    if set(trust_obj.keys()) != _TRUST_BUNDLE_KEYS:
        abort_fn("invalid_format", "trust")
    sv = trust_obj["schema_version"]
    if (
        isinstance(sv, bool)
        or not isinstance(sv, int)
        or sv != int(deps.cfg.SCHEMA_VERSION)
    ):
        abort_fn("invalid_schema_version", "trust.schema_version")
    raw_locks = trust_obj["locks"]
    if not isinstance(raw_locks, list) or not raw_locks:
        abort_fn("invalid_type", "trust.locks")
    bind_vals: dict[str, str] = {}
    for key in _BINDING_MATCH_KEYS:
        val = binding.get(key)
        if not isinstance(val, str) or not val:
            abort_fn("invalid_format", f"binding.{key}")
        bind_vals[key] = val
    frozen_locks: list[Row] = []
    matches: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_locks):
        if not isinstance(entry, dict):
            abort_fn("invalid_type", f"trust.locks[{idx}]")
        frozen_locks.append(deps.cfg.freeze_row(entry))
        if all(
            isinstance(entry.get(k), str) and entry.get(k) == bind_vals[k]
            for k in _BINDING_MATCH_KEYS
        ):
            matches.append(dict(entry))
    if not matches:
        abort_fn("trust_lock_not_found", "trust")
    if len(matches) > 1:
        abort_fn("trust_lock_conflict", "trust")
    return matches[0], tuple(frozen_locks)


def _read_prior_file_safe(
    path: Path, err_path: str, abort_fn: _AbortFn
) -> bytes:
    try:
        if path.is_symlink():
            abort_fn("symlink_rejected", err_path)
        fd = os.open(path, _SAFE_READ_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            abort_fn("symlink_rejected", err_path)
        abort_fn("pack_io_failed", err_path)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            abort_fn("invalid_pack_files", err_path)
        if st.st_size > _MAX_PACK_FILE_BYTES:
            abort_fn("file_too_large", err_path)
        data = os.read(fd, _MAX_PACK_FILE_BYTES + 1)
    except OSError:
        abort_fn("pack_io_failed", err_path)
    finally:
        os.close(fd)
    if len(data) > _MAX_PACK_FILE_BYTES:
        abort_fn("file_too_large", err_path)
    return data


def _verify_prior_manifest_binding(
    manifest: Row,
    identity: tuple[Row, Mapping[str, Any], Mapping[str, Any], str, str],
    abort_fn: _AbortFn,
) -> None:
    plan, binding, trust, commit_sha, contract_sha = identity
    expected = {
        "experiment_id": str(plan["experiment_id"]),
        "executor_repo": str(plan["executor_repo"]),
        "batch_id": str(plan["batch_id"]),
        "observation_id": str(binding["observation_id"]),
        "plan_digest": str(plan["plan_digest"]),
        "projection_digest": str(trust["projection_digest"]),
        "assigned_cell_set_digest": str(plan["assigned_cell_set_digest"]),
        "producer_commit": commit_sha,
        "contract_manifest_sha256": contract_sha,
    }
    for fld, exp_val in expected.items():
        if str(manifest[fld]) != exp_val:
            abort_fn("prior_manifest_mismatch", f"prior.manifest.{fld}")


def _load_prior_snapshot(
    prior_dir: Path,
    identity: tuple[Row, Mapping[str, Any], Mapping[str, Any], str, str],
    deps: Any,
    abort_fn: _AbortFn,
) -> tuple[dict[str, Any], str, int]:
    try:
        if not prior_dir.is_dir():
            abort_fn("missing_pack_dir", "cli.revise_from")
        names = sorted(p.name for p in prior_dir.iterdir())
    except OSError:
        abort_fn("pack_io_failed", "cli.revise_from")
    if names != sorted(["manifest.json", *deps.cfg.JSONL_FILENAMES]):
        abort_fn("invalid_pack_files", "cli.revise_from")
    mbytes = _read_prior_file_safe(
        prior_dir / "manifest.json", "prior.manifest.json", abort_fn
    )
    manifest = deps.cfg.parse_record("manifest", mbytes)
    _verify_prior_manifest_binding(manifest, identity, abort_fn)
    files_by_name = {str(f["path"]): f for f in manifest["files"]}
    tables: dict[str, list[dict[str, Any]]] = {}
    for fname in deps.cfg.JSONL_FILENAMES:
        raw = _read_prior_file_safe(
            prior_dir / fname, f"prior.{fname}", abort_fn
        )
        fmeta = files_by_name.get(fname)
        if (
            fmeta is None
            or len(raw) != int(fmeta["byte_length"])
            or hashlib.sha256(raw).hexdigest() != str(fmeta["sha256"])
        ):
            abort_fn("file_integrity_mismatch", f"prior.{fname}")
        kind = fname.removesuffix(".jsonl")
        rows = deps.cfg.parse_jsonl_records(kind, raw)
        if len(rows) != int(fmeta["row_count"]):
            abort_fn("file_integrity_mismatch", f"prior.{fname}")
        tables[kind] = [deps.cfg.thaw_row(row) for row in rows]
    snapshot: dict[str, Any] = {
        "schema_version": int(manifest["schema_version"]),
        "experiment_id": str(manifest["experiment_id"]),
        "batch_id": str(manifest["batch_id"]),
        "plan_digest": str(manifest["plan_digest"]),
        "projection_digest": str(manifest["projection_digest"]),
        "assigned": [
            {"cell_id": str(sc["cell_id"])} for sc in tables["scenarios"]
        ],
        "stream_watermarks": [
            deps.cfg.thaw_row(wm) for wm in manifest["stream_watermarks"]
        ],
        **tables,
    }
    return (
        snapshot,
        hashlib.sha256(mbytes).hexdigest(),
        int(manifest["batch_revision"]),
    )


def _scan_evidence_keys(node: Any, path: str, abort_fn: _AbortFn) -> None:
    if isinstance(node, Mapping):
        for raw_k, val in node.items():
            key = str(raw_k)
            low = key.lower()
            child = f"{path}.{key}"
            if any(tok in low for tok in _SECRET_KEY_TOKENS):
                abort_fn("secret_key_forbidden", child)
            if low in _BLIND_KEY_TOKENS:
                abort_fn("blind_key_forbidden", child)
            _scan_evidence_keys(val, child, abort_fn)
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _scan_evidence_keys(item, f"{path}[{idx}]", abort_fn)


def _apply_shared_evidence_refs(
    snapshot: dict[str, Any],
    clean_ev: dict[str, Any],
    deps: Any,
    abort_fn: _AbortFn,
) -> None:
    shared_refs = clean_ev.pop("scenario_shared_evidence_refs", None)
    if shared_refs is None:
        return
    if not isinstance(shared_refs, Mapping):
        abort_fn("invalid_type", "evidence.scenario_shared_evidence_refs")
    raw_changed = clean_ev.get("changed_cell_ids")
    if not isinstance(raw_changed, list) or not all(
        isinstance(c, str) for c in raw_changed
    ):
        abort_fn("invalid_type", "evidence.changed_cell_ids")
    allowed = set(raw_changed) & {
        str(sc["cell_id"]) for sc in snapshot["scenarios"]
    }
    for cid_key, refs in shared_refs.items():
        if not isinstance(cid_key, str) or cid_key not in allowed:
            abort_fn("invalid_value", "evidence.scenario_shared_evidence_refs")
        if not isinstance(refs, list) or not refs:
            abort_fn("invalid_type", "evidence.scenario_shared_evidence_refs")
        for idx, item in enumerate(refs):
            deps.rec.require_token(
                item, "id", f"evidence.scenario_shared_evidence_refs[{idx}]"
            )
    for sc in snapshot["scenarios"]:
        cid = str(sc["cell_id"])
        if cid in shared_refs:
            sc["shared_evidence_refs"] = list(shared_refs[cid])


def _validate_evidence_seal_opts(
    clean_ev: Mapping[str, Any], abort_fn: _AbortFn
) -> None:
    ev_opts = clean_ev.get("seal_options")
    if ev_opts is None:
        return
    if not isinstance(ev_opts, Mapping):
        abort_fn("invalid_type", "evidence.seal_options")
    for key in sorted(ev_opts):
        if str(key) in _PROTECTED_SEAL_OPTS:
            abort_fn("forbidden_seal_option", f"evidence.seal_options.{key}")


def revise_matrix_pack_impl(
    paths: tuple[Path, Path, Path],
    evidence_obj: Mapping[str, Any],
    identity: tuple[Row, Mapping[str, Any], Mapping[str, Any], str, str],
    deps: Any,
    hooks: tuple[Any, Any],
) -> Row:
    """Publish an authorized whole-batch revision via ``revise_batch``."""
    prior_dir, output_dir, reg_path = paths
    _scan_evidence_keys(evidence_obj, "evidence", hooks[1])
    snapshot, prior_sha, prior_rev = _load_prior_snapshot(
        prior_dir, identity, deps, hooks[1]
    )
    clean_ev = dict(evidence_obj)
    _validate_evidence_seal_opts(clean_ev, hooks[1])
    _apply_shared_evidence_refs(snapshot, clean_ev, deps, hooks[1])
    result = deps.exp.revise_batch(
        deps.cfg.freeze_row(
            {
                "pack_dir": str(prior_dir),
                "manifest_sha256": prior_sha,
                "batch_revision": prior_rev,
            }
        ),
        deps.cfg.freeze_row(snapshot),
        deps.cfg.freeze_row(clean_ev),
        dest=output_dir,
        seal_options={
            "producer_commit": identity[3],
            "contract_manifest_sha256": identity[4],
        },
    )
    if not result.get("accepted") or not result.get("published"):
        hooks[1](
            str(
                result.get("reason_code")
                or result.get("error_code")
                or "revision_rejected"
            ),
            "revision",
        )
    registration = result["registration"]
    hooks[0](
        reg_path,
        deps.rec.encode_canonical_json(
            deps.cfg.thaw_row(registration), "registration"
        )
        + b"\n",
        "registration",
    )
    return deps.cfg.freeze_row(registration)

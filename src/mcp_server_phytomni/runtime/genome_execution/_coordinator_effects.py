# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Guarded side-effect, staging, and remote-send helpers for coordinator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import httpx
from mcp.shared.exceptions import McpError

from ._coordinator_checks import verify_final_binding
from ._coordinator_models import (
    CoordinatorOptions,
    CoordinatorProof,
    FinalBindingContext,
)
from .admission import (
    StageCounts,
    StageHooks,
    StageOptions,
    run_prebound_stage,
)
from .dispatch import confirm_dispatch_accepted, mark_dispatch_unknown
from .platform import PrebindProof
from .records import Tx
from .workspace import View

__all__ = [
    "EffectCallbacks",
    "ExecEnv",
    "run_side_effects",
]


class ExecEnv(NamedTuple):
    """Immutable bundle passed into side-effect and send helpers."""

    proof: CoordinatorProof
    opts: CoordinatorOptions
    view: View
    prebind: PrebindProof


class EffectCallbacks(NamedTuple):
    """Guard and copy-execution callbacks provided by coordinator."""

    recheck_guards: Callable[
        [Tx, Any, CoordinatorProof, CoordinatorOptions], tuple[str, ...]
    ]
    abort_post_reserve: Callable[
        [Tx, Any, CoordinatorOptions, tuple[str, ...]], tuple[str, ...]
    ]
    run_copy_plans: Callable[
        [Tx, Any, CoordinatorProof, CoordinatorOptions], tuple[str, ...]
    ]


def _build_final_context(
    tx: Tx, state: Any, env: ExecEnv
) -> FinalBindingContext:
    assert state.adm.permit is not None
    cap = state.intent.model_capability
    live_map = (
        env.proof.resolve_live_mapping()
        if env.proof.resolve_live_mapping is not None
        else env.proof.live_mapping
    )
    return FinalBindingContext(
        owner_id=state.intent.owner_id,
        parent_id=state.intent.parent_id,
        child_id=state.intent.child_id,
        start=env.view.start,
        permit=state.adm.permit,
        prebind=env.prebind,
        expected_auth_generation=state.intent.expected_auth_generation,
        current_auth_generation=state.acct.auth_gen,
        expected_maintenance_generation=(
            state.intent.expected_maintenance_generation
        ),
        current_maintenance_generation=state.acct.maint_gen,
        authority=env.proof.authority,
        expected_owner_scope=env.proof.expected_owner_scope,
        live_mapping=live_map,
        handles=(
            state.art.model_config.handles if state.art.model_config else ()
        ),
        broker=cap.broker if cap is not None else None,
        caller_role=cap.audience if cap is not None else "",
        now=tx.now,
    )


def _mark_unknown_outcome(
    tx: Tx,
    state: Any,
    hooks: Any,
    disp_key: str,
    reason: str,
) -> tuple[str, ...]:
    mark_dispatch_unknown(tx, disp_key, reason=reason)
    state.stage.reconciliation_required = True
    if hooks.on_reconcile_required is not None:
        hooks.on_reconcile_required(disp_key, reason)
    return ("send_outcome_unknown_reconcile_only",)


def _finalize_remote_response(
    tx: Tx,
    state: Any,
    hooks: Any,
    disp_key: str,
    res: Any,
) -> tuple[str, ...]:
    state.io.sent = True
    state.stage.forwarded = True
    if not isinstance(res, Mapping):
        return _mark_unknown_outcome(
            tx, state, hooks, disp_key, "missing_remote_task_id"
        )
    state.art.remote_result = dict(res)
    job_id = str(res.get("id") or res.get("task_id") or "")
    inst_id = str(res.get("instance_id") or job_id)
    if not job_id or not inst_id:
        return _mark_unknown_outcome(
            tx, state, hooks, disp_key, "missing_remote_task_id"
        )
    confirm_dispatch_accepted(tx, disp_key, job_id, inst_id)
    return ()


def _execute_send(
    tx: Tx, state: Any, env: ExecEnv, callbacks: EffectCallbacks
) -> tuple[str, ...]:
    hooks = env.opts.side_effects
    if (
        hooks is None
        or hooks.send_remote is None
        or state.art.dispatch is None
    ):
        return ()
    state.trace.append("final_bind_check")
    guard_errs = callbacks.recheck_guards(tx, state, env.proof, env.opts)
    if guard_errs:
        return callbacks.abort_post_reserve(tx, state, env.opts, guard_errs)
    ok, bind_errs = verify_final_binding(_build_final_context(tx, state, env))
    if not ok:
        return callbacks.abort_post_reserve(tx, state, env.opts, bind_errs)
    disp_key = state.art.dispatch.dispatch_key or ""
    state.trace.append("send")
    try:
        res = hooks.send_remote(
            state.art.dispatch, env.view, env.prebind, state.art.model_config
        )
    except (
        ConnectionError,
        TimeoutError,
        OSError,
        httpx.HTTPError,
        McpError,
    ) as exc:
        return _mark_unknown_outcome(tx, state, hooks, disp_key, str(exc))
    return _finalize_remote_response(tx, state, hooks, disp_key, res)


def _run_staged_forward(
    tx: Tx,
    state: Any,
    env: ExecEnv,
    meta_refs: tuple[str, ...],
    callbacks: EffectCallbacks,
) -> tuple[str, ...]:
    hooks = env.opts.side_effects
    assert hooks is not None
    assert env.proof.platform_proof is not None
    assert env.proof.binding is not None
    assert env.proof.resolve_live_mapping is not None
    send_errs: list[str] = []

    def _stage(_v: View, _p: PrebindProof) -> StageCounts:
        state.trace.append("stage")
        refs = (
            hooks.on_stage_artifact_refs()
            if hooks.on_stage_artifact_refs is not None
            else meta_refs
        )
        grants = (
            len(state.art.model_config.grants) if state.art.model_config else 0
        )
        return StageCounts(
            int(state.io.output_dir_created),
            int(state.io.meta_written),
            grants,
            refs,
        )

    def _forward(v: View, p: PrebindProof) -> None:
        fwd_env = ExecEnv(env.proof, env.opts, v, p)
        send_errs.extend(_execute_send(tx, state, fwd_env, callbacks))

    def _quarantine(
        sk: Any, refs: tuple[str, ...], reasons: tuple[str, ...]
    ) -> None:
        if hooks.quarantine is not None:
            hooks.quarantine(sk, refs, reasons)

    result = run_prebound_stage(
        env.view,
        env.proof.platform_proof,
        env.proof.binding,
        StageHooks(
            resolve_live_mapping=env.proof.resolve_live_mapping,
            stage_fn=_stage,
            forward_fn=_forward,
            quarantine_fn=_quarantine,
            launch_fn=hooks.launch_user_code,
        ),
        options=StageOptions(
            now=tx.now,
            authority=env.proof.authority,
            expected_owner_scope=env.proof.expected_owner_scope,
            requirement=env.proof.requirement,
            supervision_required=env.proof.supervision_required,
            supervision_status=env.proof.supervision_status,
            supervision_config=env.proof.supervision_config,
        ),
    )
    state.stage.staged = result.staged
    state.stage.quarantined = result.quarantined
    if result.reconciliation_required:
        state.stage.reconciliation_required = True
    if not result.forwarded:
        state.stage.forwarded = False
        if not result.reconciliation_required and not state.io.sent:
            return callbacks.abort_post_reserve(
                tx, state, env.opts, result.rejection_reasons
            )
        return result.rejection_reasons
    return tuple(send_errs)


def run_side_effects(
    tx: Tx,
    state: Any,
    proof: CoordinatorProof,
    opts: CoordinatorOptions,
    callbacks: EffectCallbacks,
) -> tuple[str, ...]:
    """Run guarded output dir creation, copies, metadata, stage, and send."""
    hooks = opts.side_effects
    if hooks is None or proof.view is None or state.adm.prebind is None:
        return ()
    env = ExecEnv(proof, opts, proof.view, state.adm.prebind)
    if hooks.create_output_dir is not None:
        errs = callbacks.recheck_guards(tx, state, proof, opts)
        if errs:
            return callbacks.abort_post_reserve(tx, state, opts, errs)
        state.trace.append("create_output_dir")
        hooks.create_output_dir(env.view, env.prebind)
        state.io.output_dir_created = True
    copy_errs = callbacks.run_copy_plans(tx, state, proof, opts)
    if copy_errs:
        return copy_errs
    meta_refs: tuple[str, ...] = ()
    if hooks.write_meta is not None:
        errs = callbacks.recheck_guards(tx, state, proof, opts)
        if errs:
            return callbacks.abort_post_reserve(tx, state, opts, errs)
        state.trace.append("write_meta")
        written = hooks.write_meta(
            env.view, env.prebind, state.art.model_config
        )
        state.io.meta_written = True
        meta_refs = tuple(written) if written else ()
    if proof.resolve_live_mapping is not None and (
        proof.platform_proof is not None and proof.binding is not None
    ):
        return _run_staged_forward(tx, state, env, meta_refs, callbacks)
    return _execute_send(tx, state, env, callbacks)

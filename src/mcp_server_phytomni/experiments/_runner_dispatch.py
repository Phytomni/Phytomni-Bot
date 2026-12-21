# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal dispatch helpers and controlled DataAgent entry for C5 runner.

Extracts cell execution outcome decoding, witness notification, and the
approved controlled DataAgent invocation path (supporting explicit
``is_rewrite=False`` strictly inside ``controlled_experiment`` scopes).
"""

from __future__ import annotations

import hashlib
import importlib
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

from mcp_server_phytomni.agents.shared.profiles import current_controlled_hook
from mcp_server_phytomni.contracts.bot_run_config import (
    REASON_CODE_PATTERN,
    Row,
    freeze_row,
)

from . import recording as rec
from .recording import RunContext, fail
from .scope import cell_scope, current_cell_scope

if TYPE_CHECKING:
    from mcp_server_phytomni.runtime.locale import SupportedLocale

__all__ = [
    "dispatch_cell",
    "notify_witness",
    "run_controlled_data_agent",
]

_REASON_RE: Final[re.Pattern[str]] = re.compile(REASON_CODE_PATTERN)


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


def notify_witness(
    cell_id: str,
    context: RunContext,
    bundle: rec.RunOutcomeBundle,
    events: Sequence[Mapping[str, Any]],
) -> None:
    """Register stream watermark and dispatch fact on the witness sink."""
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


async def dispatch_cell(
    exec_ctx: rec.CellExec,
    ids: rec.CellIds,
    stream_id: str,
    context: RunContext,
    *,
    cell_input_parts: tuple[Row, str, str],
) -> rec.RunOutcomeBundle:
    """Invoke ``context.executor`` in ``cell_scope`` and normalize output."""
    cell_input, history, in_dig = cell_input_parts
    t0 = rec.require_token(context.clock(), "ts", "clock.started_ts")
    seed = (
        exec_ctx.cell["seed_requested"]
        if exec_ctx.arm["randomness_protocol"] == "seed_controlled"
        else None
    )
    try:
        with cell_scope(
            context,
            cell=exec_ctx.cell,
            stage_input_digest=in_dig,
            intervention_bindings=exec_ctx.intervention_bindings,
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


def _build_controlled_data_call(
    validated: Any,
) -> tuple[Any, dict[str, Any]]:
    """Lazily resolve DataAgent runtime dependencies and call options."""
    cfg = importlib.import_module(
        "mcp_server_phytomni.config.defaults"
    ).DataConfig()
    support_mod = importlib.import_module(
        "mcp_server_phytomni.mcp.handler_support"
    )
    rt = support_mod.load_handler_runtime()
    tid = importlib.import_module(
        "mcp_server_phytomni.mcp.handlers"
    ).private_agent_thread_id()
    rewrite_fn = importlib.import_module(
        "mcp_server_phytomni.agents.data.agent"
    ).rewrite_nl2sql
    call_opts: dict[str, Any] = {
        **support_mod.retrieve_kwargs(cfg),
        **support_mod.chat_kwargs(cfg, rt.sensitive, locale=validated.locale),
        "css_data_kb_id": cfg.CSS_DATA_KB_ID,
        "page_size": cfg.DATA_PAGE_SIZE,
        "dialog_id": f"{tid}-nl2sql" if tid is not None else cfg.DIALOG_ID,
        "thread_id": tid,
        "database_url": cfg.DATABASE_URL,
        "subject_id": cfg.SUBJECT_ID,
        "workspace_id": cfg.WORKSPACE_ID,
        "simplify_response": cfg.SIMPLIFY_RESPONSE,
        "need_insight": cfg.NEED_INSIGHT,
    }
    return rewrite_fn, call_opts


async def run_controlled_data_agent(
    user_query: str,
    *,
    is_rewrite: bool = False,
    locale: SupportedLocale | None = None,
) -> dict[str, Any]:
    """Run ``rewrite_nl2sql`` under approved controlled experiment settings.

    Reuses the exact ``DataAgent`` schema validation, permissions, locale,
    retrieval, chat, and NL2SQL service configuration as ``handle_data_agent``.
    Passing ``is_rewrite=False`` (direct original question without rewrite) is
    permitted strictly inside an active ``controlled_experiment`` cell scope.
    """
    rewrite_flag = rec.require_bool(is_rewrite, "data.is_rewrite")
    if not rewrite_flag:
        scope = current_cell_scope()
        hook = current_controlled_hook()
        if scope is None or hook is None:
            fail("controlled_scope_required", "data.is_rewrite")
        if scope.execution_mode != "controlled_experiment":
            fail("product_baseline_direct_forbidden", "data.is_rewrite")
    pydantic_mod = importlib.import_module("pydantic")
    schemas_mod = importlib.import_module("mcp_server_phytomni.mcp.schemas")
    try:
        validated = schemas_mod.DataAgent(user_query=user_query, locale=locale)
    except pydantic_mod.ValidationError:
        fail("invalid_input", "data.args")
    rewrite_fn, call_opts = _build_controlled_data_call(validated)
    return await rewrite_fn(
        user_query=validated.user_query,
        is_rewrite=rewrite_flag,
        **call_opts,
    )

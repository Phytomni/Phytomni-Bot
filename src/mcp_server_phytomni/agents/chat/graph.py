# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Node functions and conditional router for the chat LangGraph.

Three nodes mirror ``phyto_chat`` / ``phyto_chat_with_follow``:
``prepare_context_node`` materialises OBS upload context,
``generate_node`` issues the primary LLM completion, and
``follow_up_node`` generates embedded follow-up questions. Nodes
delegate to ``service.py`` helpers so graph and legacy paths stay
behaviorally equivalent and ``run_phyto_chat_cached`` keys match.
"""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import ExitStack
from typing import Any, Literal

from langgraph.runtime import Runtime

from ...common.responses import (
    first_message,
    message_content,
    parse_follow_up_questions,
)
from ...mcp.progress_events import emit_progress
from ...runtime.memory import MemoryGraphContext
from ...runtime.outbound import (
    OutboundPoolName,
    current_task_pool_lease_counts,
)
from ..shared.conversation_messages import build_model_messages
from ..shared.memory_context import memory_context_for_graph
from ..shared.profiles import (
    ControlledExecutionHook,
    apply_role_to_chat_kwargs,
    current_controlled_hook,
    current_stage_role,
    should_skip_follow_up_in_scope,
    stage_role_scope,
    template_meta_scope,
)
from . import service
from ._c5_observe import (
    prompt_template_evidence,
    sha256_canonical,
    visible_input_digest,
)
from .service import (
    CHAT_CONFIG,
    _apply_locale_instruction,
    _chat_options,
    _query_with_upload_context,
    _run_phyto_chat,
)
from .state import ChatState


def chat_messages_for_state(
    state: ChatState, system_prompt: str
) -> list[dict[str, str]]:
    """Build the provider message list from explicit Chat state."""
    return build_model_messages(
        system_prompt=system_prompt,
        user_query=state["user_query"],
        conversation_messages=state.get("conversation_messages"),
    )


def _task_retrieval_count() -> int:
    counts = current_task_pool_lease_counts()
    if counts is None:
        return 0
    return int(counts.get(OutboundPoolName.CSS_SEARCH, 0)) + int(
        counts.get(OutboundPoolName.CSS_RERANK, 0)
    )


def _record_prepare_stage(
    hook: ControlledExecutionHook,
    vis_dig: str | None,
    *,
    stage_status: str,
    out_dig: str | None,
    upload_meta: tuple[bool, int],
) -> None:
    has_upload, file_count = upload_meta
    hook.record_stage(
        "prepare",
        {
            "stage_key": "prepare",
            "role_key": "context_preparer",
            "stage_status": stage_status,
            "visible_input_digest": vis_dig,
            "stage_input_digest": vis_dig,
            "stage_output_digest": out_dig,
            "has_upload_context": has_upload,
            "obs_file_count": file_count,
            "isolation": dict(hook.isolation_metadata),
            "missing_evidence_reasons": [],
        },
    )


async def prepare_context_node(state: ChatState) -> dict[str, Any]:
    """Materialize OBS upload context into the working state.

    When ``obs_file_list`` is empty, emit a ``None`` upload_context so
    downstream nodes can distinguish "no files attached" from "files
    attached but conversion produced no usable text". When the list
    is non-empty, delegate to the existing
    :func:`agents.chat.service._query_with_upload_context` helper so
    the OBS download + markdown conversion + bounded-context format
    stays exactly aligned with the legacy ``phyto_chat`` code path;
    the rewritten query also replaces ``user_query`` in the working
    state so ``generate_node`` reads the augmented form directly.
    """
    obs_file_list = list(state.get("obs_file_list") or [])
    is_follow_up = current_stage_role() == ("follow_up", "follow_up_generator")
    hook = None if is_follow_up else current_controlled_hook()
    vis_dig: str | None = None
    ret_before = _task_retrieval_count() if hook is not None else 0
    if hook is not None:
        if hook.execution_mode == "controlled_experiment":
            hook.resolve_role("prepare", "context_preparer")
            hook.validate_constraints(
                "prepare",
                {
                    "obs_file_count": len(obs_file_list),
                    "use_retrieval": False,
                },
            )
        vis_dig = visible_input_digest(
            state["user_query"],
            obs_file_list,
            state.get("conversation_messages"),
            state.get("locale"),
        )
    if not obs_file_list:
        if hook is not None:
            _record_prepare_stage(
                hook,
                vis_dig,
                stage_status="succeeded",
                out_dig=vis_dig,
                upload_meta=(False, 0),
            )
        return {"upload_context": None}
    chat_kwargs = dict(state.get("chat_kwargs") or {})
    options = _chat_options(chat_kwargs)
    try:
        rewritten = await _query_with_upload_context(
            state["user_query"], obs_file_list, options
        )
    except BaseException as exc:
        if hook is not None:
            status = (
                "cancelled"
                if isinstance(exc, asyncio.CancelledError)
                else "failed"
            )
            _record_prepare_stage(
                hook,
                vis_dig,
                stage_status=status,
                out_dig=None,
                upload_meta=(False, len(obs_file_list)),
            )
        raise
    if hook is not None:
        ret_delta = max(0, _task_retrieval_count() - ret_before)
        out_dig = sha256_canonical(
            {
                "rewritten_sha256": hashlib.sha256(
                    rewritten.encode("utf-8")
                ).hexdigest()
            }
        )
        _record_prepare_stage(
            hook,
            vis_dig,
            stage_status="succeeded",
            out_dig=out_dig,
            upload_meta=(True, len(obs_file_list)),
        )
        if ret_delta > 0:
            hook.validate_constraints(
                "attempt_post_send", {"retrieval_calls": ret_delta}
            )
    return {"user_query": rewritten, "upload_context": rewritten}


async def _invoke_chat_llm(
    messages: list[dict[str, str]],
    options: dict[str, Any],
    semaphore: Any,
) -> dict[str, Any]:
    if semaphore is not None:
        async with semaphore:
            return await _run_phyto_chat(messages, options)
    return await _run_phyto_chat(messages, options)


def _build_generate_stage_base(
    state: ChatState,
    options: dict[str, Any],
    raw_system: str,
    stage_role: tuple[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    stage_key, role_key = stage_role
    extra_paths: tuple[tuple[str, str], ...] = (
        ((options["prompt_file"], "system/follow_up_questions"),)
        if stage_key == "follow_up"
        else ()
    )
    tpls, p_dig, tpl_missing = prompt_template_evidence(
        options["prompt_file"],
        options["prompt_path"],
        raw_system,
        extra_paths=extra_paths,
    )
    vis_dig = visible_input_digest(
        state["user_query"],
        state.get("obs_file_list") or (),
        state.get("conversation_messages"),
        options.get("locale"),
    )
    tpl_meta = {
        "prompt_templates": tpls,
        "prompt_digest": p_dig,
        "visible_input_digest": vis_dig,
        "missing_evidence_reasons": list(tpl_missing),
    }
    base_stage = {
        "stage_key": stage_key,
        "role_key": role_key,
        **tpl_meta,
        "stage_input_digest": vis_dig,
    }
    return base_stage, tpl_meta


async def _run_observed_generate(
    hook: ControlledExecutionHook,
    state: ChatState,
    options: dict[str, Any],
    raw_system: str,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    stage_key, role_key = current_stage_role() or ("generate", "generator")
    base_stage, tpl_meta = _build_generate_stage_base(
        state, options, raw_system, (stage_key, role_key)
    )
    base_stage["isolation"] = dict(hook.isolation_metadata)
    semaphore = (state.get("chat_kwargs") or {}).get("semaphore")
    try:
        with ExitStack() as stack:
            stack.enter_context(stage_role_scope(stage_key, role_key))
            stack.enter_context(template_meta_scope(tpl_meta))
            response = await _invoke_chat_llm(messages, options, semaphore)
    except BaseException as exc:
        status = (
            "cancelled"
            if isinstance(exc, asyncio.CancelledError)
            else "failed"
        )
        hook.record_stage(
            stage_key,
            {
                **base_stage,
                "stage_status": status,
                "stage_output_digest": None,
            },
        )
        raise
    out_dig = sha256_canonical({"content": message_content(response)})
    hook.record_stage(
        stage_key,
        {
            **base_stage,
            "stage_status": "succeeded",
            "stage_output_digest": out_dig,
        },
    )
    return response


async def generate_node(
    state: ChatState,
    runtime: Runtime[MemoryGraphContext] | None = None,
) -> dict[str, Any]:
    """Issue the primary LLM completion using the chat service helpers.

    Mirrors the message-assembly + ``_run_phyto_chat`` dispatch shape
    inside :func:`agents.chat.service.phyto_chat` so cache keys on
    ``run_phyto_chat_cached`` match between the legacy function path
    and the new graph path. Any ``semaphore`` passed through
    ``chat_kwargs`` still gates the call to limit concurrent LLM
    requests, preserving the legacy concurrency contract.
    """
    emit_progress("responding", 0, detail="generating response")
    chat_kwargs = dict(state.get("chat_kwargs") or {})
    hook = current_controlled_hook()
    stage_key, role_key = current_stage_role() or ("generate", "generator")
    if hook is not None and hook.execution_mode == "controlled_experiment":
        role_cfg = hook.resolve_role(stage_key, role_key)
        chat_kwargs = apply_role_to_chat_kwargs(chat_kwargs, role_cfg)
    options = _chat_options(chat_kwargs)
    raw_system = service.get_prompt(
        options["prompt_file"], options["prompt_path"]
    )
    system_prompt = _apply_locale_instruction(raw_system, options)
    memory_context = memory_context_for_graph(
        runtime.context if runtime is not None else None
    )
    if memory_context:
        system_prompt = f"{system_prompt}\n\n{memory_context}"
    messages = chat_messages_for_state(state, system_prompt)
    if hook is None:
        response = await _invoke_chat_llm(
            messages, options, chat_kwargs.get("semaphore")
        )
        return {"response": response}
    response = await _run_observed_generate(
        hook, state, options, raw_system, messages
    )
    return {"response": response}


async def follow_up_node(
    state: ChatState,
    runtime: Runtime[MemoryGraphContext] | None = None,
) -> dict[str, Any]:
    """Generate follow-up questions and embed them into the response.

    Mirrors the second-LLM-call shape inside
    :func:`agents.chat.service.phyto_chat_with_follow`. Mutates the
    primary response dict in place (the assistant message's
    ``follow_up_questions`` key) so consumers reading
    ``state["response"]["choices"][0]["message"]["follow_up_questions"]``
    see the same field they always have.
    """
    emit_progress("follow_up", 0, detail="generating follow-up questions")
    hook = current_controlled_hook()
    if (
        hook is not None
        and hook.execution_mode == "controlled_experiment"
        and not hook.with_follow_up
    ):
        hook.validate_constraints("follow_up", {"follow_up_attempted": True})
    response = state.get("response")
    if response is None:
        return {}
    chat_kwargs = dict(state.get("chat_kwargs") or {})
    prompt_file = chat_kwargs.get("prompt_file", CHAT_CONFIG.PROMPT_FILE)
    follow_query = service.get_prompt(
        prompt_file,
        "system/follow_up_questions",
        {
            "user_query": state["user_query"],
            "system_response": message_content(response),
        },
    )
    memory_context = memory_context_for_graph(
        runtime.context if runtime is not None else None
    )
    if memory_context:
        follow_query = f"{memory_context}\n\n{follow_query}"
    follow_kwargs = {**chat_kwargs, "prompt_file": prompt_file}
    conversation_messages = state.get("conversation_messages")
    if conversation_messages:
        follow_kwargs["conversation_messages"] = conversation_messages
    with stage_role_scope("follow_up", "follow_up_generator"):
        follow_response = await service.phyto_chat(
            follow_query, **follow_kwargs
        )
    follow_list = parse_follow_up_questions(message_content(follow_response))
    message = first_message(response)
    if message is not None:
        message.update({"follow_up_questions": follow_list})
    return {"response": response}


def route_after_generate(
    state: ChatState,
) -> Literal["follow_up_node", "__end__"]:
    """Route to ``follow_up_node`` unless the caller opted out.

    The legacy split between ``phyto_chat`` (no follow-up) and
    ``phyto_chat_with_follow`` (with follow-up) becomes one graph
    plus a ``with_follow_up`` switch threaded through ``chat_kwargs``
    so the same compiled subgraph serves both call sites.

    Returns:
        ``"follow_up_node"`` when ``chat_kwargs.with_follow_up`` is
        absent or truthy (legacy ``phyto_chat_with_follow`` default);
        ``"__end__"`` otherwise (legacy ``phyto_chat`` no-follow path).
    """
    if should_skip_follow_up_in_scope():
        return "__end__"
    chat_kwargs = state.get("chat_kwargs") or {}
    if chat_kwargs.get("with_follow_up", True):
        return "follow_up_node"
    return "__end__"

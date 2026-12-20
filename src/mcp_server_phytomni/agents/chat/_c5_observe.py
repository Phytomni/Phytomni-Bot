# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Sanitized C5 stage and attempt observation helpers for Chat execution.

Extracts whitelisted model identities, template and visible-input digests,
seed evidence, explicit retries, and unverified-never-observed markers without
ever recording raw user prompts, responses, credentials, or URLs.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ...common.prompts import load_template
from ...contracts.canonical_json import canonical_sha256
from ...contracts.run_digests import prompt_templates_digest
from ...func_cache.key_builder import current_cache_isolation_scope
from ...runtime.call_ledger import (
    classify_call_exception,
    extract_reported_model,
)
from ...runtime.outbound import (
    OutboundPoolName,
    OutboundPoolRegistry,
    current_task_pool_lease_counts,
)
from ...runtime.outbound.lifecycle import sanitize_provenance_token
from ..shared.profiles import (
    ControlledExecutionHook,
    current_controlled_hook,
    current_stage_role,
    current_template_meta,
)

__all__ = [
    "ChatSendSlot",
    "finish_chat_send_observation",
    "observed_chat_send",
    "prepare_chat_send_observation",
    "prompt_template_evidence",
    "record_cache_bypass_event",
    "record_cache_hit_event",
    "record_retry_event",
    "record_skipped_follow_up",
    "sha256_canonical",
    "snapshot_retrieval_started",
    "visible_input_digest",
]


@dataclass(slots=True)
class ChatSendSlot:
    """Mutable carrier capturing a normalized completion for post-send."""

    normalized: Mapping[str, Any] | None = None


_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._:-]+")


def sha256_canonical(payload: Any) -> str:
    """Return a strict canonical JSON SHA-256 hex digest over ``payload``."""
    return canonical_sha256(payload)


def _sanitize_template_id(prompt_path: str) -> str:
    cleaned = _SAFE_ID_RE.sub("-", prompt_path.replace("/", ":")).strip("-:")
    if not cleaned or not cleaned[0].isalnum():
        return "tpl-chat-default"
    return cleaned[:128]


def prompt_template_evidence(
    prompt_file: str,
    prompt_path: str,
    rendered_fallback: str,
    *,
    extra_paths: Sequence[tuple[str, str]] = (),
) -> tuple[list[dict[str, str]], str | None, list[str]]:
    """Compute ordered template refs, digest, and missing-evidence reasons."""
    del rendered_fallback
    entries: list[dict[str, str]] = []
    missing: list[str] = []
    targets: list[tuple[str, str]] = [
        (prompt_file, prompt_path),
        *((p_file, p_path) for p_file, p_path in extra_paths),
    ]
    for p_file, p_path in targets:
        try:
            raw_body = load_template(p_file, p_path)
            raw_bytes = str(raw_body).encode("utf-8")
        except (FileNotFoundError, KeyError, ValueError, OSError):
            if "prompt_template_missing" not in missing:
                missing.append("prompt_template_missing")
            continue
        entries.append(
            {
                "template_id": _sanitize_template_id(p_path),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        )
    digest = prompt_templates_digest(entries) if entries else None
    return entries, digest, missing


def visible_input_digest(
    user_query: str,
    obs_file_list: Sequence[str],
    conversation_messages: Sequence[Mapping[str, Any]] | None,
    locale: Any,
) -> str:
    """Return a content-free digest of visible Chat turn inputs."""
    history_items = [
        {
            "role": str(item.get("role", "")),
            "content_sha256": hashlib.sha256(
                str(item.get("content", "")).encode("utf-8")
            ).hexdigest(),
        }
        for item in (conversation_messages or ())
        if isinstance(item, Mapping)
    ]
    file_hashes = [
        hashlib.sha256(str(path).encode("utf-8")).hexdigest()
        for path in obs_file_list
    ]
    return sha256_canonical(
        {
            "question_sha256": hashlib.sha256(
                user_query.encode("utf-8")
            ).hexdigest(),
            "obs_file_digests": file_hashes,
            "history_items": history_items,
            "locale": str(locale or ""),
        }
    )


def snapshot_retrieval_started(outbound_obj: Any) -> int | None:
    """Return task-local retrieval pool starts, or None if unobservable."""
    pools = getattr(outbound_obj, "pools", None)
    if not isinstance(pools, OutboundPoolRegistry):
        return None
    task_counts = current_task_pool_lease_counts()
    if task_counts is None:
        return None
    return int(task_counts.get(OutboundPoolName.CSS_SEARCH, 0)) + int(
        task_counts.get(OutboundPoolName.CSS_RERANK, 0)
    )


def _resolve_verified_deployment(
    outbound_obj: Any,
    role_cfg: Mapping[str, Any],
) -> tuple[str | None, str | None, str, bool]:
    """Extract verified deployment strictly from runtime independent facts."""
    dep = getattr(outbound_obj, "deployment", None)
    if dep is None:
        return None, None, "unknown", False
    dep_ver = sanitize_provenance_token(
        getattr(dep, "deployment_verified_version", None)
    )
    missing_reason = getattr(dep, "missing_evidence_reason", None)
    if (
        dep_ver is None
        or dep_ver == "unverified"
        or missing_reason is not None
    ):
        return None, None, "unknown", False
    raw_dig = sanitize_provenance_token(
        getattr(dep, "deployment_digest", None)
    )
    build_ver = sanitize_provenance_token(getattr(dep, "build_version", None))
    if raw_dig is not None and _SHA256_RE.fullmatch(raw_dig):
        ev_dig = raw_dig
    else:
        ev_dig = sha256_canonical(
            {
                "deployment_verified_version": dep_ver,
                "deployment_digest": raw_dig,
                "build_version": build_ver,
            }
        )
    expected = sanitize_provenance_token(
        role_cfg.get("deployment_verified_version")
    )
    mismatch = (
        expected is not None
        and expected != "unverified"
        and expected != dep_ver
    )
    return dep_ver, ev_dig, "verified", mismatch


def _seed_evidence(
    hook: ControlledExecutionHook,
    seed_sent: int | None,
    normalized: Mapping[str, Any] | None,
) -> tuple[bool, bool, str, str]:
    """Return ``(seed_echoed, seed_echo_verified, verification, basis)``."""
    if hook.randomness_protocol == "natural_random":
        return False, False, "not_applicable", "natural_random"
    if seed_sent is None:
        return False, False, "unsupported", "provider_seed_not_sent"
    raw_seed = normalized.get("seed") if normalized is not None else None
    echoed = (
        isinstance(raw_seed, int)
        and not isinstance(raw_seed, bool)
        and raw_seed == seed_sent
    )
    if echoed:
        return True, False, "echo_only", "echo_only_insufficient"
    return False, False, "unverified", "no_provider_echo"


def _implicit_retry_evidence(
    sdk_max_retries: Any,
) -> tuple[bool, int | None, str]:
    """Classify SDK implicit retry observability without fabricating 0."""
    if (
        isinstance(sdk_max_retries, int)
        and not isinstance(sdk_max_retries, bool)
        and sdk_max_retries == 0
    ):
        return True, 0, "disabled"
    return False, None, "unknown"


def _retrieval_evidence(
    before: int | None,
    after: int | None,
) -> tuple[int | None, bool, str]:
    """Return ``(retrieval_calls, verified, status)`` from pool deltas."""
    if before is not None and after is not None:
        delta = max(0, after - before)
        status = "observed_none" if delta == 0 else "observed_calls"
        return delta, True, status
    return None, False, "unknown"


def _request_digest(
    params: Mapping[str, Any], bound_model: str, seed_sent: int | None
) -> str:
    return sha256_canonical(
        {
            "messages_sha256": sha256_canonical(params["messages"]),
            "bound_model": bound_model,
            "seed_sent": seed_sent,
            "temperature": params.get("temperature"),
            "top_p": params.get("top_p"),
            "max_tokens": params.get("max_tokens"),
            "n": params.get("n"),
        }
    )


def prepare_chat_send_observation(
    hook: ControlledExecutionHook,
    outbound_obj: Any,
    params: dict[str, Any],
    *,
    attempt_no: int,
    bypassed: bool,
) -> dict[str, Any]:
    """Bind controlled seed, enforce pre-send constraints, and snapshot."""
    stage_key, role_key = current_stage_role() or ("generate", "generator")
    role_cfg: Mapping[str, Any] = (
        hook.resolve_role(stage_key, role_key)
        if hook.execution_mode == "controlled_experiment"
        else {}
    )
    bound_model = str(params["model"])
    seed_sent: int | None = None
    if (
        hook.execution_mode == "controlled_experiment"
        and hook.randomness_protocol == "seed_controlled"
        and hook.seed_requested is not None
    ):
        params["seed"] = hook.seed_requested
        seed_sent = hook.seed_requested

    sdk_max_retries = getattr(
        getattr(outbound_obj, "openai", None), "max_retries", None
    )
    dep_info = _resolve_verified_deployment(outbound_obj, role_cfg)
    retrieval_before = snapshot_retrieval_started(outbound_obj)
    hook.validate_constraints(
        "attempt_pre_send",
        {
            "stage_key": stage_key,
            "role_key": role_key,
            "bound_model": bound_model,
            "seed_requested": hook.seed_requested,
            "seed_sent": seed_sent,
            "randomness_protocol": hook.randomness_protocol,
            "deployment_verified_version": dep_info[0],
            "sdk_max_retries": sdk_max_retries,
            "attempt_no": attempt_no,
            "retrieval_observable": retrieval_before is not None,
            "cache_isolation_active": (
                current_cache_isolation_scope() is not None
            ),
        },
    )
    return {
        "stage_key": stage_key,
        "role_key": role_key,
        "attempt_no": attempt_no,
        "bypassed": bypassed,
        "requested_model": str(
            role_cfg.get("requested_model")
            or role_cfg.get("model_profile")
            or bound_model
        ),
        "bound_model": bound_model,
        "deployment_verified_version": dep_info[0],
        "deployment_evidence_digest": dep_info[1],
        "deployment_evidence_status": dep_info[2],
        "deployment_mismatch": dep_info[3],
        "seed_sent": seed_sent,
        "sdk_max_retries": sdk_max_retries,
        "retrieval_before": retrieval_before,
        "request_digest": _request_digest(params, bound_model, seed_sent),
        "template_meta": dict(current_template_meta() or {}),
    }


def _collect_missing_reasons(
    prepared: Mapping[str, Any],
    *,
    has_response: bool,
    reported: str | None,
    flags: tuple[bool, bool, str],
) -> list[str]:
    imp_obs, ret_ver, seed_ver = flags
    missing: list[str] = list(
        prepared["template_meta"].get("missing_evidence_reasons") or ()
    )
    if has_response and reported is None:
        missing.append("reported_model_missing")
    if prepared["deployment_verified_version"] is None:
        missing.append("deployment_version_unverified")
    if not imp_obs:
        missing.append("implicit_retries_unverified")
    if not ret_ver:
        missing.append("retrieval_absence_unverified")
    if seed_ver in ("echo_only", "unverified", "unsupported"):
        missing.append("seed_enforcement_unverified")
    return missing


def _resolve_attempt_outcome(
    error: BaseException | None,
) -> tuple[str, str | None]:
    if error is None:
        return "succeeded", None
    if isinstance(error, asyncio.CancelledError):
        return "cancelled", "cancelled"
    return classify_call_exception(error)


def _attempt_deviations(
    prepared: Mapping[str, Any], retrieval_calls: int | None
) -> list[str]:
    deviations: list[str] = []
    if retrieval_calls is not None and retrieval_calls > 0:
        deviations.append("unexpected_retrieval_call")
    if prepared.get("deployment_mismatch"):
        deviations.append("deployment_version_mismatch")
    return deviations


def _sanitized_reported_model(
    normalized: Mapping[str, Any] | None,
) -> str | None:
    if normalized is None:
        return None
    sanitized = sanitize_provenance_token(extract_reported_model(normalized))
    return None if sanitized in (None, "unknown") else sanitized


def finish_chat_send_observation(
    hook: ControlledExecutionHook,
    outbound_obj: Any,
    prepared: Mapping[str, Any],
    *,
    normalized: Mapping[str, Any] | None,
    error: BaseException | None,
) -> None:
    """Record sanitized post-send Chat attempt observation on ``hook``."""
    reported = _sanitized_reported_model(normalized)
    seed_ev = _seed_evidence(hook, prepared["seed_sent"], normalized)
    imp_ev = _implicit_retry_evidence(prepared["sdk_max_retries"])
    ret_ev = _retrieval_evidence(
        prepared["retrieval_before"],
        snapshot_retrieval_started(outbound_obj),
    )
    outcome, err_code = _resolve_attempt_outcome(error)
    iso = current_cache_isolation_scope()
    tpl = prepared["template_meta"]
    missing = _collect_missing_reasons(
        prepared,
        has_response=normalized is not None,
        reported=reported,
        flags=(imp_ev[0], ret_ev[1], seed_ev[2]),
    )
    hook.record_attempt(
        {
            "stage_key": prepared["stage_key"],
            "role_key": prepared["role_key"],
            "attempt_no": prepared["attempt_no"],
            "requested_model": prepared["requested_model"],
            "bound_model": prepared["bound_model"],
            "provider_reported_model": reported,
            "deployment_verified_version": prepared[
                "deployment_verified_version"
            ],
            "deployment_evidence_digest": prepared[
                "deployment_evidence_digest"
            ],
            "deployment_evidence_status": prepared[
                "deployment_evidence_status"
            ],
            "randomness_protocol": hook.randomness_protocol,
            "seed_requested": hook.seed_requested,
            "seed_sent": prepared["seed_sent"],
            "seed_echoed": seed_ev[0],
            "seed_echo_verified": seed_ev[1],
            "seed_verification": seed_ev[2],
            "seed_evidence_basis": seed_ev[3],
            "implicit_retries_observed": imp_ev[0],
            "implicit_retries_count": imp_ev[1],
            "implicit_retries_status": imp_ev[2],
            "retrieval_calls": ret_ev[0],
            "retrieval_verified": ret_ev[1],
            "retrieval_observation_status": ret_ev[2],
            "prompt_templates": tpl.get("prompt_templates"),
            "prompt_digest": tpl.get("prompt_digest"),
            "visible_input_digest": tpl.get("visible_input_digest"),
            "request_digest": prepared["request_digest"],
            "response_digest": (
                sha256_canonical(normalized)
                if normalized is not None
                else None
            ),
            "cache_state": "bypassed" if prepared["bypassed"] else "computed",
            "cache_identity": iso.cache_identity if iso is not None else None,
            "inflight_identity": (
                iso.inflight_identity if iso is not None else None
            ),
            "dedup_identity": iso.dedup_identity if iso is not None else None,
            "observation_mode": hook.observation_mode,
            "real_eligible": 0 if hook.observation_mode != "observed" else 1,
            "outcome": outcome,
            "error_code": err_code,
            "missing_evidence_reasons": missing,
            "policy_deviation_codes": _attempt_deviations(prepared, ret_ev[0]),
        }
    )
    if ret_ev[0] is not None and ret_ev[0] > 0:
        hook.validate_constraints(
            "attempt_post_send", {"retrieval_calls": ret_ev[0]}
        )


@contextmanager
def observed_chat_send(
    outbound_obj: Any,
    params: dict[str, Any],
    *,
    attempt_no: int,
    bypassed: bool,
) -> Iterator[ChatSendSlot]:
    """Bracket one Chat completion send with pre-send and post-send facts."""
    slot = ChatSendSlot()
    hook = current_controlled_hook()
    if hook is None:
        yield slot
        return
    prepared = prepare_chat_send_observation(
        hook,
        outbound_obj,
        params,
        attempt_no=attempt_no,
        bypassed=bypassed,
    )
    try:
        yield slot
    except BaseException as exc:
        finish_chat_send_observation(
            hook,
            outbound_obj,
            prepared,
            normalized=slot.normalized,
            error=exc,
        )
        raise
    finish_chat_send_observation(
        hook,
        outbound_obj,
        prepared,
        normalized=slot.normalized,
        error=None,
    )


def record_skipped_follow_up(hook: ControlledExecutionHook | None) -> None:
    """Record a skipped follow-up stage and event when disabled by profile."""
    if hook is None:
        return
    hook.record_stage(
        "follow_up",
        {
            "stage_key": "follow_up",
            "role_key": "follow_up_generator",
            "stage_status": "skipped",
            "skip_reason": "follow_up_disabled",
            "prompt_templates": None,
            "prompt_digest": None,
            "stage_input_digest": None,
            "stage_output_digest": None,
            "isolation": dict(hook.isolation_metadata),
            "missing_evidence_reasons": [],
        },
    )
    hook.record_event(
        {
            "event_type": "follow_up_skipped",
            "stage_key": "follow_up",
            "role_key": "follow_up_generator",
            "reason_code": "follow_up_disabled",
        }
    )


def record_cache_bypass_event(
    hook: ControlledExecutionHook | None,
    *,
    bound_model: str,
) -> None:
    """Record explicit isolation evidence even when caching is bypassed."""
    if hook is None:
        return
    iso = current_cache_isolation_scope()
    hook.record_event(
        {
            "event_type": "cache_bypassed",
            "cache_state": "bypassed",
            "bound_model": bound_model,
            "cache_policy": (
                iso.cache_policy if iso is not None else "disabled"
            ),
            "cache_identity": iso.cache_identity if iso is not None else None,
            "inflight_identity": (
                iso.inflight_identity if iso is not None else None
            ),
            "dedup_identity": iso.dedup_identity if iso is not None else None,
        }
    )


def record_cache_hit_event(
    hook: ControlledExecutionHook | None,
    *,
    cache_state: str,
    bound_model: str,
) -> None:
    """Record a cache direct/wait hit observed inside a controlled scope."""
    if hook is None:
        return
    iso = current_cache_isolation_scope()
    hook.record_event(
        {
            "event_type": "cache_hit",
            "cache_state": cache_state,
            "bound_model": bound_model,
            "cache_identity": iso.cache_identity if iso is not None else None,
            "inflight_identity": (
                iso.inflight_identity if iso is not None else None
            ),
        }
    )


def record_retry_event(
    hook: ControlledExecutionHook | None,
    *,
    attempt_no: int,
    retry_code: str,
    max_retries: int,
) -> None:
    """Record an explicit outer retry inside a controlled scope."""
    if hook is None:
        return
    hook.record_event(
        {
            "event_type": "model_retry",
            "attempt_no": attempt_no,
            "next_attempt_no": attempt_no + 1,
            "reason_code": retry_code,
            "max_retries": max_retries,
        }
    )

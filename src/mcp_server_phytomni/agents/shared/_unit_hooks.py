# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Domain-neutral work-unit context and unit-callback carriers for C5 hooks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ControlledUnitCallbacks",
    "current_work_unit",
    "enrich_and_notify_work_unit_attempt",
    "work_unit_scope",
]

_ACTIVE_WORK_UNIT: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "phytomni_active_work_unit",
    default=None,
)
_WORK_UNIT_ATTEMPT_SINK: ContextVar[
    Callable[[Mapping[str, Any]], None] | None
] = ContextVar(
    "phytomni_work_unit_attempt_sink",
    default=None,
)


@dataclass(frozen=True, slots=True)
class ControlledUnitCallbacks:
    """Optional stage/unit expectation, selection, and read callbacks."""

    expect_units: (
        Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], None] | None
    ) = None
    select_output: (
        Callable[[Mapping[str, Any], Mapping[str, Any]], None] | None
    ) = None
    read_stage_instances: (
        Callable[[str | None], Sequence[Mapping[str, Any]]] | None
    ) = None
    read_selected_outputs: (
        Callable[[str], Mapping[int, Mapping[str, Any]]] | None
    ) = None


def current_work_unit() -> Mapping[str, Any] | None:
    """Return active task-local work-unit metadata, if any."""
    return _ACTIVE_WORK_UNIT.get()


@contextmanager
def work_unit_scope(
    meta: Mapping[str, Any] | None,
    *,
    on_attempt: Callable[[Mapping[str, Any]], None] | None = None,
) -> Iterator[Mapping[str, Any] | None]:
    """Bind task-local work-unit metadata and optional attempt listener."""
    meta_tok = _ACTIVE_WORK_UNIT.set(meta)
    sink_tok = _WORK_UNIT_ATTEMPT_SINK.set(on_attempt)
    try:
        yield meta
    finally:
        _WORK_UNIT_ATTEMPT_SINK.reset(sink_tok)
        _ACTIVE_WORK_UNIT.reset(meta_tok)


def enrich_and_notify_work_unit_attempt(
    payload: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Attach active work-unit coordinates and notify any unit attempt sink."""
    meta = _ACTIVE_WORK_UNIT.get()
    enriched: Mapping[str, Any] = payload
    if meta is not None:
        merged = dict(payload)
        for key in ("stage_id", "work_unit_id", "unit_index"):
            if merged.get(key) is None and meta.get(key) is not None:
                merged[key] = meta[key]
        enriched = merged
    sink = _WORK_UNIT_ATTEMPT_SINK.get()
    if sink is not None:
        sink(enriched)
    return enriched

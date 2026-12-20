# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared registry for reusable agent instances.

Classes: AgentRegistryIsolationScope, GraphRegistry (via langgraph_runner).
Functions: get_cached_agent, clear_agent_registry, agent_fingerprint_values,
    isolated_agent_registry_scope, current_isolated_agent_registry.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from ..agents.shared.profiles import (
    WorkflowProfile,
    compute_workflow_signature,
    extract_workflow_behavior_values,
    should_filter_behavior_fields,
)
from .langgraph_runner import GraphRegistry

_AGENT_REGISTRY: GraphRegistry[Any] = GraphRegistry()


@dataclass(frozen=True, slots=True)
class AgentRegistryIsolationScope:
    """Task-local isolated registry scope for one controlled C5 cell."""

    registry_identity: str
    registry: GraphRegistry[Any]
    scope_binding: Mapping[str, str]
    on_access: Callable[[Mapping[str, Any]], None] | None = None

    def scope_fingerprint(self) -> dict[str, str]:
        """Return the deterministic isolation key bound to this registry."""
        return {
            **self.scope_binding,
            "registry_identity": self.registry_identity,
        }


_ISOLATED_AGENT_REGISTRY: ContextVar[AgentRegistryIsolationScope | None] = (
    ContextVar("phytomni_isolated_agent_registry", default=None)
)


def current_isolated_agent_registry() -> AgentRegistryIsolationScope | None:
    """Return the active isolated agent registry scope, if any."""
    return _ISOLATED_AGENT_REGISTRY.get()


@contextmanager
def isolated_agent_registry_scope(
    *,
    scope_binding: Mapping[str, str],
    registry_identity: str,
    on_access: Callable[[Mapping[str, Any]], None] | None = None,
) -> Iterator[AgentRegistryIsolationScope]:
    """Bind a task-local private agent registry and release handles on exit."""
    scope = AgentRegistryIsolationScope(
        registry_identity=registry_identity,
        registry=GraphRegistry(),
        scope_binding=MappingProxyType(
            {str(k): str(v) for k, v in scope_binding.items()}
        ),
        on_access=on_access,
    )
    token = _ISOLATED_AGENT_REGISTRY.set(scope)
    try:
        yield scope
    finally:
        released = scope.registry.count()
        scope.registry.clear()
        _ISOLATED_AGENT_REGISTRY.reset(token)
        if scope.on_access is not None:
            scope.on_access(
                {
                    "action": "cleanup",
                    "registry_identity": scope.registry_identity,
                    "released_count": released,
                }
            )


@contextmanager
def suspend_isolated_agent_registry_scope() -> Iterator[None]:
    """Temporarily suspend any outer isolated agent registry scope."""
    token = _ISOLATED_AGENT_REGISTRY.set(None)
    try:
        yield
    finally:
        _ISOLATED_AGENT_REGISTRY.reset(token)


def get_cached_agent[AgentT](
    name: str,
    factory: Callable[[], AgentT],
    fingerprint_values: Mapping[str, Any] | None = None,
    *,
    workflow_profile: WorkflowProfile | str | None = None,
    behavior_only: bool = False,
) -> AgentT:
    """Return a cached agent for an explicit non-secret fingerprint.

    Args:
        name: Agent name identifier.
        factory: Callable that creates a new agent instance.
        fingerprint_values: Optional config values for cache key.
        workflow_profile: Optional workflow profile for behavior-only caching.
        behavior_only: When True, filter ``fingerprint_values`` to
            behavior-affecting workflow fields only.

    Returns:
        AgentT: Cached or newly created agent instance.
    """
    resolved = fingerprint_values
    if should_filter_behavior_fields(
        fingerprint_values,
        workflow_profile=workflow_profile,
        behavior_only=behavior_only,
    ):
        resolved = extract_workflow_behavior_values(
            fingerprint_values,
            workflow_profile=workflow_profile,
        )
    isolated = _ISOLATED_AGENT_REGISTRY.get()
    if isolated is not None:
        scoped_fp: dict[str, Any] = dict(resolved) if resolved else {}
        scoped_fp["__c5_registry_scope__"] = isolated.scope_fingerprint()
        instance: AgentT = isolated.registry.get_or_create(
            name, factory, scoped_fp
        )
        if isolated.on_access is not None:
            isolated.on_access(
                {
                    "action": "get_or_create",
                    "agent_name": name,
                    "registry_identity": isolated.registry_identity,
                    "active_count": isolated.registry.count(),
                }
            )
        return instance
    return _AGENT_REGISTRY.get_or_create(name, factory, resolved)


def clear_agent_registry(name: str | None = None) -> None:
    """Clear cached agents, optionally only one agent name.

    Inside an isolated experiment registry scope, clears only that scope's
    private registry and never alters the shared business registry.

    Args:
        name: Optional agent name to clear (clears all if None).

    Returns:
        None. Matching cached agents are removed from the registry.
    """
    isolated = _ISOLATED_AGENT_REGISTRY.get()
    if isolated is not None:
        isolated.registry.clear(name)
        return
    _AGENT_REGISTRY.clear(name)


def agent_fingerprint_values(
    *,
    behavior_only: bool = False,
    workflow_profile: WorkflowProfile | str | None = None,
    **values: Any,
) -> dict[str, Any]:
    """Build registry fingerprint values from configs and plain values.

    Args:
        behavior_only: When True, strip model/deployment-only fields and
            retain only behavior-affecting workflow fields.
        workflow_profile: Optional workflow profile included in behavior
            fingerprints.
        **values: Keyword config values to include in fingerprint.

    Returns:
        dict[str, Any]: Processed values with BaseModel objects dumped to dict.
    """
    dumped = {key: _dump_value(value) for key, value in values.items()}
    if should_filter_behavior_fields(
        dumped,
        workflow_profile=workflow_profile,
        behavior_only=behavior_only,
    ):
        return extract_workflow_behavior_values(
            dumped,
            workflow_profile=workflow_profile,
        )
    return dumped


def agent_workflow_signature(
    name: str,
    fingerprint_values: Mapping[str, Any] | None = None,
    *,
    workflow_profile: WorkflowProfile | str | None = None,
) -> str:
    """Return a behavior-only workflow signature for ``name``."""
    return compute_workflow_signature(
        name,
        fingerprint_values,
        workflow_profile=workflow_profile,
    )


def _dump_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _dump_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_dump_value(item) for item in value]
    if isinstance(value, tuple):
        return [_dump_value(item) for item in value]
    return value

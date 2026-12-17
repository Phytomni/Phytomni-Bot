# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared registry for reusable agent instances.

Classes: GraphRegistry (via langgraph_runner).
Functions: get_cached_agent, clear_agent_registry, agent_fingerprint_values.
"""

from collections.abc import Callable, Mapping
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
    return _AGENT_REGISTRY.get_or_create(name, factory, resolved)


def clear_agent_registry(name: str | None = None) -> None:
    """Clear cached agents, optionally only one agent name.

    Args:
        name: Optional agent name to clear (clears all if None).

    Returns:
        None. Matching cached agents are removed from the registry.
    """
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

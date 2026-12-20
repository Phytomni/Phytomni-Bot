# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Key builder for cache key generation using function signature inspection.

Classes: CacheIsolationScope, KeyBuilder.
Functions: cache_isolation_scope, current_cache_isolation_scope.
"""

from __future__ import annotations

import hashlib
import inspect
import pickle
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .exceptions import CacheConfigError, SerializationError

PICKLE_PROTOCOL = 5

__all__ = [
    "PICKLE_PROTOCOL",
    "CacheIsolationScope",
    "CacheScopeIdentities",
    "CacheScopePolicies",
    "KeyBuilder",
    "cache_isolation_scope",
    "current_cache_isolation_scope",
]


@dataclass(frozen=True, slots=True)
class CacheScopeIdentities:
    """Domain-separated isolation identities for cache, inflight, and dedup."""

    cache_identity: str
    inflight_identity: str
    dedup_identity: str


@dataclass(frozen=True, slots=True)
class CacheScopePolicies:
    """Policy labels and bypass state bound to a controlled cache scope."""

    cache_policy: str = "isolated_v1"
    inflight_policy: str = "isolated_v1"
    dedup_policy: str = "isolated_v1"
    bypass_cache: bool = False


@dataclass(frozen=True, slots=True)
class CacheIsolationScope:
    """Task-local isolation namespace for result cache, inflight, and dedup."""

    binding: Mapping[str, str]
    identities: CacheScopeIdentities
    policies: CacheScopePolicies = CacheScopePolicies()
    on_resolution: Callable[[Mapping[str, Any]], None] | None = None

    @property
    def cache_identity(self) -> str:
        """Return the result-cache isolation identity."""
        return self.identities.cache_identity

    @property
    def inflight_identity(self) -> str:
        """Return the in-flight coalescing isolation identity."""
        return self.identities.inflight_identity

    @property
    def dedup_identity(self) -> str:
        """Return the deduplication isolation identity."""
        return self.identities.dedup_identity

    @property
    def cache_policy(self) -> str:
        """Return the result-cache isolation policy label."""
        return self.policies.cache_policy

    @property
    def inflight_policy(self) -> str:
        """Return the in-flight coalescing policy label."""
        return self.policies.inflight_policy

    @property
    def dedup_policy(self) -> str:
        """Return the deduplication policy label."""
        return self.policies.dedup_policy

    @property
    def bypass_cache(self) -> bool:
        """Return whether result caching is bypassed for this scope."""
        return self.policies.bypass_cache

    def domain_tag(self, domain: str) -> tuple[str, ...]:
        """Return a domain-separated isolation tuple for key derivation."""
        if domain == "inflight_coalesce":
            identity = self.identities.inflight_identity
            policy = self.policies.inflight_policy
        elif domain == "dedup":
            identity = self.identities.dedup_identity
            policy = self.policies.dedup_policy
        else:
            domain = "result_cache"
            identity = self.identities.cache_identity
            policy = self.policies.cache_policy
        ordered = tuple(
            f"{key}={self.binding[key]}" for key in sorted(self.binding)
        )
        return ("__c5_scope__", domain, *ordered, identity, policy)


_CACHE_ISOLATION_SCOPE: ContextVar[CacheIsolationScope | None] = ContextVar(
    "phytomni_cache_isolation_scope",
    default=None,
)


def current_cache_isolation_scope() -> CacheIsolationScope | None:
    """Return the active task-local cache isolation scope, if any."""
    return _CACHE_ISOLATION_SCOPE.get()


@contextmanager
def cache_isolation_scope(
    scope: CacheIsolationScope | None,
) -> Iterator[CacheIsolationScope | None]:
    """Bind a task-local cache/inflight/dedup isolation scope cleanly."""
    token = _CACHE_ISOLATION_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _CACHE_ISOLATION_SCOPE.reset(token)


class KeyBuilder:
    """Builds deterministic cache keys from function arguments.

    This class inspects a function's signature and generates a SHA256 hash
    based on the specified parameters, allowing selective caching of
    function results based on a subset of arguments.

    Instance Attributes:
        func_id: Fully qualified function name (module.qualname).
        sig: Inspect signature of the wrapped function.
        key_params: List of parameter names to include in cache key.
    """

    PICKLE_PROTOCOL = 5

    def __init__(self, func, key_params=None, exclude_params=None):
        """Initialize the key builder with a function and optional param list.

        Args:
            func: The function to build keys for.
            key_params: List of parameter names to include. If None, all
                parameters are used.
            exclude_params: List of parameter names to exclude from the
                generated key. This is intended for infrastructure values
                such as clients, sessions, checkpointers, and secrets.
        """
        self.func_id = f"{func.__module__}.{func.__qualname__}"
        self.sig = inspect.signature(func)
        all_params = list(self.sig.parameters.keys())
        excluded = self._validate_params(
            exclude_params or [],
            "exclude_params",
            all_params,
        )

        if key_params is None:
            self.key_params = [
                param for param in all_params if param not in excluded
            ]
        else:
            selected = self._validate_params(
                key_params,
                "key_params",
                all_params,
            )
            overlap = sorted(set(selected) & set(excluded))
            if overlap:
                raise CacheConfigError(
                    "Parameters cannot be both included and excluded for "
                    f"{self.func_id}: {overlap}"
                )
            self.key_params = selected

    def _validate_params(self, params, label, all_params):
        """Validate that every configured parameter exists."""
        selected = list(params)
        for param in selected:
            if param not in all_params:
                raise CacheConfigError(
                    f"Parameter '{param}' from {label} does not exist in "
                    f"function {self.func_id}'s signature, "
                    f"available parameters: {all_params}"
                )
        return selected

    def selected_params(self):
        """Return the parameter names included in generated cache keys.

        Returns:
            Tuple of parameter names included in generated cache keys.
        """
        return tuple(self.key_params)

    def _build_domain_key(self, args, kwargs, domain: str) -> str:
        """Build a deterministic SHA256 key for ``domain``."""
        try:
            bound = self.sig.bind(*args, **kwargs)
            bound.apply_defaults()
            selected = tuple(
                (name, bound.arguments[name]) for name in self.key_params
            )
            scope = _CACHE_ISOLATION_SCOPE.get()
            payload: Any = (
                selected
                if scope is None
                else (scope.domain_tag(domain), selected)
            )
            raw = pickle.dumps(payload, protocol=PICKLE_PROTOCOL)
            return hashlib.sha256(raw).hexdigest()
        except (CacheConfigError, SerializationError):
            raise
        except Exception as e:
            raise SerializationError(f"Failed to build cache key: {e}") from e

    def build_key(self, args, kwargs):
        """Build a result-cache key from the given arguments.

        Outside a controlled experiment scope the serialized input and output
        SHA256 digest remain byte-for-byte identical to the baseline format.
        """
        return self._build_domain_key(args, kwargs, "result_cache")

    def build_inflight_key(self, args, kwargs) -> str:
        """Build a singleflight/in-flight coalescing key for the arguments."""
        return self._build_domain_key(args, kwargs, "inflight_coalesce")

    def build_dedup_key(self, args, kwargs) -> str:
        """Build a deduplication identity key for the arguments."""
        return self._build_domain_key(args, kwargs, "dedup")

    def isolation_evidence(self, args, kwargs) -> dict[str, Any]:
        """Return sanitized cache, inflight, and dedup isolation evidence."""
        scope = _CACHE_ISOLATION_SCOPE.get()
        return {
            "cache_key": self.build_key(args, kwargs),
            "inflight_key": self.build_inflight_key(args, kwargs),
            "dedup_key": self.build_dedup_key(args, kwargs),
            "cache_policy": (
                scope.cache_policy if scope is not None else "product_default"
            ),
            "inflight_policy": (
                scope.inflight_policy
                if scope is not None
                else "product_default"
            ),
            "dedup_policy": (
                scope.dedup_policy if scope is not None else "product_default"
            ),
            "cache_identity": (
                scope.cache_identity if scope is not None else None
            ),
            "inflight_identity": (
                scope.inflight_identity if scope is not None else None
            ),
            "dedup_identity": (
                scope.dedup_identity if scope is not None else None
            ),
            "bypass_cache": scope.bypass_cache if scope is not None else False,
        }

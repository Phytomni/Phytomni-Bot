# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Cache runtime: per-function cache orchestration.

Holds CacheRuntime (the sync+async cache dispatch class) and the
_CACHE_MISS sentinel. The public decorator, options, and lifecycle
helpers live in decorator.py and lifecycle.py respectively.
"""

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal

from .exceptions import CacheError
from .key_builder import KeyBuilder, current_cache_isolation_scope
from .lifecycle import (
    _check_and_update_meta,
    _register_storage_close,
    _resolve_db_path,
)
from .lock import LockManager
from .serializer import dumps, loads
from .storage import Storage

__all__ = [
    "CacheRuntime",
    "CacheStats",
]

logger = logging.getLogger(__name__)

_CACHE_MISS = object()

CacheResolution = Literal["direct_hit", "wait_hit", "computed", "bypassed"]


@dataclass(slots=True)
class _CacheResolutionObserver:
    """Per-invocation slot recording how an async cache lookup resolved."""

    state: CacheResolution | None = None


_CACHE_RESOLUTION_OBSERVER: ContextVar[_CacheResolutionObserver | None] = (
    ContextVar("func_cache_resolution_observer", default=None)
)


@contextlib.contextmanager
def observe_cache_resolution() -> Iterator[_CacheResolutionObserver]:
    """Observe how an enclosed ``CacheRuntime.call_async`` call resolves."""
    observer = _CacheResolutionObserver()
    token = _CACHE_RESOLUTION_OBSERVER.set(observer)
    try:
        yield observer
    finally:
        _CACHE_RESOLUTION_OBSERVER.reset(token)


def _record_cache_resolution(
    state: CacheResolution,
    *,
    cache_key: str | None = None,
    inflight_key: str | None = None,
) -> None:
    observer = _CACHE_RESOLUTION_OBSERVER.get()
    if observer is not None:
        observer.state = state
    iso = current_cache_isolation_scope()
    if iso is not None and iso.on_resolution is not None:
        iso.on_resolution(
            {
                "state": state,
                "cache_key": cache_key,
                "inflight_key": inflight_key,
                "cache_identity": iso.cache_identity,
                "inflight_identity": iso.inflight_identity,
                "dedup_identity": iso.dedup_identity,
                "cache_policy": iso.cache_policy,
                "inflight_policy": iso.inflight_policy,
                "dedup_policy": iso.dedup_policy,
                "bypass_cache": iso.bypass_cache,
            }
        )


def _log_warning(message: str) -> None:
    """Log a preformatted warning message."""
    logger.warning(message)


def _suppress_admission_error(
    exc_type: type[BaseException] | None,
    _exc_value: BaseException | None,
    _traceback: TracebackType | None,
) -> bool:
    """Log and suppress ordinary admission callback failures."""
    if exc_type is None or not issubclass(exc_type, Exception):
        return False
    _log_warning(f"Cache admission policy failed: {exc_type.__name__}")
    return True


@dataclass(slots=True)
class _AsyncLockEntry:
    """Reference-counted event-loop-local async lock for one cache key."""

    lock: asyncio.Lock
    refs: int = 0


@dataclass
class CacheStats:
    """Mutable hit/miss counters for a cached function.

    Attributes:
        hits: Number of successful cache reads.
        misses: Number of cache misses that required function execution.
    """

    hits: int = 0
    misses: int = 0


class CacheRuntime:
    """Runtime state and operations for one decorated function.

    Attributes:
        func: Wrapped callable.
        options: Resolved cache options for the callable.
        storage: SQLite-backed cache storage.
        key_builder: Cache-key builder for the wrapped callable.
        lock_manager: Database-backed lock manager.
        stats: Mutable cache hit and miss counters.
    """

    def __init__(self, func: Any, options: Any):
        """Initialize cache storage, key builder, and lock manager."""
        self.func = func
        self.options = options
        db_path = _resolve_db_path(options.db_path)
        self.storage = Storage.get_instance(db_path)
        self.key_builder = KeyBuilder(
            func,
            key_params=options.key_params,
            exclude_params=options.exclude_params,
        )
        self.lock_manager = LockManager(
            self.storage,
            options.lock_timeout,
            options.lock_expire,
        )
        self.stats = CacheStats()
        self._async_locks: dict[tuple[int, str], _AsyncLockEntry] = {}
        _register_storage_close(db_path, self.storage)
        _check_and_update_meta(
            self.storage,
            self.key_builder.func_id,
            self.key_builder.key_params,
            options.compress,
        )

    def call(self, args: tuple[Any, ...], kwargs: dict[str, Any]):
        """Return a cached sync result or execute the wrapped function.

        Args:
            args: Positional arguments passed to the wrapped function.
            kwargs: Keyword arguments passed to the wrapped function.

        Returns:
            Cached or newly computed function result.
        """
        iso = current_cache_isolation_scope()
        if iso is not None and iso.bypass_cache:
            _record_cache_resolution("bypassed")
            return self.func(*args, **kwargs)

        cache_key = self.build_cache_key(args, kwargs)
        if cache_key is None:
            _record_cache_resolution("computed")
            return self.func(*args, **kwargs)

        inflight_key = self._build_inflight_key(args, kwargs) or cache_key
        cached = self.read_cached(cache_key)
        if cached is not _CACHE_MISS:
            self.stats.hits += 1
            _record_cache_resolution(
                "direct_hit",
                cache_key=cache_key,
                inflight_key=inflight_key,
            )
            return cached

        return self.compute_locked(
            cache_key, args, kwargs, lock_key=inflight_key
        )

    async def call_async(self, args: tuple[Any, ...], kwargs: dict[str, Any]):
        """Return a cached async result or execute the wrapped coroutine.

        Args:
            args: Positional arguments passed to the wrapped coroutine.
            kwargs: Keyword arguments passed to the wrapped coroutine.

        Returns:
            Cached or newly computed coroutine result.
        """
        iso = current_cache_isolation_scope()
        if iso is not None and iso.bypass_cache:
            _record_cache_resolution("bypassed")
            return await self.func(*args, **kwargs)

        cache_key = self.build_cache_key(args, kwargs)
        if cache_key is None:
            _record_cache_resolution("computed")
            return await self.func(*args, **kwargs)

        inflight_key = self._build_inflight_key(args, kwargs) or cache_key
        cached = await self.read_cached_async(cache_key)
        if cached is not _CACHE_MISS:
            self.stats.hits += 1
            _record_cache_resolution(
                "direct_hit",
                cache_key=cache_key,
                inflight_key=inflight_key,
            )
            return cached

        return await self.compute_locked_async(
            cache_key, args, kwargs, lock_key=inflight_key
        )

    def build_cache_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]):
        """Build a cache key or return None when caching is unsafe.

        Args:
            args: Positional arguments for the wrapped callable.
            kwargs: Keyword arguments for the wrapped callable.

        Returns:
            Cache key string, or None when key construction fails.
        """
        try:
            return self.key_builder.build_key(args, kwargs)
        except CacheError as exc:
            _log_warning(f"Cache key build failed, falling back: {exc}")
            return None

    def _build_inflight_key(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> str | None:
        """Build an in-flight coalescing key or return None on error."""
        try:
            return self.key_builder.build_inflight_key(args, kwargs)
        except CacheError as exc:
            _log_warning(f"Inflight key build failed, falling back: {exc}")
            return None

    def read_cached(self, cache_key: str):
        """Return cached value or a miss sentinel.

        Args:
            cache_key: Cache key for the wrapped callable invocation.

        Returns:
            Cached value, or the internal cache-miss sentinel.
        """
        try:
            cached = self.storage.get(self.key_builder.func_id, cache_key)
        except CacheError as exc:
            _log_warning(f"Cache read error, falling back: {exc}")
            return _CACHE_MISS
        result = self.deserialize_cached(cache_key, cached)
        if result is not _CACHE_MISS and not self._cache_value_accepted(
            result
        ):
            self._delete_rejected(cache_key)
            return _CACHE_MISS
        return result

    async def read_cached_async(self, cache_key: str):
        """Return cached async value or a miss sentinel.

        Args:
            cache_key: Cache key for the wrapped coroutine invocation.

        Returns:
            Cached value, or the internal cache-miss sentinel.
        """
        try:
            cached = self.storage.get(self.key_builder.func_id, cache_key)
        except CacheError as exc:
            _log_warning(f"Cache read error, falling back: {exc}")
            return _CACHE_MISS
        result = await self.deserialize_cached_async(cache_key, cached)
        if result is not _CACHE_MISS and not self._cache_value_accepted(
            result
        ):
            await self._delete_rejected_async(cache_key)
            return _CACHE_MISS
        return result

    def write_cached(self, cache_key: str, result: Any) -> None:
        """Serialize and store a cache value.

        Args:
            cache_key: Cache key for the stored result.
            result: Function result to serialize and store.

        Returns:
            None. Storage failures are logged and ignored.
        """
        if not self._cache_value_accepted(result):
            return
        try:
            value = dumps(result, self.options.compress)
            self.storage.set(
                self.key_builder.func_id,
                cache_key,
                value,
                self.options.ttl,
            )
        except CacheError as exc:
            _log_warning(f"Cache write failed: {exc}")

    async def write_cached_async(self, cache_key: str, result: Any) -> None:
        """Serialize and store an async cache value.

        Args:
            cache_key: Cache key for the stored result.
            result: Coroutine result to serialize and store.

        Returns:
            None. Storage failures are logged and ignored.
        """
        if not self._cache_value_accepted(result):
            return
        try:
            value = dumps(result, self.options.compress)
            self.storage.set(
                self.key_builder.func_id,
                cache_key,
                value,
                self.options.ttl,
            )
        except CacheError as exc:
            _log_warning(f"Cache write failed: {exc}")

    def _cache_value_accepted(self, result: Any) -> bool:
        """Return whether the configured admission policy accepts a result.

        Args:
            result: Deserialized or newly computed cache result.

        Returns:
            True when no predicate is configured or the predicate accepts.
        """
        predicate = self.options.cache_if
        if predicate is None:
            return True
        accepted = False
        with contextlib.ExitStack() as stack:
            stack.push(_suppress_admission_error)
            decision = predicate(result)
            if inspect.isawaitable(decision):
                if inspect.iscoroutine(decision):
                    decision.close()
                _log_warning("Cache admission policy returned an awaitable")
                return False
            accepted = bool(decision)
        return accepted

    def compute_locked(
        self,
        cache_key: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        lock_key: str | None = None,
    ):
        """Compute a sync cache miss under a database lock.

        Args:
            cache_key: Cache key for the wrapped callable invocation.
            args: Positional arguments for the wrapped callable.
            kwargs: Keyword arguments for the wrapped callable.
            lock_key: Optional distinct in-flight coalescing lock key.

        Returns:
            Cached value produced by another process, or newly computed
            value.
        """
        effective_lock = lock_key or cache_key
        if not self.acquire_lock(effective_lock):
            self.stats.misses += 1
            _record_cache_resolution(
                "computed",
                cache_key=cache_key,
                inflight_key=effective_lock,
            )
            return self.func(*args, **kwargs)
        try:
            return self.compute_after_lock(
                cache_key, args, kwargs, inflight_key=effective_lock
            )
        finally:
            self.release_lock(effective_lock)

    async def compute_locked_async(
        self,
        cache_key: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        lock_key: str | None = None,
    ):
        """Compute an async cache miss under a database lock.

        Args:
            cache_key: Cache key for the wrapped coroutine invocation.
            args: Positional arguments for the wrapped coroutine.
            kwargs: Keyword arguments for the wrapped coroutine.
            lock_key: Optional distinct in-flight coalescing lock key.

        Returns:
            Cached value produced by another process, or newly computed
            value.
        """
        effective_lock = lock_key or cache_key
        isolated = current_cache_isolation_scope() is not None
        loop_key = (id(asyncio.get_running_loop()), effective_lock)
        entry = self._acquire_async_lock_entry(loop_key)
        try:
            async with entry.lock:
                owner = self.lock_manager.owner(
                    f"async:{id(asyncio.current_task())}"
                )
                if not await self.acquire_lock_async(effective_lock, owner):
                    self.stats.misses += 1
                    _record_cache_resolution(
                        "computed",
                        cache_key=cache_key,
                        inflight_key=effective_lock,
                    )
                    return await self.func(*args, **kwargs)
                try:
                    return await self.compute_after_lock_async(
                        cache_key,
                        args,
                        kwargs,
                        inflight_key=effective_lock,
                    )
                finally:
                    await self.release_lock_async(effective_lock, owner)
        finally:
            self._release_async_lock_ref(loop_key, entry, prune=isolated)

    def _acquire_async_lock_entry(
        self, loop_key: tuple[int, str]
    ) -> _AsyncLockEntry:
        """Return and ref-increment the loop-local lock entry synchronously."""
        entry = self._async_locks.get(loop_key)
        if entry is None:
            entry = _AsyncLockEntry(lock=asyncio.Lock(), refs=0)
            self._async_locks[loop_key] = entry
        entry.refs += 1
        return entry

    def _release_async_lock_ref(
        self,
        loop_key: tuple[int, str],
        entry: _AsyncLockEntry,
        *,
        prune: bool,
    ) -> None:
        """Decrement waiter count and prune scoped lock only once idle."""
        entry.refs -= 1
        if entry.refs > 0:
            return
        if prune and self._async_locks.get(loop_key) is entry:
            self._async_locks.pop(loop_key, None)

    def async_lock_for_key(self, cache_key: str) -> asyncio.Lock:
        """Return the event-loop-local lock for one async cache key.

        Args:
            cache_key: Cache key requiring in-process async
                synchronization.

        Returns:
            Event-loop-local lock for the cache key.
        """
        loop_key = (id(asyncio.get_running_loop()), cache_key)
        entry = self._async_locks.get(loop_key)
        if entry is None:
            entry = _AsyncLockEntry(lock=asyncio.Lock(), refs=0)
            self._async_locks[loop_key] = entry
        return entry.lock

    def compute_after_lock(
        self,
        cache_key: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        inflight_key: str | None = None,
    ):
        """Double-check cache after lock, then compute and store.

        Args:
            cache_key: Cache key for the wrapped callable invocation.
            args: Positional arguments for the wrapped callable.
            kwargs: Keyword arguments for the wrapped callable.
            inflight_key: Optional distinct in-flight lock key for telemetry.

        Returns:
            Cached value after lock acquisition, or newly computed value.
        """
        effective_inflight = inflight_key or cache_key
        cached = self.read_cached(cache_key)
        if cached is not _CACHE_MISS:
            self.stats.hits += 1
            _record_cache_resolution(
                "wait_hit",
                cache_key=cache_key,
                inflight_key=effective_inflight,
            )
            return cached

        self.stats.misses += 1
        _record_cache_resolution(
            "computed",
            cache_key=cache_key,
            inflight_key=effective_inflight,
        )
        result = self.func(*args, **kwargs)
        self.write_cached(cache_key, result)
        return result

    async def compute_after_lock_async(
        self,
        cache_key: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        inflight_key: str | None = None,
    ):
        """Double-check async cache after lock, then compute and store.

        Args:
            cache_key: Cache key for the wrapped coroutine invocation.
            args: Positional arguments for the wrapped coroutine.
            kwargs: Keyword arguments for the wrapped coroutine.
            inflight_key: Optional distinct in-flight lock key for telemetry.

        Returns:
            Cached value after lock acquisition, or newly computed value.
        """
        effective_inflight = inflight_key or cache_key
        cached = await self.read_cached_async(cache_key)
        if cached is not _CACHE_MISS:
            self.stats.hits += 1
            _record_cache_resolution(
                "wait_hit",
                cache_key=cache_key,
                inflight_key=effective_inflight,
            )
            return cached

        self.stats.misses += 1
        _record_cache_resolution(
            "computed",
            cache_key=cache_key,
            inflight_key=effective_inflight,
        )
        result = await self.func(*args, **kwargs)
        await self.write_cached_async(cache_key, result)
        return result

    def acquire_lock(self, cache_key: str) -> bool:
        """Acquire a sync lock, returning False on cache lock failures.

        Args:
            cache_key: Cache key to lock.

        Returns:
            True when the cache lock is acquired, otherwise False.
        """
        try:
            self.lock_manager.acquire(self.key_builder.func_id, cache_key)
            return True
        except CacheError as exc:
            _log_warning(f"Failed to acquire lock, falling back: {exc}")
            return False

    async def acquire_lock_async(self, cache_key: str, owner: str) -> bool:
        """Acquire an async lock, returning False on lock failures.

        Args:
            cache_key: Cache key to lock.
            owner: Explicit lock owner shared with release.

        Returns:
            True when the cache lock is acquired, otherwise False.
        """
        try:
            self.lock_manager.acquire(
                self.key_builder.func_id, cache_key, owner
            )
            return True
        except CacheError as exc:
            _log_warning(f"Failed to acquire lock, falling back: {exc}")
            return False

    def release_lock(self, cache_key: str) -> None:
        """Release a sync lock, ignoring cleanup failures.

        Args:
            cache_key: Cache key whose lock should be released.

        Returns:
            None. Cleanup failures are logged and ignored.
        """
        try:
            self.lock_manager.release(self.key_builder.func_id, cache_key)
        except CacheError as exc:
            _log_warning(f"Failed to release lock, ignoring: {exc}")

    async def release_lock_async(self, cache_key: str, owner: str) -> None:
        """Release an async lock, ignoring cleanup failures.

        Args:
            cache_key: Cache key whose lock should be released.
            owner: Explicit lock owner used during acquisition.

        Returns:
            None. Cleanup failures are logged and ignored.
        """
        try:
            self.lock_manager.release(
                self.key_builder.func_id, cache_key, owner
            )
        except CacheError as exc:
            _log_warning(f"Failed to release lock, ignoring: {exc}")

    def deserialize_cached(self, cache_key: str, cached: Any):
        """Deserialize cached bytes or remove a corrupted entry.

        Args:
            cache_key: Cache key associated with the cached bytes.
            cached: Raw cached bytes, or None for a cache miss.

        Returns:
            Deserialized value, or the internal cache-miss sentinel.
        """
        if cached is None:
            return _CACHE_MISS
        try:
            return loads(cached, self.options.compress)
        except CacheError:
            self._log_corrupted_entry(cache_key)
            self._delete_corrupted(cache_key)
            return _CACHE_MISS

    async def deserialize_cached_async(self, cache_key: str, cached: Any):
        """Deserialize async cached bytes or remove a corrupted entry.

        Args:
            cache_key: Cache key associated with the cached bytes.
            cached: Raw cached bytes, or None for a cache miss.

        Returns:
            Deserialized value, or the internal cache-miss sentinel.
        """
        if cached is None:
            return _CACHE_MISS
        try:
            return loads(cached, self.options.compress)
        except CacheError:
            self._log_corrupted_entry(cache_key)
            await self._delete_corrupted_async(cache_key)
            return _CACHE_MISS

    def _delete_corrupted(self, cache_key: str) -> None:
        """Delete one corrupted cache entry, ignoring storage failures."""
        with contextlib.suppress(CacheError):
            self.storage.delete_entry(self.key_builder.func_id, cache_key)

    async def _delete_corrupted_async(self, cache_key: str) -> None:
        """Delete one corrupted cache entry, ignoring storage failures."""
        with contextlib.suppress(CacheError):
            self.storage.delete_entry(self.key_builder.func_id, cache_key)

    def _delete_rejected(self, cache_key: str) -> None:
        """Delete one value rejected by the result admission policy."""
        try:
            self.storage.delete_entry(self.key_builder.func_id, cache_key)
        except CacheError as exc:
            _log_warning(
                "Cache rejected entry cleanup failed: " f"{type(exc).__name__}"
            )

    async def _delete_rejected_async(self, cache_key: str) -> None:
        """Delete one async value rejected by the admission policy."""
        try:
            self.storage.delete_entry(self.key_builder.func_id, cache_key)
        except CacheError as exc:
            _log_warning(
                "Cache rejected entry cleanup failed: " f"{type(exc).__name__}"
            )

    def _log_corrupted_entry(self, cache_key: str) -> None:
        """Log a corrupted cache entry warning."""
        _log_warning(
            "Cache deserialization failed, removing corrupted entry: "
            f"{self.key_builder.func_id}:{cache_key}",
        )

    def cache_clear(self) -> None:
        """Clear all cache entries and locks for the decorated function."""
        try:
            self.storage.delete_func(self.key_builder.func_id)
            self.storage.cleanup_func_locks(self.key_builder.func_id)
        except CacheError as exc:
            _log_warning(f"Failed to clear cache: {exc}")

    def cache_info(self) -> dict[str, int]:
        """Return cache statistics for the decorated function.

        Returns:
            Dictionary with hit count, miss count, and current entry count.
        """
        try:
            count = self.storage.count(self.key_builder.func_id)
        except CacheError:
            count = -1
        return {
            "hits": self.stats.hits,
            "misses": self.stats.misses,
            "count": count,
        }

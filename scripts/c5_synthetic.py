# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stdlib-only B1 synthetic isolation scope for C5 offline verification.

Establishes pre-import environment and path isolation across all six runtime
stores (tasks DB, call ledger, checkpointer, func_cache, disabled user memory,
and scratch), rejects pre-existing databases or network mounts, injects an
independent runtime for doubles, and deterministically closes pools and graph
resources on normal exit, exceptions, async cancellation, or init failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Final, NoReturn

__all__ = [
    "FORBIDDEN_FS_TYPES",
    "IsolatedRuntime",
    "SyntheticIsolationError",
    "SyntheticScope",
    "detect_mount_fstype",
    "synthetic_scope",
]


def _tokens(text: str) -> frozenset[str]:
    """Split whitespace-delimited tokens into a frozenset."""
    return frozenset(text.split())


REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
FORBIDDEN_FS_TYPES: Final[frozenset[str]] = _tokens(
    "9p afs ceph cifs davfs fuse.ceph fuse.gcsfuse fuse.glusterfs "
    "fuse.obsfs fuse.rclone fuse.s3fs fuse.sshfs glusterfs lustre "
    "ncpfs nfs nfs4 obsfs smb smb3 smbfs sshfs"
)
_NET_PREFIXES: Final[tuple[str, ...]] = (
    "nfs",
    "smb",
    "cifs",
    "obsfs",
    "fuse.obsfs",
    "fuse.sshfs",
)
_DB_SUFFIXES: Final[frozenset[str]] = frozenset({".db", ".sqlite", ".sqlite3"})
_DEFAULT_SAFE_PATH: Final[str] = "/usr/local/bin:/usr/bin:/bin"
_PRESERVE_ENV_KEYS: Final[frozenset[str]] = _tokens(
    "PATH PYTHONPATH LANG TZ VIRTUAL_ENV"
)
_HOOK_ERRORS: Final[tuple[type[Exception], ...]] = (
    OSError,
    AttributeError,
    LookupError,
    RuntimeError,
    TypeError,
    ValueError,
)
_OUTBOUND_POOLS: Final[tuple[str, ...]] = (
    "LLM",
    "CSS_SEARCH",
    "CSS_RERANK",
    "NL2SQL",
    "ANALYSIS_CONTROL",
    "ANALYSIS_STATUS",
    "IAM",
    "BI",
    "OBS",
    "RELAY_CONTROL",
    "INTEROP",
)
_PLACEHOLDER_ENV: Final[dict[str, str]] = {
    "ORT_DISABLE_TELEMETRY": "1",
    "DOMAIN_NAME": "c5-synth-domain",
    "USER_NAME": "c5-synth-user",
    "USER_PASSWORD": "c5-synth-password",
    "CSS_PASSWORD": "c5-synth-css-password",
    "ACCESS_KEY_ID": "c5-synth-access-key",
    "SECRET_ACCESS_KEY": "c5-synth-secret-key",
    "BASE_URL": "https://example.invalid/llm",
    "MODEL_ID": "c5-synth-model",
    "API_KEY": "c5-synth-api-key",
    "CODER_URL": "https://example.invalid/coder",
    "CODER_MODEL": "c5-synth-coder-model",
    "CODER_API_KEY": "c5-synth-coder-key",
    "EMBED_URL": "https://example.invalid/embed",
    "EMBED_MODEL": "c5-synth-embed-model",
    "EMBED_API_KEY": "c5-synth-embed-key",
    **{f"OUTBOUND_{pool}_CONCURRENCY": "0" for pool in _OUTBOUND_POOLS},
    "OUTBOUND_POOL_WAIT_WARN_SECONDS": "1",
    "GAUSS_DSN": "postgresql://u:p@db.invalid:8000/c5?sslmode=require",
    "CSS_URL": "http://example.invalid/css",
    "CSS_USERNAME": "c5-synth-css-user",
    "CSS_GENERAL_KB_ID": "c5-synth-kb-general",
    "WORKSPACE_ID": "c5-synth-workspace",
    "SUBJECT_ID": "c5-synth-subject",
    "CSS_DATA_KB_ID": "c5-synth-kb-data",
    "CSS_TOOL_KB_ID": "c5-synth-kb-tool",
    "CSS_PROTOCOL_KB_ID": "c5-synth-kb-protocol",
    "DATABASE_URL": "https://example.invalid/database",
    "ANALYSIS_URL": "https://example.invalid/analysis",
    "TOKEN_URL": "https://example.invalid/iam/v3/auth/tokens",
    "OBS_SERVER": "https://example.invalid/obs",
    "BUCKET_NAME": "c5-isolated-bucket",
    "APP_ID": (
        '{"small":"00000000-0000-0000-0000-000000000001",'
        '"medium":"00000000-0000-0000-0000-000000000002",'
        '"large":"00000000-0000-0000-0000-000000000003"}'
    ),
}
_BOT_MODULES: Final[dict[str, str]] = {
    "cfg": "mcp_server_phytomni.config.defaults",
    "tasks": "mcp_server_phytomni.runtime.task_manager",
    "ckpt": "mcp_server_phytomni.runtime.checkpoint_backend",
    "cache": "mcp_server_phytomni.func_cache.lifecycle",
    "mem": "mcp_server_phytomni.runtime.memory",
    "ledger": "mcp_server_phytomni.runtime.call_ledger",
    "scratch": "mcp_server_phytomni.storage.scratch",
    "policy": "mcp_server_phytomni.storage.path_policy",
    "graphs": "mcp_server_phytomni.graphs",
    "runner": "mcp_server_phytomni.runtime.langgraph_runner",
}

type MountChecker = Callable[[Path], str]
type EnterHook = Callable[[SyntheticScope], None]


class SyntheticIsolationError(RuntimeError):
    """Sanitized isolation error carrying only a stable code and field path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _fail(code: str, path: str) -> NoReturn:
    """Raise a sanitized ``SyntheticIsolationError`` with cause suppressed."""
    raise SyntheticIsolationError(code, path) from None


def _reject_symlinks(target: Path, err_path: str) -> None:
    """Reject symlinks anywhere along ``target`` or its normalized path."""
    for candidate in (target, Path(os.path.abspath(target))):
        for node in (candidate, *candidate.parents):
            if node.is_symlink():
                _fail("symlink_forbidden", err_path)


def detect_mount_fstype(target: Path) -> str:
    """Return the Linux mount filesystem type for ``target`` if detectable."""
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    probe_str = os.path.abspath(probe)
    mounts_file = Path("/proc/mounts")
    if not mounts_file.is_file():
        return ""
    try:
        lines = mounts_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    matches: list[tuple[int, str]] = []
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        mnt = fields[1].replace("\\040", " ")
        prefix = "/" if mnt == "/" else mnt.rstrip("/") + "/"
        if probe_str == mnt or probe_str.startswith(prefix):
            matches.append((len(mnt), fields[2].lower()))
    return max(matches, default=(0, ""))[1]


def _check_existing_contents(root: Path) -> None:
    """Reject pre-existing databases or symlinks inside an existing root."""
    if not root.exists():
        return
    if not root.is_dir():
        _fail("unsafe_root_path", "root")
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        cur_path = Path(current)
        for name in dirnames:
            if (cur_path / name).is_symlink():
                _fail("symlink_forbidden", "root")
        for name in filenames:
            item = cur_path / name
            if item.is_symlink():
                _fail("symlink_forbidden", "root")
            if item.suffix.lower() in _DB_SUFFIXES:
                _fail("existing_db_forbidden", "root")


def _is_unsafe_root(candidate: Path) -> bool:
    """Return True if ``candidate`` hits /, home, repo, /obs, or ancestors."""
    repo_dir = Path(os.path.abspath(REPO_ROOT))
    if candidate == Path(candidate.anchor) or repo_dir.is_relative_to(
        candidate
    ):
        return True
    blocked_trees: list[Path] = [repo_dir, Path("/obs")]
    try:
        user_home = Path(os.path.abspath(Path.home()))
    except RuntimeError:
        user_home = None
    if user_home is not None:
        if candidate == user_home:
            return True
        blocked_trees.extend(
            (user_home / ".cache" / "phytomni", user_home / ".phytomni")
        )
    return any(candidate.is_relative_to(tree) for tree in blocked_trees)


def _validate_synthetic_root(
    root: Path, mount_checker: MountChecker | None
) -> Path:
    """Validate that ``root`` is a safe, fresh, local non-symlink root."""
    if mount_checker is not None and not callable(mount_checker):
        _fail("invalid_mount_checker", "mount_checker")
    if not isinstance(root, Path) or not root.is_absolute():
        _fail("unsafe_root_path", "root")
    _reject_symlinks(root, "root")
    normalized = Path(os.path.abspath(root))
    if _is_unsafe_root(normalized):
        _fail("unsafe_root_path", "root")
    try:
        raw_fstype = (
            mount_checker(normalized)
            if mount_checker is not None
            else detect_mount_fstype(normalized)
        )
        fstype = str(raw_fstype).strip().lower()
    except SyntheticIsolationError:
        raise
    except _HOOK_ERRORS:
        _fail("mount_check_failed", "root")
    if fstype and (
        fstype in FORBIDDEN_FS_TYPES or fstype.startswith(_NET_PREFIXES)
    ):
        _fail("network_fs_forbidden", "root")
    _check_existing_contents(normalized)
    return normalized


@dataclass(frozen=True, slots=True)
class IsolatedRuntime:
    """Independent Bot runtime handles verified inside ``synthetic_scope``."""

    root: Path
    resolved_paths: Mapping[str, Path]
    memory_accessor: Any
    scratch_target: Any
    graph_registry: Any
    subgraph_registry: Any
    checkpointer_factory: Callable[[], Any]


@dataclass(slots=True)
class _ScopeState:
    """Mutable lifecycle state tracked inside ``SyntheticScope``."""

    root: Path | None = None
    saved_env: dict[str, str] | None = None
    saved_bytecode: bool = False
    resources: list[Any] = field(default_factory=list)
    exit_stack: contextlib.ExitStack | None = None
    runtime: IsolatedRuntime | None = None
    active: bool = False


async def _await_object(obj: Any) -> None:
    """Await one arbitrary awaitable inside ``asyncio.run``."""
    await obj


def _resolve_closer(item: Any) -> Callable[[], Any] | None:
    """Find top-level or nested ``.conn`` close/aclose hook for ``item``."""
    for target in (item, getattr(item, "conn", None)):
        if target is None:
            continue
        for attr in ("aclose", "close"):
            fn = getattr(target, attr, None)
            if callable(fn):
                return fn
    return item if callable(item) else None


def _close_raw_sqlite_conn(item: Any) -> None:
    """Synchronously close a wrapped SQLite connection when loop is busy."""
    conn_holder = getattr(item, "conn", None)
    for raw_conn in (
        getattr(item, "_connection", None),
        getattr(conn_holder, "_connection", None),
        getattr(conn_holder, "_conn", None),
    ):
        raw_close = getattr(raw_conn, "close", None)
        if callable(raw_close):
            with contextlib.suppress(Exception):
                raw_close()
            return


def _close_sync_item(item: Any) -> None:
    """Close one resource synchronously, awaiting if needed without a loop."""
    closer = _resolve_closer(item)
    if closer is None:
        return
    result = closer()
    if inspect.isawaitable(result):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(_await_object(result))
            return
        if inspect.iscoroutine(result):
            result.close()
        _close_raw_sqlite_conn(item)


async def _close_async_item(item: Any) -> None:
    """Close one sync or async resource cleanly inside a running event loop."""
    closer = _resolve_closer(item)
    if closer is None:
        return
    result = closer()
    if inspect.isawaitable(result):
        await result


def _reset_bot_singletons(root: Path) -> None:
    """Release cached Bot storage connections, agents, and settings caches."""
    if "mcp_server_phytomni.func_cache.storage" in sys.modules:
        storage_cls = sys.modules[
            "mcp_server_phytomni.func_cache.storage"
        ].Storage
        storage_cls.close_all()
        lock = getattr(storage_cls, "_instances_lock", None)
        instances = getattr(storage_cls, "_instances", None)
        if lock is not None and isinstance(instances, dict):
            with lock:
                for key in [
                    k for k in list(instances) if Path(k).is_relative_to(root)
                ]:
                    instances.pop(key, None)
    if "mcp_server_phytomni.runtime.agent_registry" in sys.modules:
        sys.modules[
            "mcp_server_phytomni.runtime.agent_registry"
        ].clear_agent_registry()
    if "mcp_server_phytomni.runtime.memory.accessor" in sys.modules:
        acc_mod = sys.modules["mcp_server_phytomni.runtime.memory.accessor"]
        builder = getattr(acc_mod, "_build_default_memory_accessor", None)
        if builder is not None:
            builder.cache_clear()
    if "mcp_server_phytomni.config.settings" in sys.modules:
        sys.modules[
            "mcp_server_phytomni.config.settings"
        ].get_sensitive_config.cache_clear()


async def _close_outbound_if_active() -> None:
    """Close the global outbound runtime when initialized in this process."""
    mod_name = "mcp_server_phytomni.runtime.outbound.lifecycle"
    if mod_name not in sys.modules:
        return
    mod = sys.modules[mod_name]
    state = getattr(mod, "_RUNTIME_STATE", None)
    if isinstance(state, dict) and state.get("runtime") is not None:
        await mod.aclose_outbound_runtime()


def _import_bot_modules() -> dict[str, ModuleType]:
    """Import all required Bot runtime modules post-isolation."""
    return {
        alias: importlib.import_module(name)
        for alias, name in _BOT_MODULES.items()
    }


class SyntheticScope:
    """Sync/async context manager enforcing B1 pre-import sandbox isolation."""

    def __init__(
        self,
        root: Path,
        *,
        mount_checker: MountChecker | None = None,
        on_enter: EnterHook | None = None,
    ) -> None:
        self._raw_root = root
        self._mount_checker = mount_checker
        self._on_enter = on_enter
        self._state = _ScopeState()

    @property
    def root(self) -> Path:
        """Return the validated isolated root directory."""
        if self._state.root is None:
            _fail("scope_not_entered", "scope")
        return self._state.root

    def register_resource(self, resource: Any) -> Any:
        """Register a sync or async pool/checkpointer/handle for teardown."""
        self._state.resources.append(resource)
        return resource

    def assert_isolated_path(self, candidate: Path | str) -> Path:
        """Assert ``candidate`` is a non-symlink path strictly under root."""
        path = Path(candidate)
        if not path.is_absolute():
            _fail("path_outside_root", "path")
        _reject_symlinks(path, "path")
        normalized = Path(os.path.abspath(path))
        if not normalized.is_relative_to(self.root):
            _fail("path_outside_root", "path")
        return normalized

    def _apply_env(self, root: Path) -> None:
        """Create isolated dirs and rebuild ``os.environ`` from whitelist."""
        for rel in (
            "runtime",
            "cache",
            "cache/xdg",
            "memory",
            "scratch/tmp",
            "scratch/downloads",
            "home",
        ):
            (root / rel).mkdir(parents=True, exist_ok=True)
        preserved = {
            key: val
            for key, val in os.environ.items()
            if key in _PRESERVE_ENV_KEYS or key.startswith("LC_")
        }
        preserved.setdefault("PATH", _DEFAULT_SAFE_PATH)
        os.environ.clear()
        os.environ.update(preserved)
        tasks_db = str(root / "runtime" / "server_tasks.db")
        cache_db = str(root / "cache" / "func_cache.sqlite")
        memory_db = str(root / "memory" / "memory.sqlite")
        keys_db = str(root / "runtime" / "api_keys.sqlite")
        relay_db = str(root / "runtime" / "relay_audit.sqlite")
        tmp_dir = str(root / "scratch" / "tmp")
        dl_dir = str(root / "scratch" / "downloads")
        os.environ.update(
            {
                **_PLACEHOLDER_ENV,
                "PHYTOMNI_TESTING": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PHYTOMNI_TASKS_DB": tasks_db,
                "API_TASKS_DB_PATH": tasks_db,
                "PHYTOMNI_CACHE_DB": cache_db,
                "MEMORY_ENABLED": "0",
                "PHYTOMNI_MEMORY_ENABLED": "0",
                "MEMORY_DB_PATH": memory_db,
                "PHYTOMNI_MEMORY_DB_PATH": memory_db,
                "API_KEYS_DB_PATH": keys_db,
                "PHYTOMNI_API_KEYS_DB": keys_db,
                "RELAY_AUDIT_DB_PATH": relay_db,
                "PHYTOMNI_RELAY_AUDIT_DB_PATH": relay_db,
                "TEMP_DIR": tmp_dir,
                "DOWNLOAD_PATH": dl_dir,
                "DEEPGENOME_OUT": dl_dir,
                "TMPDIR": tmp_dir,
                "TEMP": tmp_dir,
                "TMP": tmp_dir,
                "HOME": str(root / "home"),
                "XDG_CACHE_HOME": str(root / "cache" / "xdg"),
            }
        )
        sys.dont_write_bytecode = True
        for entry in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
            if entry not in sys.path:
                sys.path.insert(0, entry)

    def _enter_prepare(self) -> SyntheticScope:
        """Validate root, snapshot env, apply sandbox env, run enter hook."""
        root = _validate_synthetic_root(self._raw_root, self._mount_checker)
        self._state = _ScopeState(
            root=root,
            saved_env=dict(os.environ),
            saved_bytecode=sys.dont_write_bytecode,
            exit_stack=contextlib.ExitStack(),
            active=True,
        )
        self._apply_env(root)
        if self._on_enter is not None:
            self._on_enter(self)
        return self

    def bootstrap_runtime(self) -> IsolatedRuntime:
        """Import Bot modules post-isolation and verify all six paths."""
        if not self._state.active or self._state.exit_stack is None:
            _fail("scope_not_entered", "scope")
        root = self.root
        mods = _import_bot_modules()
        _reset_bot_singletons(root)
        disabled_memory = mods["mem"].MemoryAccessor(enabled=False)
        self._state.exit_stack.enter_context(
            mods["mem"].memory_accessor_context(disabled_memory)
        )
        api_cfg = mods["cfg"].ApiConfig()
        srv_cfg = mods["cfg"].ServerConfig()
        if (
            api_cfg.MEMORY_ENABLED
            or mods["mem"].current_memory_accessor().enabled
        ):
            _fail("memory_not_disabled", "memory")

        scratch_target = mods["scratch"].ScratchTarget(
            bucket_name=srv_cfg.BUCKET_NAME,
            local_fallback=Path(srv_cfg.TEMP_DIR),
            obsfs_mount_root=root / "scratch" / ".disabled-obsfs",
        )
        probe_scratch = Path(
            mods["scratch"].resolve_scratch_dir(
                "tmp",
                mods["policy"].RunIdentity.create(user_id="c5-synth"),
                "probe",
                scratch_target,
            )
        )
        resolved = {
            "tasks_db": self.assert_isolated_path(
                mods["tasks"].resolve_tasks_db_path()
            ),
            "call_ledger": self.assert_isolated_path(
                mods["ledger"].resolve_tasks_db_path()
            ),
            "checkpointer": self.assert_isolated_path(
                mods["ckpt"].resolve_checkpoints_db_path()
            ),
            "func_cache": self.assert_isolated_path(
                mods["cache"].default_cache_db_path()
            ),
            "memory": self.assert_isolated_path(api_cfg.MEMORY_DB_PATH),
            "scratch": self.assert_isolated_path(probe_scratch),
        }

        def _make_checkpointer() -> Any:
            saver = mods["ckpt"].build_default_checkpointer(
                str(resolved["checkpointer"])
            )
            return self.register_resource(saver)

        runtime = IsolatedRuntime(
            root=root,
            resolved_paths=resolved,
            memory_accessor=disabled_memory,
            scratch_target=scratch_target,
            graph_registry=mods["runner"].GraphRegistry(),
            subgraph_registry=mods["graphs"].SubgraphRegistry(),
            checkpointer_factory=_make_checkpointer,
        )
        self._state.runtime = runtime
        return runtime

    def _restore_process_state(self) -> None:
        """Restore env snapshot, bytecode setting, and context exit stack."""
        if self._state.exit_stack is not None:
            with contextlib.suppress(Exception):
                self._state.exit_stack.close()
            self._state.exit_stack = None
        if self._state.saved_env is not None:
            os.environ.clear()
            os.environ.update(self._state.saved_env)
            self._state.saved_env = None
        sys.dont_write_bytecode = self._state.saved_bytecode
        self._state.runtime = None
        self._state.active = False

    def _teardown_sync(self) -> None:
        """Synchronously close registered resources, singletons, and env."""
        try:
            for item in reversed(self._state.resources):
                with contextlib.suppress(Exception):
                    _close_sync_item(item)
            self._state.resources.clear()
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                with contextlib.suppress(Exception):
                    asyncio.run(_close_outbound_if_active())
            if self._state.root is not None:
                _reset_bot_singletons(self._state.root)
        finally:
            self._restore_process_state()

    async def _teardown_async(self) -> None:
        """Asynchronously close registered pools, outbound runtime, and env."""
        try:
            for item in reversed(self._state.resources):
                with contextlib.suppress(Exception):
                    await asyncio.shield(_close_async_item(item))
            self._state.resources.clear()
            with contextlib.suppress(Exception):
                await asyncio.shield(_close_outbound_if_active())
            if self._state.root is not None:
                _reset_bot_singletons(self._state.root)
        finally:
            self._restore_process_state()

    def __enter__(self) -> SyntheticScope:
        """Enter the synthetic isolation scope synchronously."""
        try:
            return self._enter_prepare()
        except BaseException:
            self._teardown_sync()
            raise

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        """Exit the synthetic isolation scope and release all resources."""
        self._teardown_sync()

    async def __aenter__(self) -> SyntheticScope:
        """Enter the synthetic isolation scope asynchronously."""
        try:
            return self._enter_prepare()
        except BaseException:
            await self._teardown_async()
            raise

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        """Exit asynchronously, closing pools even under cancellation."""
        await self._teardown_async()


def synthetic_scope(
    root: Path,
    *,
    mount_checker: MountChecker | None = None,
    on_enter: EnterHook | None = None,
) -> SyntheticScope:
    """Create a B1 pre-import synthetic isolation context manager for ``root``.

    Args:
        root: Absolute local non-symlink directory free of existing databases.
        mount_checker: Optional hook returning filesystem type for ``root``.
        on_enter: Optional callback invoked after pre-import env setup.

    Returns:
        A ``SyntheticScope`` supporting both ``with`` and ``async with``.
    """
    return SyntheticScope(root, mount_checker=mount_checker, on_enter=on_enter)

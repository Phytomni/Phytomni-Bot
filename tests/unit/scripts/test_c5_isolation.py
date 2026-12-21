# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Subprocess and lifecycle isolation tests for ``scripts/c5_synthetic.py``."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts.c5_synthetic import SyntheticIsolationError, synthetic_scope

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"


def _stripped_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal ``env -i`` subprocess environment."""
    env = {
        "PATH": os.environ.get("PATH", _SAFE_PATH),
        "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra:
        env.update(extra)
    return env


def _run_probe(
    code: str,
    *,
    env: dict[str, str] | None = None,
    cwd: Path = _REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    """Execute a fresh isolated Python subprocess with ``-B``."""
    return subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code)],
        cwd=str(cwd),
        env=env if env is not None else _stripped_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _assert_iso_err(
    exc_info: pytest.ExceptionInfo[SyntheticIsolationError],
    code: str,
    path: str,
) -> None:
    """Assert exact sanitized ``(code, path)`` on SyntheticIsolationError."""
    err = exc_info.value
    assert (err.code, err.path) == (code, path)
    assert err.__cause__ is None


def test_c5_synthetic_top_level_import_is_stdlib_only(tmp_path: Path) -> None:
    """Importing ``scripts.c5_synthetic`` must not import Bot or pydantic."""
    code = """
    import json, sys
    import scripts.c5_synthetic as mod
    print(json.dumps({
        "bot_loaded": "mcp_server_phytomni" in sys.modules,
        "pydantic_loaded": "pydantic" in sys.modules,
        "has_scope": hasattr(mod, "synthetic_scope"),
    }))
    """
    proc = _run_probe(code, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "bot_loaded": False,
        "pydantic_loaded": False,
        "has_scope": True,
    }


def test_synthetic_scope_resolves_six_paths_strips_env_and_closes(
    tmp_path: Path,
) -> None:
    """All 6 resolved paths stay in root, unsafe env stripped, saver closed."""
    iso_root = tmp_path / "iso-six"
    hostile_env = _stripped_env(
        {
            "PHYTOMNI_ALLOW_NETWORK": "1",
            "RELAY_MODE": "1",
            "CSS_RERANK_URL": "https://prod.invalid/rerank",
            "HTTP_PROXY": "http://proxy.invalid:8080",
            "HTTPS_PROXY": "http://proxy.invalid:8080",
            "ALL_PROXY": "socks5://proxy.invalid:1080",
            "OPENAI_API_KEY": "sk-live-secret-canary",
            "AccessKeyID": "ak-secret-canary",
            "SecretAccessKey": "sk-secret-canary",
            "CITATION_DB_PATH": str(tmp_path / "prod_citations.sqlite"),
            "INTEROP_GATEWAY_TOKEN": "interop-secret-canary",
            "PHYTOMNI_MEMORY_ENABLED": "1",
            "API_TASKS_DB_PATH": str(tmp_path / "prod_tasks.db"),
            "PHYTOMNI_CACHE_DB": str(tmp_path / "prod_cache.sqlite"),
            "DEPLOYMENT_MANIFEST_PATH": str(tmp_path / "prod_manifest.json"),
            "TEMP_DIR": str(tmp_path / "prod_tmp"),
        }
    )
    code = f"""
    import asyncio, json, os, sqlite3, sys
    from pathlib import Path
    from scripts.c5_synthetic import synthetic_scope

    root = Path({str(iso_root)!r})
    assert "mcp_server_phytomni" not in sys.modules
    leaked = []
    blocked_keys = (
        "PHYTOMNI_ALLOW_NETWORK", "RELAY_MODE", "CSS_RERANK_URL",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENAI_API_KEY",
        "AccessKeyID", "SecretAccessKey", "CITATION_DB_PATH",
        "INTEROP_GATEWAY_TOKEN", "DEPLOYMENT_MANIFEST_PATH",
    )

    async def _run():
        saver_ref = None
        summary = {{}}
        async with synthetic_scope(root) as scope:
            for k in blocked_keys:
                if k in os.environ:
                    leaked.append(k)
            assert os.environ["PHYTOMNI_TESTING"] == "1"
            assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
            runtime = scope.bootstrap_runtime()
            resolved = runtime.resolved_paths
            assert all(p.is_relative_to(root) for p in resolved.values())
            assert set(resolved) == {{
                "tasks_db", "call_ledger", "checkpointer",
                "func_cache", "memory", "scratch",
            }}
            assert runtime.memory_accessor.enabled is False
            assert runtime.memory_accessor.retrieve(user_id="sentinel-u") == []
            saver_ref = runtime.checkpointer_factory()
            saver_ref.conn._connection.execute("SELECT 1").fetchone()
            from mcp_server_phytomni.func_cache.storage import Storage
            storage = Storage.get_instance(str(resolved["func_cache"]))
            storage.set("probe", "k1", b"v1")
            assert storage.get("probe", "k1") == b"v1"
            summary = {{k: str(v) for k, v in resolved.items()}}
        return saver_ref, summary

    saver_ref, summary = asyncio.run(_run())
    saver_closed = False
    try:
        saver_ref.conn._connection.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        saver_closed = True
    from mcp_server_phytomni.func_cache.storage import Storage
    print(json.dumps({{
        "resolved": summary,
        "leaked": leaked,
        "saver_closed": saver_closed,
        "open_cache_conns": len(Storage._connections),
        "testing_restored": "PHYTOMNI_TESTING" not in os.environ,
    }}))
    """
    proc = _run_probe(code, env=hostile_env)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert not result["leaked"]
    assert result["saver_closed"] is True
    assert result["open_cache_conns"] == 0
    assert result["testing_restored"] is True
    for resolved_str in result["resolved"].values():
        assert Path(resolved_str).is_relative_to(iso_root)


def test_synthetic_scope_rejects_existing_dbs_unsafe_roots_and_network_fs(
    tmp_path: Path,
) -> None:
    """Reject pre-existing DBs, repo/ancestor/home roots, symlinks, net FS."""
    existing_dir = tmp_path / "existing-db-dir"
    existing_dir.mkdir()
    sentinel_db = existing_dir / "server_tasks.db"
    sentinel_db.write_bytes(b"SENTINEL_DB_BYTES")

    with (
        pytest.raises(SyntheticIsolationError) as exc_info,
        synthetic_scope(existing_dir),
    ):
        pass
    _assert_iso_err(exc_info, "existing_db_forbidden", "root")
    assert sentinel_db.read_bytes() == b"SENTINEL_DB_BYTES"

    for unsafe_root in (
        _REPO_ROOT / "config" / "synth",
        _REPO_ROOT / "any-sub",
        _REPO_ROOT.parent,
        Path("/"),
        Path.home(),
        Path("relative/iso"),
    ):
        with (
            pytest.raises(SyntheticIsolationError) as exc_info,
            synthetic_scope(unsafe_root),
        ):
            pass
        _assert_iso_err(exc_info, "unsafe_root_path", "root")

    real_dir = tmp_path / "real-iso"
    real_dir.mkdir()
    link_dir = tmp_path / "link-iso"
    link_dir.symlink_to(real_dir)
    for bad_link in (link_dir, link_dir / "nested"):
        with (
            pytest.raises(SyntheticIsolationError) as exc_info,
            synthetic_scope(bad_link),
        ):
            pass
        _assert_iso_err(exc_info, "symlink_forbidden", "root")

    with (
        pytest.raises(SyntheticIsolationError) as exc_info,
        synthetic_scope(
            tmp_path / "obs-iso", mount_checker=lambda _p: "fuse.obsfs"
        ),
    ):
        pass
    _assert_iso_err(exc_info, "network_fs_forbidden", "root")


def _assert_saver_closed(saver: Any) -> None:
    """Assert an ``AsyncSqliteSaver`` underlying SQLite conn is closed."""
    raw_conn = getattr(getattr(saver, "conn", None), "_connection", None)
    assert isinstance(raw_conn, sqlite3.Connection)
    with pytest.raises(sqlite3.ProgrammingError):
        raw_conn.execute("SELECT 1")


async def _exercise_async_init_fail_and_cancel(
    tmp_path: Path, savers: list[Any], prior_tasks_db: str | None
) -> None:
    """Assert async init-failure and cancellation close real savers."""
    async_closed: list[str] = []

    async def _aclose_hook() -> None:
        async_closed.append("closed")

    def _fail_async_enter(scope_obj: Any) -> None:
        rt_inner = scope_obj.bootstrap_runtime()
        savers.append(rt_inner.checkpointer_factory())
        scope_obj.register_resource(SimpleNamespace(aclose=_aclose_hook))
        raise RuntimeError("async-init-fail")

    with pytest.raises(RuntimeError, match="async-init-fail"):
        async with synthetic_scope(
            tmp_path / "async-init-fail", on_enter=_fail_async_enter
        ):
            pass
    assert async_closed == ["closed"]
    _assert_saver_closed(savers[-1])
    assert os.environ.get("PHYTOMNI_TASKS_DB") == prior_tasks_db

    started = asyncio.Event()

    async def _cancellable_worker() -> None:
        async with synthetic_scope(tmp_path / "cancel-iso") as scope:
            rt_c = scope.bootstrap_runtime()
            savers.append(rt_c.checkpointer_factory())
            started.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(_cancellable_worker())
    waiter = asyncio.create_task(started.wait())
    _done, pending = await asyncio.wait(
        {task, waiter}, return_when=asyncio.FIRST_COMPLETED
    )
    if waiter in pending:
        waiter.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await waiter
    if task.done():
        task.result()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _assert_saver_closed(savers[-1])
    assert os.environ.get("PHYTOMNI_TASKS_DB") == prior_tasks_db


async def test_synthetic_scope_closes_real_checkpointer_across_all_exits(
    tmp_path: Path,
) -> None:
    """Real AsyncSqliteSaver closes on normal, error, init-fail, and cancel."""
    prior_tasks_db = os.environ.get("PHYTOMNI_TASKS_DB")
    savers: list[Any] = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)

        with synthetic_scope(tmp_path / "norm-iso") as scope:
            savers.append(scope.bootstrap_runtime().checkpointer_factory())
        _assert_saver_closed(savers[-1])

        with (
            pytest.raises(RuntimeError, match="body-boom"),
            synthetic_scope(tmp_path / "err-iso") as scope,
        ):
            savers.append(scope.bootstrap_runtime().checkpointer_factory())
            raise RuntimeError("body-boom")
        _assert_saver_closed(savers[-1])
        assert os.environ.get("PHYTOMNI_TASKS_DB") == prior_tasks_db

        await _exercise_async_init_fail_and_cancel(
            tmp_path, savers, prior_tasks_db
        )
        savers.clear()
        gc.collect()

    resource_warnings = [
        w for w in caught if issubclass(w.category, ResourceWarning)
    ]
    assert not resource_warnings


@pytest.mark.parametrize(
    "scenario",
    ("export_check", "pilot", "formal_cli", "cancellation"),
)
def test_subprocess_isolation(tmp_path: Path, scenario: str) -> None:
    """Audit open/sqlite/socket in fresh env-i subprocess across 4 flows."""
    iso_root = tmp_path / f"iso-{scenario}"
    sentinel_dir = tmp_path / "sentinels"
    sentinel_dir.mkdir()
    config_sentinel = sentinel_dir / ".env"
    config_sentinel.write_text("API_KEY=SENTINEL_SECRET\n", encoding="utf-8")
    biz_sentinel = sentinel_dir / "business_tasks.db"
    biz_sentinel.write_bytes(b"BUSINESS_SENTINEL_DB")
    manifest_sentinel = sentinel_dir / "deployment_manifest.json"
    manifest_sentinel.write_text('{"env":"prod"}\n', encoding="utf-8")

    before_cfg = config_sentinel.read_bytes()
    before_biz = biz_sentinel.read_bytes()
    before_manifest = manifest_sentinel.read_bytes()

    driver = f"""
    import asyncio, contextlib, json, os, sqlite3, sys
    from pathlib import Path

    ROOT = Path({str(iso_root)!r}).resolve()
    REPO = Path({str(_REPO_ROOT)!r}).resolve()
    CFG_SENTINEL = Path({str(config_sentinel)!r}).resolve()
    BIZ_SENTINEL = Path({str(biz_sentinel)!r}).resolve()
    MAN_SENTINEL = Path({str(manifest_sentinel)!r}).resolve()
    REPO_CFG = (REPO / "src" / "mcp_server_phytomni" / "config").resolve()
    SCENARIO = {scenario!r}

    counts = {{
        "config_sentinel_reads": 0,
        "business_sentinel_reads": 0,
        "writes_outside_root": 0,
        "outbound_sends": 0,
    }}

    def _norm_path(raw):
        if isinstance(raw, (str, bytes, os.PathLike)):
            try:
                text = os.fsdecode(raw)
            except TypeError:
                return None
            if not text or text == ":memory:":
                return None
            return Path(os.path.abspath(text))
        return None

    def _audit(event, args):
        if event == "open":
            p = _norm_path(args[0])
            mode = str(args[1] or "")
            raw_flags = args[2] if len(args) > 2 else 0
            flags = raw_flags if isinstance(raw_flags, int) else 0
            if p is None:
                return
            if p in (CFG_SENTINEL, MAN_SENTINEL) or (
                p.is_relative_to(REPO_CFG)
                and p.name in {{".env", ".env.encrypted", ".license_key"}}
            ):
                counts["config_sentinel_reads"] += 1
            if p == BIZ_SENTINEL:
                counts["business_sentinel_reads"] += 1
            is_write = any(ch in mode for ch in ("w", "a", "x", "+")) or bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
            )
            if is_write and not p.is_relative_to(ROOT):
                counts["writes_outside_root"] += 1
        elif event == "sqlite3.connect":
            p = _norm_path(args[0])
            if p is None:
                return
            if p == BIZ_SENTINEL:
                counts["business_sentinel_reads"] += 1
            if not p.is_relative_to(ROOT):
                counts["writes_outside_root"] += 1
        elif event in ("socket.connect", "socket.sendto"):
            counts["outbound_sends"] += 1

    sys.addaudithook(_audit)

    from scripts.c5_synthetic import synthetic_scope

    opened_savers = []

    def _touch_all_six(rt):
        from mcp_server_phytomni.func_cache.storage import Storage
        from mcp_server_phytomni.runtime.call_ledger import (
            ensure_call_ledger_schema,
            list_call_entries,
        )
        from mcp_server_phytomni.runtime.sqlite import sqlite_connection
        from mcp_server_phytomni.runtime.task_manager import TaskManager

        TaskManager(db_path=str(rt.resolved_paths["tasks_db"]))
        ledger_path = str(rt.resolved_paths["call_ledger"])
        with sqlite_connection(ledger_path) as conn:
            ensure_call_ledger_schema(conn)
        assert list_call_entries(db_path=ledger_path) == ()
        saver = rt.checkpointer_factory()
        saver.conn._connection.execute("SELECT 1").fetchone()
        opened_savers.append(saver)
        st = Storage.get_instance(str(rt.resolved_paths["func_cache"]))
        st.set("iso_probe", "k", b"v")
        assert rt.memory_accessor.enabled is False
        assert rt.memory_accessor.retrieve(user_id="u-probe") == []
        probe_file = rt.resolved_paths["scratch"] / "probe.txt"
        probe_file.write_text("ok", encoding="utf-8")

    async def _run_scenario():
        if SCENARIO == "export_check":
            async with synthetic_scope(ROOT) as scope:
                rt = scope.bootstrap_runtime()
                _touch_all_six(rt)
                from scripts.export_contract_schemas import main as exp_main
                assert exp_main(["--check"]) == 0
        elif SCENARIO == "pilot":
            async with synthetic_scope(ROOT) as scope:
                rt = scope.bootstrap_runtime()
                _touch_all_six(rt)
                from tests.support.c5_cases import (
                    SYNTH_CONTRACT_MANIFEST_SHA256,
                    SYNTH_OBSERVATION_ID,
                    SYNTH_PRODUCER_SHA,
                    FixedClock,
                    InMemoryWitnessSink,
                    PilotExecutorStub,
                    expected_synth_shas,
                    make_allowed_profiles,
                    make_single_turn_projection,
                )
                from mcp_server_phytomni.contracts.bot_run_config import (
                    freeze_row,
                )
                from mcp_server_phytomni.experiments import (
                    Recorder,
                    RunContext,
                    read_projection,
                    run_projection,
                    seal_batch,
                )
                proj_b, bind, trust = make_single_turn_projection()
                profs = make_allowed_profiles()
                proj = read_projection(
                    proj_b,
                    bind,
                    trust,
                    allowed_profiles=profs,
                    expected_shas=expected_synth_shas(),
                    now_ts="2026-12-19T12:00:00.000Z",
                )
                clock = FixedClock()
                witness = InMemoryWitnessSink(ROOT / "witness")
                ctx = RunContext(
                    proj, PilotExecutorStub(), Recorder(), clock, profs,
                    witness=witness,
                )
                snap = await run_projection(proj, ctx)
                rcpt = witness.close_boundary(freeze_row({{
                    "experiment_id": proj["experiment_id"],
                    "batch_id": proj["batch_id"],
                    "observation_id": SYNTH_OBSERVATION_ID,
                    "cutoff_ts": clock.current(),
                }}))
                seal_batch(
                    snap, ROOT / "pilot-batch",
                    witness_ref=str(rcpt["witness_ref"]),
                    witness_manifest_sha256=str(
                        rcpt["witness_manifest_sha256"]
                    ),
                    contract_manifest_sha256=SYNTH_CONTRACT_MANIFEST_SHA256,
                    producer_commit=SYNTH_PRODUCER_SHA,
                    observation_id=SYNTH_OBSERVATION_ID,
                    cutoff_ts=clock(), exported_ts=clock(),
                )
        elif SCENARIO == "formal_cli":
            async with synthetic_scope(ROOT) as scope:
                rt = scope.bootstrap_runtime()
                _touch_all_six(rt)
                from scripts.run_model_workflow_matrix import main as mat_main
                from tests.support.c5_matrix_fakes import (
                    build_matrix_cli_argv,
                    stage_matrix_cli_job,
                )
                job = stage_matrix_cli_job(
                    ROOT / "cli-stage", observation_id="obs-iso-cli-1"
                )
                os.environ["C5_TEST_TRUST"] = str(job.trust)
                # Use InMemoryWitnessCustodian here because Python's open
                # audit hook omits dir_fd for WitnessCustodian; on-disk
                # --test-witness-dir is covered in test_c5_matrix*.py.
                assert mat_main(build_matrix_cli_argv(job)) == 0
                assert (job.delivery_dir / "manifest.json").is_file()
                assert (
                    job.delivery_dir.parent / "registration.json"
                ).is_file()
        elif SCENARIO == "cancellation":
            started = asyncio.Event()

            async def _worker():
                async with synthetic_scope(ROOT) as scope:
                    rt = scope.bootstrap_runtime()
                    _touch_all_six(rt)
                    started.set()
                    await asyncio.sleep(60)

            t = asyncio.create_task(_worker())
            waiter = asyncio.create_task(started.wait())
            _done, pending = await asyncio.wait(
                {{t, waiter}}, return_when=asyncio.FIRST_COMPLETED
            )
            if waiter in pending:
                waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await waiter
            if t.done():
                t.result()
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass

    asyncio.run(_run_scenario())

    residual = 0
    for s in opened_savers:
        try:
            s.conn._connection.execute("SELECT 1")
            residual += 1
        except sqlite3.ProgrammingError:
            pass
    if "mcp_server_phytomni.func_cache.storage" in sys.modules:
        from mcp_server_phytomni.func_cache.storage import Storage
        residual += len(Storage._connections)
    if "mcp_server_phytomni.runtime.outbound.lifecycle" in sys.modules:
        from mcp_server_phytomni.runtime.outbound.lifecycle import (
            _RUNTIME_STATE,
        )
        if _RUNTIME_STATE["runtime"] is not None:
            residual += 1

    counts["residual_resources"] = residual
    print(json.dumps(counts))
    """
    proc = _run_probe(
        driver,
        env=_stripped_env(
            {
                "HOME": str(sentinel_dir),
                "TEMP_DIR": str(sentinel_dir),
                "PHYTOMNI_TASKS_DB": str(biz_sentinel),
                "API_TASKS_DB_PATH": str(biz_sentinel),
                "PHYTOMNI_CACHE_DB": str(biz_sentinel),
                "MEMORY_ENABLED": "1",
                "PHYTOMNI_MEMORY_ENABLED": "1",
                "MEMORY_DB_PATH": str(biz_sentinel),
                "DEPLOYMENT_MANIFEST_PATH": str(manifest_sentinel),
                "PHYTOMNI_ALLOW_NETWORK": "1",
                "RELAY_MODE": "1",
                "CSS_RERANK_URL": "https://prod.invalid/rerank",
                "HTTP_PROXY": "http://proxy.invalid:8080",
                "OPENAI_API_KEY": "sk-sentinel-secret",
            }
        ),
    )
    assert (
        proc.returncode == 0
    ), f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    audit = json.loads(proc.stdout.strip().splitlines()[-1])
    assert audit["config_sentinel_reads"] == 0
    assert audit["business_sentinel_reads"] == 0
    assert audit["writes_outside_root"] == 0
    assert audit["outbound_sends"] == 0
    assert audit["residual_resources"] == 0
    assert config_sentinel.read_bytes() == before_cfg
    assert biz_sentinel.read_bytes() == before_biz
    assert manifest_sentinel.read_bytes() == before_manifest

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for isolated platform policy, HMAC keys, and storage roots."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    DIGEST_A,
    DIGEST_B,
    IMAGE_A,
    make_binding,
    make_mapping,
    make_start,
)

from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.config.defaults import AnalystConfig
from mcp_server_phytomni.runtime.genome_execution import (
    _platform_config as plat_cfg,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    PrebindRequiredError,
)
from mcp_server_phytomni.runtime.genome_execution.platform import (
    PlatformPrebindError,
    PrebindOptions,
    get_default_authority,
    get_relay_authority,
    prebind,
    resolve_operator_app_mapping,
    validate_isolated_platform_config,
)
from mcp_server_phytomni.storage.path_policy import (
    RunIdentity,
    private_workspace_root_key,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DIRECT_HMAC = "persistent-direct-hmac-secret-012345"
_RELAY_HMAC = "persistent-relay-hmac-secret-987654"


def isolated_analyst_config(**overrides: Any) -> AnalystConfig:
    """Build a complete default-off-compatible isolated AnalystConfig."""
    base: dict[str, Any] = {
        "ISOLATED_EXECUTION": True,
        "ANALYSIS_TIME_UNIT": "minutes",
        "ANALYSIS_TIMEOUT_CAP_MINUTES": 144000,
        "APP_ID": {"small": "op-small-v1", "medium": "op-medium-v1"},
        "APP_SPECS": {"small": "field_spec_a", "medium": "field_spec_a"},
        "APP_VERSIONS": {"small": "app-1.0.0", "medium": "app-1.0.0"},
        "APP_SPEC_DIGESTS": {"small": DIGEST_A, "medium": DIGEST_A},
        "IMAGE_DIGESTS": {"small": IMAGE_A, "medium": IMAGE_A},
        "RUNTIME_MANIFEST_DIGEST": DIGEST_B,
        "USER_ID": "user-a",
        "BUCKET_NAME": "bucket-test",
        "PROMPT_FILE": "unused.yaml",
        "RELAY_BASE_URL": "https://relay.test",
    }
    base.update(overrides)
    return AnalystConfig(**base)


def test_configuration_docs_cover_all_isolation_fields() -> None:
    """Every default-off isolation variable is documented with its alias."""
    doc = (_REPO_ROOT / "docs/reference/configuration.md").read_text(
        encoding="utf-8"
    )
    for name in (
        "EXECUTION_ISOLATION_PROFILE",
        "ISOLATED_EXECUTION",
        "ISOLATED_WORKING_DIR",
        "ANALYSIS_TIME_UNIT",
        "ANALYSIS_TIMEOUT_CAP_MINUTES",
        "ANALYSIS_TIMEOUT_CAP_SECONDS",
        "AUTH_GENERATION",
        "MAINTENANCE_GENERATION",
        "APP_SPECS",
        "APP_VERSIONS",
        "APP_SPEC_DIGESTS",
        "IMAGE_DIGESTS",
        "RUNTIME_MANIFEST_DIGEST",
        "PREBIND_SIGNING_KEY",
        "RELAY_PREBIND_SIGNING_KEY",
    ):
        assert f"`{name}`" in doc
        assert f"`PHYTOMNI_{name}`" in doc


def test_entrypoints_inventory_matches_refreshed_isolated_submit_ast() -> None:
    """Refreshed entrypoints.json pins submit_node line, retries, and hooks."""
    inv = json.loads(
        (
            _REPO_ROOT / "docs/contracts/genome-execution/entrypoints.json"
        ).read_text(encoding="utf-8")
    )
    assert inv["baseline_git_sha"] != (
        "c13b7c72804965387de013eec2c2c1f118c2e92c"
    )
    assert len(inv["baseline_git_sha"]) == 40
    graph_src = (
        _REPO_ROOT / "src/mcp_server_phytomni/agents/analyst/graph.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(graph_src)
    submit_line = next(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name == "submit_node"
    )
    fsp = inv["final_submission_point"]
    assert fsp["line"] == submit_line
    assert fsp["direct_submit_max_retries"] == 0
    assert fsp["relay_submit_max_retries"] == 0
    assert fsp["automatic_recreate_flag"] is True
    assert fsp["isolated_automatic_recreate_flag"] is False
    assert fsp["working_dir"] == "/obs"
    assert fsp["isolated_working_dir_default"] == "/exec/w/work"
    assert fsp["isolated_obs_mount_omitted"] is True
    assert "prebind_analysis" in fsp["relay_prebind_call"]
    assert "private_workspace_root_key" in (
        fsp["isolated_private_workspace_root"]
    )
    assert len(fsp["relay_isolated_headers"]) == 8


def test_platform_persistent_hmac_and_fail_closed_when_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolated mode requires persistent HMAC key; default-off stays intact."""
    for env_name in (
        "PREBIND_SIGNING_KEY",
        "PHYTOMNI_PREBIND_SIGNING_KEY",
        "RELAY_PREBIND_SIGNING_KEY",
        "PHYTOMNI_RELAY_PREBIND_SIGNING_KEY",
    ):
        monkeypatch.delenv(env_name, raising=False)

    d_off = get_default_authority(isolated=False)
    r_off = get_relay_authority(isolated=False)
    assert d_off.signing_key == get_default_authority().signing_key
    assert r_off.signing_key == get_relay_authority().signing_key
    assert resolve_operator_app_mapping(
        "medium", {"medium": "op-m"}, config=AnalystConfig()
    ).synthetic_metadata

    with pytest.raises(PlatformPrebindError, match="missing_prebind_signing"):
        get_default_authority(isolated=True)
    with pytest.raises(PlatformPrebindError, match="missing_prebind_signing"):
        get_relay_authority(isolated=True)
    with pytest.raises(PlatformPrebindError, match="weak_prebind_signing_key"):
        get_default_authority(
            isolated=True,
            sensitive_config=SimpleNamespace(
                PREBIND_SIGNING_KEY=SecretStr("short")
            ),
        )
    with pytest.raises(
        PlatformPrebindError, match="invalid_prebind_signing_key"
    ):
        get_default_authority(
            isolated=True,
            sensitive_config=SimpleNamespace(PREBIND_SIGNING_KEY=12345),
        )

    sens = SimpleNamespace(PREBIND_SIGNING_KEY=SecretStr(_DIRECT_HMAC))
    a1 = get_default_authority(isolated=True, sensitive_config=sens)
    a2 = get_default_authority(isolated=True, sensitive_config=sens)
    r_derived = get_relay_authority(isolated=True, sensitive_config=sens)
    assert a1.signing_key == a2.signing_key == _DIRECT_HMAC.encode("utf-8")
    assert r_derived.signing_key != a1.signing_key
    r_explicit = get_relay_authority(
        isolated=True,
        sensitive_config=SimpleNamespace(
            PREBIND_SIGNING_KEY=SecretStr(_DIRECT_HMAC),
            RELAY_PREBIND_SIGNING_KEY=_RELAY_HMAC.encode("utf-8"),
        ),
    )
    assert r_explicit.signing_key == _RELAY_HMAC.encode("utf-8")

    monkeypatch.delenv("PHYTOMNI_TESTING", raising=False)
    monkeypatch.setattr(
        plat_cfg,
        "get_sensitive_config",
        lambda: (_ for _ in ()).throw(RuntimeError("no env")),
    )
    assert (
        plat_cfg.resolve_persistent_signing_key(
            for_relay=False, isolated=False
        )
        is None
    )
    monkeypatch.setattr(
        plat_cfg,
        "get_sensitive_config",
        lambda: SimpleNamespace(PREBIND_SIGNING_KEY=SecretStr(_DIRECT_HMAC)),
    )
    assert plat_cfg.resolve_persistent_signing_key(
        for_relay=False, isolated=True
    ) == _DIRECT_HMAC.encode("utf-8")


def test_platform_isolated_rejects_synthetic_metadata_and_missing_time_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolated mapping, prebind, and config validation fail closed."""
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    full_cfg = isolated_analyst_config()
    validate_isolated_platform_config(full_cfg)
    validate_isolated_platform_config(AnalystConfig())

    resolved = resolve_operator_app_mapping(
        "medium", full_cfg.APP_ID, config=full_cfg
    )
    assert resolved.synthetic_metadata is False

    no_specs = isolated_analyst_config(APP_SPECS={})
    with pytest.raises(PlatformPrebindError) as syn_exc:
        resolve_operator_app_mapping(
            "medium", no_specs.APP_ID, config=no_specs
        )
    assert syn_exc.value.code == "synthetic_metadata_forbidden"
    assert syn_exc.value.status_code == 409

    for bad_cfg, expected_code, status in (
        (
            isolated_analyst_config(ANALYSIS_TIME_UNIT=None),
            "unconfirmed_platform_time_unit",
            409,
        ),
        (
            isolated_analyst_config(ANALYSIS_TIMEOUT_CAP_MINUTES=None),
            "unconfirmed_platform_timeout_cap",
            409,
        ),
        (
            SimpleNamespace(
                ISOLATED_EXECUTION=True, ANALYSIS_TIME_UNIT="hours"
            ),
            "unknown_time_unit",
            400,
        ),
        (
            SimpleNamespace(
                ISOLATED_EXECUTION=True,
                ANALYSIS_TIME_UNIT="seconds",
                ANALYSIS_TIMEOUT_CAP_SECONDS=True,
            ),
            "invalid_platform_timeout_cap",
            400,
        ),
    ):
        with pytest.raises(PlatformPrebindError) as exc_info:
            validate_isolated_platform_config(bad_cfg)
        assert exc_info.value.code == expected_code
        assert exc_info.value.status_code == status

    start, (_, binding) = make_start(), make_binding()
    syn_map = resolve_operator_app_mapping("medium", {"medium": "op-m"})
    assert syn_map.synthetic_metadata is True
    monkeypatch.delenv("PREBIND_SIGNING_KEY", raising=False)
    monkeypatch.delenv("PHYTOMNI_PREBIND_SIGNING_KEY", raising=False)
    bad_proof = prebind(
        start,
        binding,
        options=PrebindOptions(
            mapping=syn_map,
            now=BASE_NOW,
            isolated=True,
            config=SimpleNamespace(ISOLATED_EXECUTION=True),
        ),
    )
    assert not bad_proof.ok
    assert {
        "missing_prebind_signing_key",
        "synthetic_metadata_forbidden",
        "unconfirmed_platform_time_unit",
    } <= set(bad_proof.rejection_reasons)

    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    ok_proof = prebind(
        start,
        binding,
        options=PrebindOptions(
            mapping=resolved,
            now=BASE_NOW,
            config=full_cfg,
        ),
    )
    assert ok_proof.ok and ok_proof.prebind is not None


@pytest.mark.asyncio
async def test_analysis_storage_isolated_private_workspace_and_default_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolated storage uses private_workspace_root_key; default keeps obs."""
    monkeypatch.setattr(analysis_storage, "relay_mode_enabled", lambda: True)
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    start, (_, binding) = make_start(), make_binding()
    full_cfg = isolated_analyst_config()
    proof = prebind(
        start,
        binding,
        options=PrebindOptions(
            mapping=make_mapping(), now=BASE_NOW, config=full_cfg
        ),
    )
    assert proof.ok and proof.prebind is not None

    run_id = RunIdentity.create(user_id="user-a", scope="analysis_agents_task")
    iso_dir = await analysis_storage.ensure_run_output_dir(
        full_cfg,
        "analysis_agents_task",
        run_id,
        fingerprint="fp-should-not-share",
        job_id="job-1",
        isolated_execution=True,
        prebind_proof=proof.prebind,
        now_epoch=BASE_NOW,
    )
    expected_ws = private_workspace_root_key(start)
    assert expected_ws in iso_dir
    assert iso_dir.endswith(f"/{expected_ws}/out/")
    assert "agent_data" not in iso_dir

    assert (
        await analysis_storage.ensure_run_output_dir(
            full_cfg,
            "analysis_agents_task",
            run_id,
            output_dir=iso_dir,
            isolated_execution=True,
            prebind_proof=proof.prebind,
            now_epoch=BASE_NOW,
        )
        == iso_dir
    )
    with pytest.raises(PrebindRequiredError, match="legacy_shared_output_dir"):
        await analysis_storage.ensure_run_output_dir(
            full_cfg,
            "analysis_agents_task",
            run_id,
            output_dir="/obs/bucket-test/agent_data/shared/out",
            isolated_execution=True,
            prebind_proof=proof.prebind,
            now_epoch=BASE_NOW,
        )
    for bad_kw, err_code in (
        (
            {
                "prebind_proof": proof.prebind,
                "start_key": "bad",
                "now_epoch": BASE_NOW,
            },
            "invalid_start_key",
        ),
        (
            {
                "prebind_proof": proof.prebind,
                "start_key": make_start("user-a", "88776655"),
                "now_epoch": BASE_NOW,
            },
            "start_key_mismatch",
        ),
        ({"prebind_guard": lambda: (True, "ok")}, "missing_start_key"),
    ):
        with pytest.raises(PrebindRequiredError, match=err_code):
            await analysis_storage.create_output_dir(
                "user-a",
                "t",
                config=full_cfg,
                isolated_execution=True,
                **bad_kw,
            )

    monkeypatch.delenv("PREBIND_SIGNING_KEY", raising=False)
    with pytest.raises(
        PrebindRequiredError, match="missing_prebind_signing_key"
    ):
        await analysis_storage.ensure_run_output_dir(
            full_cfg,
            "analysis_agents_task",
            run_id,
            isolated_execution=True,
            prebind_proof=proof.prebind,
            now_epoch=BASE_NOW,
        )

    default_cfg = AnalystConfig(USER_ID="user-a", BUCKET_NAME="bucket-test")
    legacy_dir = await analysis_storage.ensure_run_output_dir(
        default_cfg, "analysis_agents_task", run_id
    )
    assert "/agent_data/" in legacy_dir
    fp_dir = await analysis_storage.ensure_run_output_dir(
        default_cfg, "analysis_agents_task", run_id, fingerprint="fp123"
    )
    assert "/agent_data/shared/fp123/output/" in fp_dir

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline unit tests for P1c empirical probe gates, redaction, and schema."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pydantic
import pytest
from e2e.p1c_env_probe import (
    LIVE_GATE_FLAGS,
    MAX_PROBE_TIMEOUT_VALUE,
    MAX_SANDBOX_JOBS,
    PROBE_PREFIX_ROOT,
    REPORT_SCHEMA_VERSION,
    EiHealthProbeClient,
    ProbeContext,
    ProbeGateError,
    ProbeSafetyError,
    assert_probe_object_key,
    assert_report_clean,
    build_relay_probe_script,
    collect_secret_markers,
    derive_eihealth_project_url,
    parse_args,
    project_pod_metadata,
    require_live_gate,
    run_obs_pfs_probe,
    scrub_text,
    scrub_value,
    validate_report_schema,
)

pytestmark = pytest.mark.unit


def _valid_report() -> dict[str, Any]:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": "2026-12-26T00:00:00+00:00",
        "git_sha": "2ea717b069223be5fcf8715ba88900bbb0e77a21",
        "stage": "readonly",
        "environment": {"analysis_region": "cn-east-3"},
        "readonly": {},
        "sandbox": None,
        "cleanup": {"clean": True, "skipped": True},
        "g0_summary": {
            "g0_1_app_image_template": "observed_readonly",
            "g0_3_credentials_relay": "pending_sandbox",
        },
    }


def test_require_live_gate_rejects_missing_or_zero_flags() -> None:
    """All three opt-in env flags must equal '1' before any live call."""
    with pytest.raises(ProbeGateError) as exc_info:
        require_live_gate({})
    for flag in LIVE_GATE_FLAGS:
        assert flag in str(exc_info.value)

    for omitted in LIVE_GATE_FLAGS:
        partial = {flag: "1" for flag in LIVE_GATE_FLAGS}
        partial[omitted] = "0"
        with pytest.raises(ProbeGateError) as partial_exc:
            require_live_gate(partial)
        assert omitted in str(partial_exc.value)

    require_live_gate({flag: "1" for flag in LIVE_GATE_FLAGS})


def test_assert_probe_object_key_enforces_nonce_prefix() -> None:
    """Write/delete keys must stay strictly under agent_data/p1c_probe/<n>/."""
    key = assert_probe_object_key(
        f"{PROBE_PREFIX_ROOT}/abc12345/pfs_probe.txt", "abc12345"
    )
    assert key == "agent_data/p1c_probe/abc12345/pfs_probe.txt"

    for bad_key in (
        "agent_data/user_data/u1/file.txt",
        "agent_data/GenomeAgent2_config/link_AnalystAgent.sh",
        "agent_data/scripts/retrieve.py",
        "agent_data/p1c_probe/other_nonce/file.txt",
        "agent_data/p1c_probe/abc12345/../escape.txt",
        "agent_data/p1c_probe/abc12345\\escape.txt",
    ):
        with pytest.raises(ProbeSafetyError):
            assert_probe_object_key(bad_key, "abc12345")

    for bad_nonce in ("", " ", "../evil", "a/b"):
        with pytest.raises(ProbeSafetyError):
            assert_probe_object_key(
                "agent_data/p1c_probe/x/file.txt", bad_nonce
            )


def test_derive_eihealth_project_url() -> None:
    """Project URL strips trailing /jobs and rejects malformed endpoints."""
    base = derive_eihealth_project_url(
        "https://eihealth.example/v1/proj/eihealth-projects/ep1/jobs/"
    )
    assert base == "https://eihealth.example/v1/proj/eihealth-projects/ep1"

    with pytest.raises(ProbeSafetyError):
        derive_eihealth_project_url("ftp://eihealth.example/v1/jobs")
    with pytest.raises(ProbeSafetyError):
        derive_eihealth_project_url("https://eihealth.example/v1/apps")


def test_scrubbing_and_secret_scan_fail_closed() -> None:
    """Scrubber removes literal secrets, patterns, and sensitive keys."""
    fake_cfg = SimpleNamespace(
        USER_PASSWORD=pydantic.SecretStr("superSecretPass9988"),
        ACCESS_KEY_ID=pydantic.SecretStr("HPUAFAKEKEY000012345"),
        SECRET_ACCESS_KEY=pydantic.SecretStr(
            "FakeObsSecretKeyValue00000000000000000"
        ),
        USER_NAME="operator_user",
        DOMAIN_NAME="operator_domain",
    )
    fake_iam = "synthetic-" + "998877665544"
    fake_bearer = "Bearer " + "AbCdEf12" * 5
    fake_sk = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    markers = collect_secret_markers(fake_cfg, extra_tokens=(fake_iam,))
    auth_hdr = "X-Auth-" + "Token: " + fake_iam
    dirty = {
        "note": (
            "user=operator_user pw=superSecretPass9988 "
            f"{auth_hdr} "
            "https://alice:topsecret@host.example/path"
        ),
        "api_key": "should-never-survive",
        "g0_3_credentials_relay": "probed",
        "env_names": ["PATH", "HOME"],
        "nested": [fake_bearer],
    }
    cleaned = scrub_value(dirty, markers)
    assert "superSecretPass9988" not in cleaned["note"]
    assert "operator_user" not in cleaned["note"]
    assert fake_iam not in cleaned["note"]
    assert "alice:topsecret" not in cleaned["note"]
    assert cleaned["api_key"] == "<redacted>"
    assert cleaned["g0_3_credentials_relay"] == "probed"
    assert cleaned["env_names"] == ["PATH", "HOME"]
    assert "AbCdEf12" not in cleaned["nested"][0]

    assert "superSecretPass9988" not in scrub_text(
        "prefix superSecretPass9988 suffix", markers
    )

    clean_json = assert_report_clean(_valid_report(), markers)
    assert REPORT_SCHEMA_VERSION in clean_json

    leaked_marker = _valid_report()
    leaked_marker["readonly"] = {"leak": "superSecretPass9988"}
    with pytest.raises(ProbeSafetyError, match="literal secret marker"):
        assert_report_clean(leaked_marker, markers)

    leaked_pattern = _valid_report()
    leaked_pattern["readonly"] = {"leak": fake_sk}
    with pytest.raises(ProbeSafetyError, match="scan_secrets"):
        assert_report_clean(leaked_pattern, ())


def test_project_pod_metadata_unwraps_json_and_omits_env_values() -> None:
    """Pod projection unwraps EIHealth JSON metadata and strips env values."""
    pod_doc = {
        "kind": "Pod",
        "metadata": {
            "name": "analyst-small-0-xyz",
            "uid": "pod-uid-1",
            "creationTimestamp": "2026-12-26T00:00:00Z",
        },
        "spec": {
            "restartPolicy": "Never",
            "terminationGracePeriodSeconds": 30,
            "initContainers": [{"name": "init-one"}],
            "containers": [
                {
                    "name": "main",
                    "image": "swr.example/ns/ga:v1",
                    "resources": {
                        "requests": {"cpu": "1", "memory": "4G"},
                        "limits": {"cpu": "1", "memory": "4G"},
                    },
                    "volumeMounts": [
                        {
                            "name": "obs-vol",
                            "mountPath": "/obs/phytomni/agent_data",
                            "subPath": "agent_data",
                            "readOnly": False,
                        }
                    ],
                    "env": [
                        {"name": "PLAIN_VAR", "value": "TOP_SECRET_VALUE"},
                        {
                            "name": "HUAWEICLOUD_SDK_AK",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": "obs-secret",
                                    "key": "ak",
                                }
                            },
                        },
                    ],
                }
            ],
            "volumes": [
                {
                    "name": "obs-vol",
                    "persistentVolumeClaim": {
                        "claimName": "pvc-123",
                        "readOnly": False,
                    },
                }
            ],
        },
        "status": {
            "phase": "Running",
            "qosClass": "Guaranteed",
            "startTime": "2026-12-26T00:00:01Z",
            "containerStatuses": [
                {
                    "name": "main",
                    "imageID": "docker-pullable://swr.example/ns/ga@sha256:"
                    + "a" * 64,
                    "restartCount": 0,
                }
            ],
        },
    }
    projected = project_pod_metadata({"metadata": json.dumps(pod_doc)})
    serialized = json.dumps(projected)
    assert "TOP_SECRET_VALUE" not in serialized
    assert "obs-secret" not in serialized
    assert projected["pod_uid"] == "pod-uid-1"
    assert projected["init_containers"] == {"count": 1, "names": ["init-one"]}
    assert projected["has_obs_ak_sk_env"] is True
    ctr = projected["containers"][0]
    assert ctr["env_names"] == ["PLAIN_VAR", "HUAWEICLOUD_SDK_AK"]
    assert ctr["env_value_sources"] == [
        {"name": "PLAIN_VAR", "source_kind": "literal"},
        {"name": "HUAWEICLOUD_SDK_AK", "source_kind": "secretKeyRef"},
    ]
    assert ctr["volume_mounts"][0]["sub_path"] == "agent_data"
    assert ctr["image_id"].endswith("@sha256:" + "a" * 64)


def test_validate_report_schema_and_cli_parse() -> None:
    """Schema validator catches missing keys and wrong schema versions."""
    report = _valid_report()
    validate_report_schema(report)

    missing = dict(report)
    del missing["cleanup"]
    with pytest.raises(ValueError, match="missing required keys"):
        validate_report_schema(missing)

    wrong_ver = dict(report)
    wrong_ver["schema_version"] = "p1c_env_probe.v999"
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        validate_report_schema(wrong_ver)

    args = parse_args(
        [
            "--stage",
            "sandbox",
            "--probes",
            "a,c",
            "--output",
            "/tmp/out.json",
        ]
    )
    assert args.stage == "sandbox"
    assert args.probes == "a,c"
    assert args.output == Path("/tmp/out.json")


@pytest.mark.asyncio
async def test_create_job_enforces_timeout_and_job_count_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EiHealthProbeClient blocks excessive timeouts and > MAX_SANDBOX_JOBS."""
    ctx = ProbeContext(
        analyst_config=cast(
            Any, SimpleNamespace(CA_BUNDLE=None, TLS_VERIFY=True)
        ),
        sensitive_config=cast(Any, SimpleNamespace()),
        secret_markers=(),
        project_url="https://eihealth.invalid/v1/p/eihealth-projects/ep",
        bucket_name="phytomni",
        relay_probe_base="https://phytomni.invalid",
    )
    client = EiHealthProbeClient(ctx, "dummy-token")
    calls: list[str] = []

    async def fake_request(
        method: str,
        suffix: str,
        *,
        params: Any = None,
        json_body: Any = None,
    ) -> tuple[int, Any]:
        del params, json_body
        calls.append(f"{method} {suffix}")
        return 201, {"id": f"job-{len(calls)}"}

    monkeypatch.setattr(client, "request_json", fake_request)
    try:
        for bad_timeout in (0, MAX_PROBE_TIMEOUT_VALUE + 1, True, "1"):
            with pytest.raises(ProbeSafetyError, match="timeout"):
                await client.create_job({"timeout": bad_timeout})
        assert not calls

        for _ in range(MAX_SANDBOX_JOBS):
            code, _ = await client.create_job({"timeout": 1})
            assert code == 201
        with pytest.raises(ProbeSafetyError, match="MAX_SANDBOX_JOBS"):
            await client.create_job({"timeout": 1})
        assert len(calls) == MAX_SANDBOX_JOBS
    finally:
        await client.aclose()


def test_build_relay_probe_script_compiles_cleanly() -> None:
    """Generated Pod Python scripts must compile cleanly for both modes."""
    sleep_src = build_relay_probe_script(
        "https://phytomni.example", "/obs/phytomni/out", sleep_seconds=120
    )
    compile(sleep_src, "<sleep_probe>", "exec")
    assert "time.sleep(120)" in sleep_src

    hb_src = build_relay_probe_script(
        "https://phytomni.example", "/obs/phytomni/out", heartbeat_count=5
    )
    compile(hb_src, "<hb_probe>", "exec")
    assert "range(1, 6)" in hb_src


class _FakeObsProbe:
    """In-memory stub verifying run_obs_pfs_probe classification logic."""

    def __init__(self, *, honor_if_none_match: bool) -> None:
        self._honor = honor_if_none_match
        self._store: dict[str, bytes] = {}

    def put_probe_bytes(
        self, key: str, nonce: str, data: bytes, *, if_none_match: bool = False
    ) -> dict[str, Any]:
        """Store bytes or reject with 412 when honoring If-None-Match."""
        assert_probe_object_key(key, nonce)
        if if_none_match and self._honor and key in self._store:
            return {"status": 412}
        self._store[key] = data
        return {"status": 200}

    def get_object_metadata(self, key: str) -> dict[str, Any]:
        """Return 200 if present in memory else 404."""
        return {"status": 200 if key in self._store else 404}

    def read_object_bytes(self, key: str) -> tuple[int, bytes, dict[str, str]]:
        """Return stored bytes and mock Last-Modified header."""
        if key not in self._store:
            return 404, b"", {}
        return 200, self._store[key], {"last-modified": "Sat, 26 Dec 2026 GMT"}

    def delete_probe_key(self, key: str, nonce: str) -> dict[str, Any]:
        """Delete stored bytes under the validated probe prefix."""
        assert_probe_object_key(key, nonce)
        self._store.pop(key, None)
        return {"status": 204}


def test_run_obs_pfs_probe_detects_412_vs_silent_overwrite() -> None:
    """PFS probe classifies honored 412 versus silent 200 overwrite."""
    honored = run_obs_pfs_probe(
        cast(Any, _FakeObsProbe(honor_if_none_match=True)),
        "nonce001",
    )
    assert honored["if_none_match_honored"] is True
    assert honored["silent_overwrite_observed"] is False
    assert honored["post_delete_metadata_status"] == 404

    overwritten = run_obs_pfs_probe(
        cast(Any, _FakeObsProbe(honor_if_none_match=False)),
        "nonce002",
    )
    assert overwritten["if_none_match_honored"] is False
    assert overwritten["silent_overwrite_observed"] is True
    assert overwritten["readback_after_v2"]["content"] == "probe-v2"

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Gate checks, redaction, Pod projection, and schema guards for P1c probe."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from mcp.shared.exceptions import McpError
from scripts.scan_secrets import SECRET_RULES, scan_text

from mcp_server_phytomni.config.defaults import AnalystConfig
from mcp_server_phytomni.config.settings import SensitiveConfig

LIVE_GATE_FLAGS: tuple[str, ...] = (
    "PHYTOMNI_RUN_INTEGRATION",
    "PHYTOMNI_ALLOW_NETWORK",
    "PHYTOMNI_P1C_ENV_PROBE",
)
PROBE_PREFIX_ROOT = "agent_data/p1c_probe"
REPORT_SCHEMA_VERSION = "p1c_env_probe.v1"
MAX_SANDBOX_JOBS = 4
MAX_PROBE_TIMEOUT_VALUE = 2
READONLY_OBS_PREFIXES: tuple[str, ...] = (
    "agent_data/GenomeAgent2_config/",
    "agent_data/scripts/",
)
LAUNCHER_SCRIPT_KEY = "agent_data/GenomeAgent2_config/link_AnalystAgent.sh"
DEFAULT_RELAY_PROBE_BASE = "https://phytomni.cn"
SMALL_TASK_NAME = "analyst-agents-small"
TERMINAL_JOB_STATUSES = frozenset(
    {"SUCCEEDED", "FAILED", "CANCELLED", "TERMINATED", "TIMEOUT"}
)
PROBE_ERRORS: tuple[type[Exception], ...] = (
    httpx.HTTPError,
    KeyError,
    McpError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)

_SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "authorization",
    "credential",
    "private_key",
    "dsn",
)
_SAFE_KEY_ALLOWLIST = frozenset(
    {
        "env_names",
        "env_value_sources",
        "g0_3_credentials_relay",
        "has_obs_ak_sk_env",
        "secret_scan_clean",
        "token_source",
    }
)
_OBS_ENV_RE = re.compile(
    r"(?:ACCESS[_-]?KEY|SECRET[_-]?ACCESS[_-]?KEY|OBS[_-]?AK|OBS[_-]?SK|"
    r"HUAWEICLOUD_SDK_[AS]K)",
    re.IGNORECASE,
)
_URL_USERINFO_RE = re.compile(r"(https?://)([^/@\s]+:[^/@\s]+)@")
_HEADER_SECRET_RE = re.compile(
    r"(?i)\b(X-Auth-Token|Authorization)\s*[:=]\s*['\"]?"
    r"([A-Za-z0-9._~+/=-]{12,})['\"]?"
)
_SECRET_CONFIG_ATTRS: tuple[str, ...] = (
    "USER_PASSWORD",
    "CSS_PASSWORD",
    "ACCESS_KEY_ID",
    "SECRET_ACCESS_KEY",
    "API_KEY",
    "CODER_API_KEY",
    "EMBED_API_KEY",
    "GAUSS_DSN",
    "RELAY_API_KEY",
    "PREBIND_SIGNING_KEY",
    "RELAY_PREBIND_SIGNING_KEY",
    "INTEROP_CREDENTIALS",
    "USER_NAME",
    "DOMAIN_NAME",
)


class ProbeGateError(RuntimeError):
    """Raised when mandatory live-probe opt-in flags are unset."""


class ProbeSafetyError(ValueError):
    """Raised when an operation violates sandbox prefix or secret hygiene."""


@dataclass(frozen=True)
class ProbeContext:
    """In-memory runtime bindings for one bounded probe execution."""

    analyst_config: AnalystConfig
    sensitive_config: SensitiveConfig
    secret_markers: tuple[str, ...]
    project_url: str
    bucket_name: str
    relay_probe_base: str


@dataclass(frozen=True)
class SandboxRunOptions:
    """Bounded execution options for Phase 1B sandbox probes."""

    obs_only: bool = False
    selected_probes: tuple[str, ...] = ("a", "b", "c")
    backfill_watch_seconds: float = 60.0
    post_terminate_watch_seconds: float = 45.0


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def require_live_gate(env: Mapping[str, str] | None = None) -> None:
    """Verify all three live-probe opt-in environment variables equal ``1``."""
    source = os.environ if env is None else env
    missing = [flag for flag in LIVE_GATE_FLAGS if source.get(flag) != "1"]
    if missing:
        raise ProbeGateError(
            "Refusing live P1c probe; set required flags to '1': "
            + ", ".join(missing)
        )


def assert_probe_object_key(object_key: str, nonce: str) -> str:
    """Ensure every write/delete key stays strictly under the nonce prefix."""
    clean = nonce.strip()
    if not clean or "/" in clean or ".." in clean:
        raise ProbeSafetyError("Invalid probe nonce")
    expected = f"{PROBE_PREFIX_ROOT}/{clean}/"
    norm = object_key.lstrip("/")
    if (
        not norm.startswith(expected)
        or ".." in norm.split("/")
        or "\\" in norm
    ):
        raise ProbeSafetyError(f"Refusing OBS mutation outside {expected!r}")
    return norm


def derive_eihealth_project_url(analysis_url: str) -> str:
    """Derive the EIHealth project base URL from ``ANALYSIS_URL``."""
    parsed = urlsplit(analysis_url.strip().rstrip("/"))
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ProbeSafetyError("ANALYSIS_URL must be an HTTP(S) URL")
    if not parsed.path.endswith("/jobs"):
        raise ProbeSafetyError("ANALYSIS_URL must end with '/jobs'")
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path.removesuffix("/jobs"),
            "",
            "",
        )
    )


def collect_secret_markers(
    sensitive_config: Any,
    extra_tokens: Sequence[str] = (),
) -> tuple[str, ...]:
    """Collect literal secret strings in memory for output redaction."""
    found: set[str] = set()
    for attr in _SECRET_CONFIG_ATTRS:
        raw = getattr(sensitive_config, attr, None)
        if raw is None:
            continue
        getter = getattr(raw, "get_secret_value", None)
        text = str(getter() if callable(getter) else raw).strip()
        if len(text) >= 4 and text not in {"{}", "[]"}:
            found.add(text)
    for token in extra_tokens:
        clean = str(token).strip()
        if len(clean) >= 4:
            found.add(clean)
    return tuple(sorted(found, key=len, reverse=True))


def scrub_text(text: str, secret_markers: Sequence[str] = ()) -> str:
    """Scrub literal secret markers and known credential patterns from text."""
    result = text
    for marker in secret_markers:
        if marker and marker in result:
            result = result.replace(marker, "<redacted>")
    result = _URL_USERINFO_RE.sub(r"\1<redacted>@", result)
    result = _HEADER_SECRET_RE.sub(r"\1: <redacted>", result)
    for rule in SECRET_RULES:
        result = rule.pattern.sub("<redacted>", result)
    return result


def _is_sensitive_key(key: str) -> bool:
    low = key.lower()
    return low not in _SAFE_KEY_ALLOWLIST and any(
        tok in low for tok in _SENSITIVE_KEY_TOKENS
    )


def scrub_value(value: Any, secret_markers: Sequence[str] = ()) -> Any:
    """Recursively scrub strings and sensitive keys in JSON-like structures."""
    if isinstance(value, str):
        return scrub_text(value, secret_markers)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_key, subval in value.items():
            key_str = scrub_text(str(raw_key), secret_markers)
            cleaned[key_str] = (
                "<redacted>"
                if _is_sensitive_key(key_str)
                else scrub_value(subval, secret_markers)
            )
        return cleaned
    if isinstance(value, (list, tuple)):
        return [scrub_value(item, secret_markers) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return scrub_text(str(value), secret_markers)


def _extract_env_metadata(
    env_entries: Any,
) -> tuple[list[str], list[dict[str, str]]]:
    names: list[str] = []
    sources: list[dict[str, str]] = []
    if not isinstance(env_entries, Sequence) or isinstance(
        env_entries, (str, bytes)
    ):
        return names, sources
    for entry in env_entries:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        names.append(name)
        vfrom = entry.get("valueFrom") or entry.get("value_from")
        kind = (
            ",".join(sorted(str(k) for k in vfrom))
            if isinstance(vfrom, Mapping) and vfrom
            else "literal"
        )
        sources.append({"name": name, "source_kind": kind})
    return names, sources


def _project_mounts_and_volumes(
    raw_mounts: Any, raw_volumes: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mounts = [
        {
            "name": str(m.get("name") or ""),
            "mount_path": str(m.get("mountPath") or m.get("mount_path") or ""),
            "sub_path": m.get("subPath") or m.get("sub_path"),
            "read_only": bool(m.get("readOnly", m.get("read_only", False))),
        }
        for m in (raw_mounts if isinstance(raw_mounts, Sequence) else ())
        if isinstance(m, Mapping)
    ]
    vols: list[dict[str, Any]] = []
    for item in raw_volumes if isinstance(raw_volumes, Sequence) else ():
        if not isinstance(item, Mapping):
            continue
        entry: dict[str, Any] = {
            "name": str(item.get("name") or ""),
            "kinds": sorted(k for k in item if k != "name" and item[k]),
        }
        pvc = _as_mapping(
            item.get("persistentVolumeClaim")
            or item.get("persistent_volume_claim")
        )
        if pvc:
            entry["pvc_claim_name"] = str(
                pvc.get("claimName") or pvc.get("claim_name") or ""
            )
            entry["pvc_read_only"] = bool(
                pvc.get("readOnly", pvc.get("read_only", False))
            )
        vols.append(entry)
    return mounts, vols


def _unwrap_pod_doc(raw_payload: Any) -> Mapping[str, Any]:
    if isinstance(raw_payload, str):
        try:
            decoded = json.loads(raw_payload)
        except json.JSONDecodeError:
            return {}
        return _as_mapping(decoded)
    if not isinstance(raw_payload, Mapping):
        return {}
    for key in ("metadata", "pod", "content", "data", "body"):
        nested = raw_payload.get(key)
        if isinstance(nested, str) and nested.strip().startswith("{"):
            return _unwrap_pod_doc(nested)
        if isinstance(nested, Mapping) and key != "metadata":
            return nested
    return raw_payload


def _project_container(
    ctr: Mapping[str, Any],
    st_by_name: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    cname = str(ctr.get("name") or "")
    env_names, env_sources = _extract_env_metadata(ctr.get("env"))
    res_map = _as_mapping(ctr.get("resources"))
    cst = st_by_name.get(cname, {})
    mounts, _ = _project_mounts_and_volumes(
        ctr.get("volumeMounts") or ctr.get("volume_mounts"), ()
    )
    projected = {
        "name": cname,
        "image": str(ctr.get("image") or ""),
        "image_id": str(cst.get("imageID") or cst.get("image_id") or ""),
        "restart_count": cst.get("restartCount"),
        "state": cst.get("state"),
        "volume_mounts": mounts,
        "resources": {
            "requests": dict(_as_mapping(res_map.get("requests"))),
            "limits": dict(_as_mapping(res_map.get("limits"))),
        },
        "env_names": env_names,
        "env_value_sources": env_sources,
    }
    return projected, env_names


def _container_status_index(
    status: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    raw = status.get("containerStatuses") or status.get("container_statuses")
    if not isinstance(raw, Sequence):
        return {}
    return {
        str(st["name"]): st
        for st in raw
        if isinstance(st, Mapping) and st.get("name")
    }


def _collect_containers(
    spec: Mapping[str, Any], status: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    st_idx = _container_status_index(status)
    containers: list[dict[str, Any]] = []
    all_env: list[str] = []
    for ctr in spec.get("containers") or ():
        if isinstance(ctr, Mapping):
            item, names = _project_container(ctr, st_idx)
            containers.append(item)
            all_env.extend(names)
    return containers, all_env


def project_pod_metadata(
    pod_payload: Any,
    secret_markers: Sequence[str] = (),
) -> dict[str, Any]:
    """Project ONLY safe structural K8s Pod metadata without env values."""
    pod = _unwrap_pod_doc(pod_payload)
    meta = _as_mapping(pod.get("metadata"))
    spec = _as_mapping(pod.get("spec"))
    status = _as_mapping(pod.get("status"))
    init_raw = spec.get("initContainers") or spec.get("init_containers") or ()
    init_names = [
        str(i.get("name") or "") for i in init_raw if isinstance(i, Mapping)
    ]
    containers, all_env = _collect_containers(spec, status)
    _, volumes = _project_mounts_and_volumes((), spec.get("volumes"))
    projected = {
        "pod_name": str(meta.get("name") or ""),
        "pod_uid": str(meta.get("uid") or ""),
        "creation_timestamp": meta.get("creationTimestamp"),
        "start_time": status.get("startTime"),
        "phase": str(status.get("phase") or ""),
        "qos_class": status.get("qosClass"),
        "restart_policy": str(
            spec.get("restartPolicy") or spec.get("restart_policy") or ""
        ),
        "termination_grace_period_seconds": spec.get(
            "terminationGracePeriodSeconds"
        ),
        "backoff_limit": spec.get("backoffLimit"),
        "host_network": bool(
            spec.get("hostNetwork", spec.get("host_network", False))
        ),
        "init_containers": {"count": len(init_names), "names": init_names},
        "containers": containers,
        "volumes": volumes,
        "has_obs_ak_sk_env": any(_OBS_ENV_RE.search(n) for n in all_env),
    }
    return scrub_value(projected, secret_markers)


def assert_report_clean(
    report: Mapping[str, Any],
    secret_markers: Sequence[str] = (),
) -> str:
    """Serialize report JSON and fail closed if any secret leaks."""
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    for marker in secret_markers:
        if marker and marker in text:
            raise ProbeSafetyError(
                "Refusing to emit report: literal secret marker detected"
            )
    findings = scan_text("probe-report", "probe_report.json", text)
    if findings:
        rules = ", ".join(sorted({item.rule for item in findings}))
        raise ProbeSafetyError(
            f"Refusing to emit report: scan_secrets matched rules: {rules}"
        )
    return text + "\n"


def validate_report_schema(report: Mapping[str, Any]) -> None:
    """Validate required top-level fields of the empirical probe report."""
    required = {
        "schema_version",
        "generated_at_utc",
        "git_sha",
        "stage",
        "environment",
        "readonly",
        "sandbox",
        "cleanup",
        "g0_summary",
    }
    missing = sorted(required - set(report))
    if missing:
        raise ValueError(f"Probe report missing required keys: {missing}")
    if report["schema_version"] != REPORT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version: {report['schema_version']!r}"
        )

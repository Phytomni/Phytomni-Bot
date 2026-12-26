# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""OBS/EIHealth clients, Phase 1A readonly stage, and G0 #7 OBS PFS probe."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from e2e.helpers.p1c_probe_core import (
    LAUNCHER_SCRIPT_KEY,
    MAX_PROBE_TIMEOUT_VALUE,
    MAX_SANDBOX_JOBS,
    PROBE_ERRORS,
    PROBE_PREFIX_ROOT,
    READONLY_OBS_PREFIXES,
    ProbeContext,
    ProbeSafetyError,
    assert_probe_object_key,
    project_pod_metadata,
    scrub_text,
    scrub_value,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.storage.obs_client import ObsClient


def _response_header_map(resp: Any) -> dict[str, str]:
    raw = getattr(resp, "header", None)
    if raw is None:
        return {}
    pairs = raw.items() if isinstance(raw, Mapping) else raw
    return {str(k).lower(): str(v) for k, v in pairs}


def _read_obs_body_bytes(resp: Any) -> bytes:
    body = getattr(resp, "body", None)
    if body is None:
        return b""
    stream = getattr(body, "response", None)
    if stream is not None and hasattr(stream, "read"):
        try:
            data = stream.read()
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        return data if isinstance(data, bytes) else bytes(data)
    buf = getattr(body, "buffer", None)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return bytes(buf)
    if hasattr(body, "read"):
        data = body.read()
        return data if isinstance(data, bytes) else bytes(data)
    return b""


def _body_to_dict(body: Any) -> Any:
    if body is None or isinstance(body, (str, int, float, bool)):
        return body
    if isinstance(body, Mapping):
        return {str(k): _body_to_dict(v) for k, v in body.items()}
    if isinstance(body, (list, tuple)):
        return [_body_to_dict(item) for item in body]
    attrs = getattr(body, "__dict__", None)
    if isinstance(attrs, Mapping):
        return {
            str(k): _body_to_dict(v)
            for k, v in attrs.items()
            if not str(k).startswith("_")
        }
    return str(body)


def _obs_call_summary(resp: Any, markers: Sequence[str]) -> dict[str, Any]:
    return scrub_value(
        {
            "status": getattr(resp, "status", None),
            "reason": getattr(resp, "reason", None),
            "error_code": getattr(resp, "errorCode", None),
            "error_message": getattr(resp, "errorMessage", None),
            "headers": _response_header_map(resp),
            "body": _body_to_dict(getattr(resp, "body", None)),
        },
        markers,
    )


class ObsProbeClient:
    """Thin OBS SDK wrapper enforcing strict nonce-scoped write isolation."""

    def __init__(self, ctx: ProbeContext) -> None:
        ak, sk = ctx.sensitive_config.obs_credentials()
        self._bucket = ctx.bucket_name
        self._markers = ctx.secret_markers
        self._client = ObsClient(
            access_key_id=ak,
            secret_access_key=sk,
            server=ctx.analyst_config.OBS_SERVER,
        )

    def close(self) -> None:
        """Close the underlying OBS SDK client."""
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    def bucket_readonly_checks(self) -> dict[str, Any]:
        """Query bucket metadata, versioning, object lock, and quota."""
        methods = (
            ("bucket_metadata", "getBucketMetadata"),
            ("bucket_versioning", "getBucketVersioning"),
            ("bucket_object_lock", "getBucketObjectLock"),
            ("bucket_quota", "getBucketQuota"),
        )
        out: dict[str, Any] = {}
        for label, method_name in methods:
            try:
                resp = getattr(self._client, method_name)(self._bucket)
                out[label] = _obs_call_summary(resp, self._markers)
            except PROBE_ERRORS as exc:
                out[label] = {"error": f"{type(exc).__name__}: {exc}"}
        return out

    def list_keys(self, prefix: str) -> list[dict[str, Any]]:
        """List all object descriptors under one prefix."""
        marker: Any = None
        items: list[dict[str, Any]] = []
        while True:
            resp = self._client.listObjects(
                bucketName=self._bucket,
                prefix=prefix,
                marker=marker,
                max_keys=1000,
            )
            status = getattr(resp, "status", None)
            if status is None or status >= 300:
                raise OSError(f"listObjects failed for {prefix!r}: {status}")
            body = getattr(resp, "body", None)
            for obj in getattr(body, "contents", None) or ():
                items.append(
                    {
                        "key": str(getattr(obj, "key", "")),
                        "size": getattr(obj, "size", None),
                        "last_modified": str(getattr(obj, "lastModified", "")),
                        "etag": str(getattr(obj, "etag", "")),
                    }
                )
            if not getattr(body, "is_truncated", False):
                return items
            marker = getattr(body, "next_marker", None)

    def read_object_bytes(self, key: str) -> tuple[int, bytes, dict[str, str]]:
        """Read raw bytes and headers of one OBS object."""
        resp = self._client.getObject(
            bucketName=self._bucket, objectKey=key, loadStreamInMemory=True
        )
        status = int(getattr(resp, "status", 0) or 0)
        return (
            status,
            _read_obs_body_bytes(resp) if status < 300 else b"",
            _response_header_map(resp),
        )

    def hash_prefix(self, prefix: str) -> dict[str, Any]:
        """List and SHA-256 hash every regular object under a prefix."""
        hashed: list[dict[str, Any]] = []
        for entry in self.list_keys(prefix):
            key = entry["key"]
            if key.endswith("/"):
                hashed.append({**entry, "is_dir_marker": True, "sha256": None})
                continue
            status, raw, _ = self.read_object_bytes(key)
            digest = hashlib.sha256(raw).hexdigest() if status < 300 else None
            hashed.append(
                {
                    **entry,
                    "is_dir_marker": False,
                    "read_status": status,
                    "size_bytes": len(raw),
                    "sha256": digest,
                }
            )
        return {
            "prefix": prefix,
            "object_count": len(hashed),
            "objects": hashed,
        }

    def read_scrubbed_script(self, key: str) -> dict[str, Any]:
        """Read a non-secret launcher script, returning SHA-256 and text."""
        status, raw, headers = self.read_object_bytes(key)
        if status >= 300:
            return {"key": key, "status": status, "present": False}
        return {
            "key": key,
            "status": status,
            "present": True,
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "last_modified": headers.get("last-modified"),
            "text_scrubbed": scrub_text(
                raw.decode("utf-8", errors="replace"), self._markers
            ),
        }

    def put_probe_bytes(
        self, key: str, nonce: str, data: bytes, *, if_none_match: bool = False
    ) -> dict[str, Any]:
        """Write bytes strictly under ``agent_data/p1c_probe/<nonce>/``."""
        safe_key = assert_probe_object_key(key, nonce)
        ext = {"If-None-Match": "*"} if if_none_match else None
        resp = self._client.putContent(
            bucketName=self._bucket,
            objectKey=safe_key,
            content=data,
            extensionHeaders=ext,
        )
        return _obs_call_summary(resp, self._markers)

    def get_object_metadata(self, key: str) -> dict[str, Any]:
        """Call ``getObjectMetadata`` and return scrubbed summary."""
        resp = self._client.getObjectMetadata(
            bucketName=self._bucket, objectKey=key
        )
        return _obs_call_summary(resp, self._markers)

    def delete_probe_key(self, key: str, nonce: str) -> dict[str, Any]:
        """Delete one key strictly under ``agent_data/p1c_probe/<nonce>/``."""
        safe_key = assert_probe_object_key(key, nonce)
        return _obs_call_summary(
            self._client.deleteObject(self._bucket, safe_key), self._markers
        )

    def cleanup_nonce_prefix(self, nonce: str) -> dict[str, Any]:
        """Delete every object under the nonce prefix and verify 0 remain."""
        prefix = f"{PROBE_PREFIX_ROOT}/{nonce}/"
        keys = [item["key"] for item in self.list_keys(prefix)]
        ordered = sorted(
            keys, key=lambda k: (k.endswith("/"), -k.count("/"), -len(k))
        )
        deleted = [
            {"key": k, "status": self.delete_probe_key(k, nonce).get("status")}
            for k in ordered
        ]
        root_prefix = f"{PROBE_PREFIX_ROOT}/"
        if prefix in {item["key"] for item in self.list_keys(root_prefix)}:
            self._client.deleteObject(self._bucket, prefix)
        rem_nonce = [item["key"] for item in self.list_keys(prefix)]
        rem_root = [
            item["key"]
            for item in self.list_keys(root_prefix)
            if item["key"] != root_prefix
        ]
        if not rem_root:
            self._client.deleteObject(self._bucket, root_prefix)
            rem_root = [item["key"] for item in self.list_keys(root_prefix)]
        return {
            "prefix": prefix,
            "deleted_count": len(deleted),
            "remaining_under_nonce": rem_nonce,
            "remaining_under_probe_root": rem_root,
            "clean": len(rem_root) == 0,
        }


class EiHealthProbeClient:
    """Bounded async HTTP client for EIHealth read-only & sandbox probes."""

    def __init__(self, ctx: ProbeContext, token: str) -> None:
        self._ctx = ctx
        self._token = token
        self._submitted_jobs = 0
        verify: bool | str = (
            ctx.analyst_config.CA_BUNDLE
            if ctx.analyst_config.CA_BUNDLE
            else ctx.analyst_config.TLS_VERIFY
        )
        self._http = httpx.AsyncClient(timeout=60.0, verify=verify)

    async def aclose(self) -> None:
        """Close the async HTTP client."""
        await self._http.aclose()

    async def request_json(
        self,
        method: str,
        suffix: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
    ) -> tuple[int, Any]:
        """Issue an authenticated JSON request to the EIHealth project API."""
        resp = await self._http.request(
            method,
            f"{self._ctx.project_url}{suffix}",
            headers={
                "Content-Type": "application/json",
                "X-Auth-Token": self._token,
            },
            params=params,
            json=json_body,
        )
        try:
            return resp.status_code, resp.json()
        except ValueError:
            return resp.status_code, resp.text[:4000]

    async def create_job(self, payload: Mapping[str, Any]) -> tuple[int, Any]:
        """Submit one strictly bounded sandbox job."""
        if self._submitted_jobs >= MAX_SANDBOX_JOBS:
            raise ProbeSafetyError(
                f"Refusing to exceed MAX_SANDBOX_JOBS={MAX_SANDBOX_JOBS}"
            )
        timeout = payload.get("timeout")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int)
            or not 1 <= timeout <= MAX_PROBE_TIMEOUT_VALUE
        ):
            raise ProbeSafetyError(
                f"Probe job timeout must be 1..{MAX_PROBE_TIMEOUT_VALUE}"
            )
        self._submitted_jobs += 1
        return await self.request_json("POST", "/jobs", json_body=payload)

    async def terminate_job(
        self, job_id: str, *, force: bool = True
    ) -> tuple[int, Any]:
        """Terminate one job via ``POST /jobs/{job_id}/terminate``."""
        return await self.request_json(
            "POST", f"/jobs/{job_id}/terminate", json_body={"force": force}
        )


def extract_instance_names(payload: Any) -> list[str]:
    """Return instance/pod names from a ``ShowTaskInstances`` payload."""
    if not isinstance(payload, Mapping):
        return []
    names: list[str] = []
    for item in payload.get("instances") or ():
        if not isinstance(item, Mapping):
            continue
        meta = item.get("metadata")
        name = (
            meta.get("name")
            if isinstance(meta, Mapping)
            else item.get("pod_name") or item.get("name")
        )
        if name:
            names.append(str(name))
    return names


async def _inspect_one_historical_job(
    eihealth: EiHealthProbeClient,
    job_id: str,
    seen_tasks: set[str],
    markers: Sequence[str],
) -> tuple[str, dict[str, Any]] | None:
    s_code, s_body = await eihealth.request_json("GET", f"/jobs/{job_id}")
    if s_code != 200 or not isinstance(s_body, Mapping):
        return None
    tasks = s_body.get("tasks") or []
    tname = str(tasks[0].get("task_name") or "") if tasks else ""
    if not tname or tname in seen_tasks:
        return None
    i_code, i_body = await eihealth.request_json(
        "GET", f"/jobs/{job_id}/tasks/{tname}/instances"
    )
    names = extract_instance_names(i_body)
    pod_meta: Any = None
    if names:
        p_code, p_body = await eihealth.request_json(
            "GET", f"/jobs/{job_id}/tasks/{tname}/instances/{names[0]}/pod"
        )
        pod_meta = (
            project_pod_metadata(p_body, markers)
            if p_code == 200
            else {"status": p_code}
        )
    summary = scrub_value(
        {
            "job_id": job_id,
            "status": s_body.get("status"),
            "timeout": s_body.get("timeout"),
            "create_time": s_body.get("create_time"),
            "finish_time": s_body.get("finish_time"),
            "tool_info": s_body.get("tool_info"),
            "instance_status": i_code,
            "instance_count": len(names),
            "instance_names": names[:5],
            "pod": pod_meta,
        },
        markers,
    )
    return tname, summary


async def _inspect_historical_jobs(
    eihealth: EiHealthProbeClient, markers: Sequence[str]
) -> dict[str, Any]:
    code, body = await eihealth.request_json(
        "GET", "/jobs", params={"limit": 15}
    )
    if code != 200 or not isinstance(body, Mapping):
        return {"list_status": code, "error": scrub_value(body, markers)}
    samples: dict[str, Any] = {}
    seen: set[str] = set()
    jobs = body.get("jobs") or []
    for job in jobs:
        if not isinstance(job, Mapping) or not job.get("id"):
            continue
        item = await _inspect_one_historical_job(
            eihealth, str(job["id"]), seen, markers
        )
        if item is not None:
            tname, summary = item
            seen.add(tname)
            samples[tname] = summary
        if len(samples) >= 3:
            break
    return {
        "list_status": code,
        "jobs_inspected": len(jobs),
        "samples": samples,
    }


async def _collect_image_tags(
    eihealth: EiHealthProbeClient,
    app_images: set[str],
    markers: Sequence[str],
) -> dict[str, Any]:
    code, body = await eihealth.request_json(
        "GET", "/images", params={"limit": 100}
    )
    if code != 200 or not isinstance(body, Mapping):
        return {"list_status": code, "error": scrub_value(body, markers)}
    images = body.get("images") or []
    matched: list[dict[str, Any]] = []
    for img in images:
        if not isinstance(img, Mapping):
            continue
        name, img_id = str(img.get("name") or ""), str(img.get("id") or "")
        if app_images and not any(name and name in ref for ref in app_images):
            continue
        t_code, t_body = await eihealth.request_json(
            "GET", f"/images/{img_id}/tags", params={"limit": 100}
        )
        tags = (
            t_body.get("tags")
            if t_code == 200 and isinstance(t_body, Mapping)
            else None
        )
        matched.append(
            scrub_value(
                {
                    "id": img_id,
                    "name": name,
                    "type": img.get("type"),
                    "tag_status": t_code,
                    "tags": tags,
                },
                markers,
            )
        )
    return {
        "list_status": code,
        "total_images": len(images),
        "matched": matched,
    }


async def _collect_apps(
    ctx: ProbeContext, eihealth: EiHealthProbeClient
) -> tuple[dict[str, Any], set[str]]:
    apps: dict[str, Any] = {}
    app_images: set[str] = set()
    fields = (
        "name",
        "version",
        "image",
        "commands",
        "resources",
        "inputs",
        "outputs",
    )
    for tier in ("small", "medium", "large"):
        app_id = ctx.analyst_config.APP_ID.get(tier, "")
        if not app_id:
            apps[tier] = {"tier": tier, "configured": False}
            continue
        code, body = await eihealth.request_json("GET", f"/apps/{app_id}")
        clean = scrub_value(body, ctx.secret_markers)
        if code == 200 and isinstance(clean, Mapping):
            apps[tier] = {
                "tier": tier,
                "app_id": app_id,
                "status": code,
                "app_spec_digest": canonical_sha256(clean),
                **{k: clean.get(k) for k in fields},
            }
            if isinstance(clean.get("image"), str) and clean["image"]:
                app_images.add(clean["image"])
        else:
            apps[tier] = {
                "tier": tier,
                "app_id": app_id,
                "status": code,
                "error": clean,
            }
    return apps, app_images


async def run_readonly_stage(
    ctx: ProbeContext,
    eihealth: EiHealthProbeClient,
    obs_client: ObsProbeClient,
) -> dict[str, Any]:
    """Execute Phase 1A purely read-only EIHealth and OBS inspection."""
    proj_status, proj_body = await eihealth.request_json("GET", "")
    proj_keys = (
        "id",
        "name",
        "role",
        "status",
        "is_core",
        "size",
        "storage_quota",
        "storage_tenant",
        "create_time",
        "update_time",
    )
    proj_summary = (
        {k: proj_body.get(k) for k in proj_keys}
        if proj_status == 200 and isinstance(proj_body, Mapping)
        else proj_body
    )
    apps, app_images = await _collect_apps(ctx, eihealth)
    prefixes: dict[str, Any] = {}
    manifest_map: dict[str, str] = {}
    for prefix in READONLY_OBS_PREFIXES:
        res = obs_client.hash_prefix(prefix)
        prefixes[prefix] = res
        for obj in res["objects"]:
            if obj.get("sha256"):
                manifest_map[str(obj["key"])] = str(obj["sha256"])
    return {
        "eihealth": {
            "project": {
                "status": proj_status,
                "summary": scrub_value(proj_summary, ctx.secret_markers),
            },
            "apps": apps,
            "images": await _collect_image_tags(
                eihealth, app_images, ctx.secret_markers
            ),
            "historical_jobs": await _inspect_historical_jobs(
                eihealth, ctx.secret_markers
            ),
        },
        "obs": {
            "bucket": obs_client.bucket_readonly_checks(),
            "prefixes": prefixes,
            "runtime_manifest_digest": canonical_sha256(manifest_map),
            "launcher_script": obs_client.read_scrubbed_script(
                LAUNCHER_SCRIPT_KEY
            ),
        },
    }


def run_obs_pfs_probe(
    obs_client: ObsProbeClient, nonce: str
) -> dict[str, Any]:
    """Run G0 #7 OBS PFS conditional-put, version, and mtime probe."""
    key = f"{PROBE_PREFIX_ROOT}/{nonce}/pfs_probe.txt"
    put_v1 = obs_client.put_probe_bytes(key, nonce, b"probe-v1")
    meta_v1 = obs_client.get_object_metadata(key)
    put_v2 = obs_client.put_probe_bytes(
        key, nonce, b"probe-v2", if_none_match=True
    )
    read_status, read_bytes, read_headers = obs_client.read_object_bytes(key)
    del_res = obs_client.delete_probe_key(key, nonce)
    post_meta = obs_client.get_object_metadata(key)
    decoded = read_bytes.decode("utf-8", errors="replace")
    return {
        "probe_key": key,
        "put_v1": put_v1,
        "metadata_v1": meta_v1,
        "put_v2_if_none_match_star": put_v2,
        "readback_after_v2": {
            "status": read_status,
            "content": decoded,
            "last_modified": read_headers.get("last-modified"),
            "etag": read_headers.get("etag"),
            "version_id": read_headers.get("x-obs-version-id"),
        },
        "if_none_match_honored": (
            put_v2.get("status") == 412 and decoded == "probe-v1"
        ),
        "silent_overwrite_observed": (
            put_v2.get("status") in {200, 201} and decoded == "probe-v2"
        ),
        "delete_result": del_res,
        "post_delete_metadata_status": post_meta.get("status"),
    }


__all__ = [
    "EiHealthProbeClient",
    "ObsProbeClient",
    "extract_instance_names",
    "run_obs_pfs_probe",
    "run_readonly_stage",
]

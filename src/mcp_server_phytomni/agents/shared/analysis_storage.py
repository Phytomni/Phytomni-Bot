# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Storage helpers for Analyst-backed analysis workflows.

Exports metadata data-list lookup and output-directory builders. Directory
helpers prefer obsfs paths and use the process-owned OBS runtime when the
mount is unavailable.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Mapping
from typing import Any

from ...common.prompts import file_cache_fingerprint
from ...common.relay_client import current_relay_client
from ...config.data_loaders import load_species_data
from ...config.defaults import AnalystConfig
from ...config.relay_mode import relay_mode_enabled
from ...contracts.genome_execution import ExecutionIsolationProfile
from ...runtime.genome_execution._platform_config import (
    resolve_isolation_profile,
)
from ...runtime.genome_execution.coordinator import (
    PrebindRequiredError,
)
from ...runtime.genome_execution.platform import (
    PlatformPrebindError,
    PrebindProof,
    get_default_authority,
    verify_prebind_proof,
)
from ...runtime.genome_execution.three_repo_runtime import (
    ThreeRepoRuntimeError,
    build_three_repo_workspace_layout,
    validate_three_repo_paths,
)
from ...runtime.outbound import (
    ObsProfileName,
    current_outbound_runtime,
)
from ...storage.obs_storage import (
    DEFAULT_OBSFS_MOUNT_ROOT,
    obs_path_from_key,
    obsfs_bucket_available,
    obsfs_path_for,
)
from ...storage.path_policy import (
    RunIdentity,
    StartKey,
    private_workspace_root_key,
    shared_job_output_key,
    shared_output_key,
    task_output_key,
)

__all__ = [
    "ANALYSIS_DATA_LIST_MAP",
    "create_output_dir",
    "ensure_run_output_dir",
    "get_data_list",
    "resolve_data_list_key",
]

logger = logging.getLogger(__name__)

ANALYST_CONFIG = AnalystConfig()


def get_data_list(
    data_file: str, analysis_type: str, species: str
) -> dict[str, Any]:
    """Return configured data files for one analysis type and species.

    Args:
        data_file: JSON metadata file containing analysis data lists.
        analysis_type: Analysis type key to select from the metadata.
        species: Species key to select within the analysis type.

    Returns:
        Mapping of OBS data-file paths to their natural-language
        descriptions for the requested analysis and species. For analyses
        that subdivide species into subgroups (e.g.
        ``gene_expression_analysis`` with cultivars/tissues/treatments)
        some values are themselves ``Dict[str, str]`` of file paths to
        descriptions, so the value type is widened to ``Any``.

    Raises:
        FileNotFoundError: If ``data_file`` cannot be read.
        KeyError: If the analysis type or species is missing.
    """
    try:
        cache_path, mtime_ns, size = file_cache_fingerprint(data_file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Data file not found: {data_file}") from exc
    return _get_data_list_cached(
        cache_path,
        analysis_type,
        species,
        mtime_ns,
        size,
    )


def _get_data_list_cached(
    data_file: str,
    analysis_type: str,
    species: str,
    mtime_ns: int,
    size: int,
) -> dict[str, Any]:
    """Select a data list from cached static species metadata."""
    del mtime_ns, size
    data = load_species_data(data_file)
    try:
        analysis_data_list = data[analysis_type]
    except KeyError as exc:
        raise KeyError(f"Analysis type not found: {analysis_type}") from exc
    try:
        data_list = analysis_data_list[species]
    except KeyError as exc:
        raise KeyError(f"Species not found: {species}") from exc
    return data_list


ANALYSIS_DATA_LIST_MAP: dict[str, str] = {
    "haplotypes_analysis": "haplotypes_analysis",
    "fst_analysis": "fst_analysis",
    "enrichment_analysis": "enrichment_analysis",
    "gene_expression_tissues": "gene_expression_analysis/tissues",
    "gene_expression_cultivars": "gene_expression_analysis/cultivars",
    "gene_expression_genotypes": "gene_expression_analysis/genotypes",
    "gene_expression_treatments": "gene_expression_analysis/treatments",
    "single_cell_analysis": "single_cell_analysis",
    "smep_analysis": "promoter_analysis",
    "smoc_analysis": "promoter_analysis",
    # Producer-extracted type whose prepared data lives under a
    # DIFFERENT key: the analysis_type identity stays
    # "protein_structure_analysis" (request dict / target-file map /
    # summary loader) but species_data_list.json keys it under
    # "structure_analysis".
    "protein_structure_analysis": "structure_analysis",
}


def resolve_data_list_key(analysis_type: str) -> str:
    """Map a producer ``analysis_type`` to its species_data_list.json key.

    Identity by default; restores the non-identity translation the
    pre-extraction deep_genome ``ANALYSIS_DATA_LIST_MAP`` performed
    (e.g. ``protein_structure_analysis`` -> ``structure_analysis``).

    The producer dispatch path (``design.agent._submit_design_analysis``)
    has no sub-title handling -- only
    ``deep_genome.dispatch._analysis_prompt_parts`` splits a
    ``"key/subkey"`` data path on ``"/"``. A ``"/"`` in the resolved
    value would make the producer silently fetch the wrong data, so we
    raise instead of returning it.

    Args:
        analysis_type: The producer analysis-type identity.

    Returns:
        The species_data_list.json top-level key to look up.

    Raises:
        ValueError: If the resolved key contains ``"/"`` (a sub-keyed
            data path the producer path cannot index).
    """
    resolved = ANALYSIS_DATA_LIST_MAP.get(analysis_type, analysis_type)
    if "/" in resolved:
        raise ValueError(
            f"resolve_data_list_key: {analysis_type!r} resolves to "
            f"sub-keyed path {resolved!r}; the producer path cannot "
            "index sub-titles."
        )
    return resolved


def _resolve_storage_profile(config: Any, kwargs: Mapping[str, Any]) -> str:
    """Resolve effective storage isolation profile from kwargs or config."""
    explicit = kwargs.get("isolation_profile")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    profile = resolve_isolation_profile(config)
    if profile == ExecutionIsolationProfile.LEGACY.value and bool(
        kwargs.get("isolated_execution")
    ):
        return ExecutionIsolationProfile.FULL_HARD_ISOLATED.value
    return profile


def _is_isolated_storage(config: Any, kwargs: Mapping[str, Any]) -> bool:
    """Return True when storage resolution runs on an isolated path."""
    return (
        _resolve_storage_profile(config, kwargs)
        != ExecutionIsolationProfile.LEGACY.value
    )


def resolve_isolated_start_key(
    proof: object, raw_start: object, *, context: str = "isolated storage"
) -> StartKey:
    """Resolve and cross-check the StartKey for an isolated write."""
    if raw_start is not None and not isinstance(raw_start, StartKey):
        raise PrebindRequiredError(
            "invalid_start_key", f"{context} requires a StartKey instance"
        )
    proof_start = proof.start if isinstance(proof, PrebindProof) else None
    if (
        raw_start is not None
        and proof_start is not None
        and raw_start != proof_start
    ):
        raise PrebindRequiredError(
            "start_key_mismatch",
            f"{context} start_key differs from prebind proof",
        )
    resolved_start = raw_start if raw_start is not None else proof_start
    if resolved_start is None:
        raise PrebindRequiredError(
            "missing_start_key", f"{context} requires a prebound StartKey"
        )
    return resolved_start


def verify_isolated_prebind_proof(
    proof: PrebindProof,
    context: Mapping[str, Any],
    *,
    config: Any,
    now_epoch: int,
    sensitive_config: Any = None,
) -> None:
    """Verify a PrebindProof against explicit or persistent HMAC authority."""
    resolved_auth = context.get("authority") or context.get("genome_authority")
    if resolved_auth is None:
        try:
            resolved_auth = get_default_authority(
                isolated=True,
                config=config,
                sensitive_config=sensitive_config,
            )
        except PlatformPrebindError as exc:
            raise PrebindRequiredError(exc.code, exc.detail) from None
    reasons = verify_prebind_proof(
        proof,
        authority=resolved_auth,
        now=now_epoch,
        expected_owner_scope=context.get("expected_owner_scope"),
    )
    if reasons:
        raise PrebindRequiredError(
            reasons[0], "isolated prebind proof verification failed"
        )


def _resolve_isolated_output_key(kwargs: Mapping[str, Any]) -> str:
    """Resolve per-start private output key for isolated execution."""
    resolved_start = resolve_isolated_start_key(
        kwargs.get("prebind_proof"),
        kwargs.get("start_key"),
        context="isolated storage",
    )
    return f"{private_workspace_root_key(resolved_start)}/out/"


def _reject_legacy_isolated_output_dir(output_dir: str) -> None:
    """Reject reuse of legacy shared ``agent_data/`` or ``shared/`` paths."""
    cleaned = output_dir.replace("\\", "/").strip().lstrip("/").lower()
    normalized = f"/{cleaned}"
    if "/agent_data/" in normalized or "/shared/" in normalized:
        raise PrebindRequiredError(
            "legacy_shared_output_dir",
            "isolated execution cannot reuse legacy shared output paths",
        )


def _verify_storage_guards(config: Any, kwargs: dict[str, Any]) -> None:
    """Enforce prebind and auth-generation checks before isolated writes."""
    isolated = _is_isolated_storage(config, kwargs)
    guard = kwargs.get("prebind_guard")
    if guard is not None:
        ok, code = guard()
        if not ok:
            raise PrebindRequiredError(code or "prebind_guard_rejected")
        return
    if not isolated:
        return
    proof = kwargs.get("prebind_proof")
    if proof is None:
        raise PrebindRequiredError(
            "missing_prebind_proof",
            "isolated storage operation requires verified prebind proof",
        )
    if not isinstance(proof, PrebindProof):
        raise PrebindRequiredError(
            "invalid_prebind_proof",
            "isolated storage requires a verified PrebindProof instance",
        )
    verify_isolated_prebind_proof(
        proof,
        kwargs,
        config=config,
        now_epoch=int(
            kwargs["now_epoch"]
            if kwargs.get("now_epoch") is not None
            else time.time()
        ),
        sensitive_config=kwargs.get("sensitive_config"),
    )


def _create_three_repo_dir_obsfs(
    dir_key: str, bucket_name: str, obsfs_mount_root: str
) -> None:
    _create_output_dir_obsfs(dir_key, bucket_name, obsfs_mount_root)
    marker = obsfs_path_for(dir_key, bucket_name, obsfs_mount_root) / ".keep"
    marker.write_bytes(b"")


async def _precreate_three_repo_dirs(
    work_key: str,
    in_key: str,
    out_key: str,
    bucket_name: str,
    obsfs_mount_root: str,
) -> str:
    """Pre-create ``work/.keep``, ``work/in/.keep``, and ``work/out/.keep``."""
    dir_keys = (work_key, in_key, out_key)
    marker_keys = tuple(f"{key.rstrip('/')}/.keep" for key in dir_keys)
    if relay_mode_enabled():
        client = current_relay_client()
        for marker_key in marker_keys:
            await client.put_obs_object(
                obs_path_from_key(bucket_name, marker_key),
                b"",
                message="Failed to pre-create three-repo workspace marker",
            )
        return obs_path_from_key(bucket_name, out_key).rstrip("/")
    try:
        for dir_key in dir_keys:
            _create_three_repo_dir_obsfs(
                dir_key, bucket_name, obsfs_mount_root
            )
        return obs_path_from_key(bucket_name, out_key).rstrip("/")
    except OSError as exc:
        runtime = current_outbound_runtime().obs
        if runtime is None:
            raise OSError("OBS runtime is unavailable") from exc
        for marker_key in marker_keys:
            await runtime.run(
                ObsProfileName.PRIMARY,
                functools.partial(
                    _create_output_dir_sdk,
                    output_dir=marker_key,
                    bucket_name=bucket_name,
                ),
            )
        return obs_path_from_key(bucket_name, out_key).rstrip("/")


async def _create_three_repo_output_dir(
    kwargs: Mapping[str, Any], bucket_name: str, obsfs_mount_root: str
) -> str:
    resolved_start = resolve_isolated_start_key(
        kwargs.get("prebind_proof"),
        kwargs.get("start_key"),
        context="three-repo storage",
    )
    layout = build_three_repo_workspace_layout(
        resolved_start, bucket_name=bucket_name
    )
    return await _precreate_three_repo_dirs(
        layout.work_key,
        layout.in_key,
        layout.out_key,
        bucket_name,
        obsfs_mount_root,
    )


async def create_output_dir(user_id: str, task: str, **kwargs: Any) -> str:
    """Create a unique OBS output directory for analysis tasks.

    Args:
        user_id: User id used in the generated run-scoped path.
        task: Task label used as the output directory scope.
        **kwargs: Optional OBS credentials, endpoint, bucket,
            obsfs_mount_root, run_identity, and fingerprint overrides.
            When ``fingerprint`` and ``job_id`` are supplied the output
            dir is one isolated public-data job. A fingerprint alone
            keeps the historical DeepGenome shared dump.

    Returns:
        OBS path for the created output directory.

    Raises:
        OSError: If both obsfs creation and OBS SDK fallback fail.
    """
    cfg = kwargs.get("config", ANALYST_CONFIG)
    _verify_storage_guards(cfg, kwargs)
    profile = _resolve_storage_profile(cfg, kwargs)
    bucket_name = kwargs.get(
        "bucket_name", getattr(cfg, "BUCKET_NAME", ANALYST_CONFIG.BUCKET_NAME)
    )
    obsfs_mount_root = kwargs.get(
        "obsfs_mount_root",
        DEFAULT_OBSFS_MOUNT_ROOT,
    )
    if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        return await _create_three_repo_output_dir(
            kwargs, bucket_name, obsfs_mount_root
        )
    run_identity = kwargs.get("run_identity")
    if not isinstance(run_identity, RunIdentity):
        run_identity = RunIdentity.create(user_id=user_id, scope=task)
    if profile != ExecutionIsolationProfile.LEGACY.value:
        output_dir = _resolve_isolated_output_key(kwargs)
    else:
        fingerprint = kwargs.get("fingerprint")
        job_id = kwargs.get("job_id")
        if fingerprint and job_id:
            output_dir = shared_job_output_key(str(fingerprint), str(job_id))
        elif fingerprint:
            output_dir = shared_output_key(fingerprint)
        else:
            output_dir = task_output_key(run_identity, task)
    if relay_mode_enabled():
        # OBS has a flat namespace, so the zero-byte directory marker is
        # cosmetic: the remote analysis platform creates the path when it
        # writes results there. A relay child (no operator OBS creds)
        # therefore returns the run-scoped path without minting a marker,
        # avoiding a relay round trip on every analysis submit.
        return obs_path_from_key(bucket_name, output_dir)
    try:
        _create_output_dir_obsfs(
            output_dir,
            bucket_name,
            obsfs_mount_root,
        )
        return obs_path_from_key(bucket_name, output_dir)
    except OSError as exc:
        runtime = current_outbound_runtime().obs
        if runtime is None:
            raise OSError("OBS runtime is unavailable") from exc
        return await runtime.run(
            ObsProfileName.PRIMARY,
            lambda client: _create_output_dir_sdk(
                client,
                output_dir,
                bucket_name,
            ),
        )


async def ensure_run_output_dir(
    config: Any,
    task: str,
    run_identity: RunIdentity,
    output_dir: str | None = None,
    **kwargs: Any,
) -> str:
    """Return an existing output dir or create one under a run identity.

    Args:
        config: Public config object with OBS endpoint and bucket fields.
        task: Task label used as the output directory scope.
        run_identity: Run identity used for path construction.
        output_dir: Existing output directory to reuse when provided.
        **kwargs: Optional ``fingerprint`` / ``job_id`` forwarded to
            ``create_output_dir``. A fingerprint alone keeps the
            DeepGenome shared dump; fingerprint plus job id isolates
            one public-data EI job.

    Returns:
        Existing ``output_dir`` or a newly created OBS output directory.

    Raises:
        OSError: If output directory creation fails.
    """
    _verify_storage_guards(config, kwargs)
    profile = _resolve_storage_profile(config, kwargs)
    isolated = profile != ExecutionIsolationProfile.LEGACY.value
    if output_dir:
        if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
            resolved_start = resolve_isolated_start_key(
                kwargs.get("prebind_proof"),
                kwargs.get("start_key"),
                context="three-repo storage",
            )
            layout = build_three_repo_workspace_layout(
                resolved_start, bucket_name=config.BUCKET_NAME
            )
            try:
                validate_three_repo_paths(
                    working_dir=layout.working_dir_obs_path,
                    output_dir=output_dir,
                    start=resolved_start,
                    bucket_name=config.BUCKET_NAME,
                )
            except ThreeRepoRuntimeError as exc:
                raise PrebindRequiredError(exc.code, exc.detail) from None
        elif isolated:
            _reject_legacy_isolated_output_dir(output_dir)
        return output_dir
    return await create_output_dir(
        user_id=run_identity.user_id,
        task=task,
        config=config,
        bucket_name=config.BUCKET_NAME,
        obsfs_mount_root=kwargs.get(
            "obsfs_mount_root", DEFAULT_OBSFS_MOUNT_ROOT
        ),
        run_identity=run_identity,
        fingerprint=kwargs.get("fingerprint"),
        job_id=kwargs.get("job_id"),
        isolated_execution=isolated,
        isolation_profile=profile,
        start_key=kwargs.get("start_key"),
        prebind_proof=kwargs.get("prebind_proof"),
        prebind_guard=kwargs.get("prebind_guard"),
        authority=kwargs.get("authority"),
        now_epoch=kwargs.get("now_epoch"),
        expected_owner_scope=kwargs.get("expected_owner_scope"),
        sensitive_config=kwargs.get("sensitive_config"),
    )


def _create_output_dir_obsfs(
    output_dir: str,
    bucket_name: str,
    obsfs_mount_root: str,
) -> None:
    """Create an output directory through obsfs."""
    _require_obsfs_bucket(bucket_name, obsfs_mount_root)
    output_path = obsfs_path_for(output_dir, bucket_name, obsfs_mount_root)
    output_path.mkdir(parents=True, exist_ok=True)


def _create_output_dir_sdk(
    obs_client: Any,
    output_dir: str,
    bucket_name: str,
) -> str:
    """Create an output directory through the OBS SDK fallback."""
    try:
        response = obs_client.putContent(
            bucketName=bucket_name,
            objectKey=output_dir,
            content=None,
        )
        status_code = getattr(response, "status", None)
        if status_code is not None and status_code < 300:
            return f"/obs/{bucket_name}/{output_dir}"
        raise OSError(_obs_error_message("Put File Failed", response))
    except Exception as exc:
        logger.exception("OBS upload failed for output dir %s", output_dir)
        raise OSError("upload failed") from exc


def _obs_error_message(message: str, response: Any) -> str:
    """Return a compact OBS response error message."""
    details = {
        "requestId": getattr(response, "requestId", "unknown"),
        "errorCode": getattr(response, "errorCode", "unknown"),
        "errorMessage": getattr(response, "errorMessage", "unknown"),
    }
    return "\n".join(
        [message, *[f"{key}: {value}" for key, value in details.items()]]
    )


def _require_obsfs_bucket(bucket_name: str, obsfs_mount_root: str) -> None:
    """Raise when an obsfs bucket root is not currently available."""
    if not obsfs_bucket_available(bucket_name, obsfs_mount_root):
        raise FileNotFoundError(
            f"OBSFS bucket is not available: {obsfs_mount_root}/{bucket_name}"
        )

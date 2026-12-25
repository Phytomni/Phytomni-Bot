# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""LangGraph node methods for AnalystAgent.

Exports AnalystGraphMixin, which provides the tool-usage retrieval and
task submission nodes used by the AnalystAgent workflow graph. The
parse / data-select / method-retrieve / plan / check / tool-extract
chat sites live as prep + post pairs in ``graph_chat_subgraph`` and
``graph_knowledge_subgraph`` around the shared chat / knowledge mounts.
"""

from __future__ import annotations

import datetime
import logging
import time
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

import yaml
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from ...auth.iam import get_token
from ...common.http import (
    JsonPostRequest,
    JsonPostRetry,
    request_response_with_retries,
)
from ...common.prompts import get_prompt
from ...common.relay_client import RelayRequestOptions, current_relay_client
from ...config.relay_mode import relay_mode_enabled
from ...runtime.artifact_roles import append_artifact_manifest_contract
from ...runtime.genome_execution._coordinator_checks import (
    validate_isolated_metadata_destination,
)
from ...runtime.genome_execution.coordinator import (
    CoordinatorError,
    FinalBindingContext,
    PrebindRequiredError,
    verify_final_binding,
)
from ...runtime.genome_execution.platform import (
    PrebindProof,
    validate_isolated_platform_config,
)
from ...runtime.genome_execution.time_budget import (
    TIMEOUT_PROJECTION_FIELD,
    TimeBudgetError,
    TimeoutProjection,
    ValidationOptions,
    resolve_platform_timeout_policy,
    validate_projected_timeout,
    validate_projection_integrity,
)
from ...runtime.outbound import (
    OutboundPoolName,
    current_outbound_http_client,
)
from ...runtime.provider_instrumentation_v2 import (
    instrument_provider_submission,
)
from ...runtime.result_run_layout import (
    result_child_output_dir,
    result_run_root_from_child,
    reusable_caller_output_dir,
)
from ...storage.path_policy import RunIdentity
from ..knowledge.retrieval import retrieve
from ..shared.analysis_storage import (
    ensure_run_output_dir,
    verify_isolated_prebind_proof,
)
from ._isolated_submit import (
    acquire_relay_prebind_if_needed,
    build_relay_submit_headers,
    resolve_isolated_meta_keys,
    resolve_isolated_working_dir,
    verify_relay_prebound_proof,
)
from .model_yaml import build_isolated_model_yaml, build_model_yaml
from .storage import upload_analyst_agents_content

_PRIVATE_INPUT_MARKERS = ("/uploads/", "/user_data/")


def _has_private_user_inputs(state: Mapping[str, Any]) -> bool:
    """Return True when the submit references a user-owned upload path."""
    refs: list[str] = []
    obs_file_list = state.get("obs_file_list") or []
    if isinstance(obs_file_list, (list, tuple)):
        refs.extend(str(item) for item in obs_file_list)
    data_list = state.get("data_list") or {}
    if isinstance(data_list, Mapping):
        refs.extend(str(key) for key in data_list)
    return any(
        marker in ref.replace("\\", "/")
        for ref in refs
        for marker in _PRIVATE_INPUT_MARKERS
    )


def _public_job_allocation(
    state: Mapping[str, Any],
    run_identity: RunIdentity,
) -> tuple[str | None, str | None]:
    """Return fingerprint/job ids for a public-data cache write.

    User uploads stay on the caller-owned run path. Public catalog
    inputs keep the fingerprint cache key but isolate each EI job.
    """
    fingerprint = str(state.get("input_fingerprint") or "")
    if not fingerprint or _has_private_user_inputs(state):
        return None, None
    return fingerprint, run_identity.run_id


if TYPE_CHECKING:
    from .agent import AnalystAgentsState
else:
    AnalystAgentsState = dict[str, Any]

logger = logging.getLogger(__name__)


class LiteralString(str):
    """``str`` subclass marker used to render YAML scalars in literal
    block style (``|``) instead of single-line quoted form."""


class CustomDumper(yaml.SafeDumper):
    """Project YAML dumper that registers the :class:`LiteralString`
    representer below so analyst task config emits multi-line fields
    (``goal_description`` / ``meta`` / ``json_output_format``) in
    block-scalar style for analyst-backend readability."""


def literal_str_representer(dumper, data):
    """Render a :class:`LiteralString` as a YAML block scalar (``|``).

    Used by :class:`CustomDumper`; surfacing it as a free function
    keeps the representer registration line a one-liner.
    """
    return dumper.represent_scalar(
        "tag:yaml.org,2002:str", str(data), style="|"
    )


CustomDumper.add_representer(LiteralString, literal_str_representer)


class AnalystGraphMixin:
    """Tool-usage retrieval and task submission nodes for AnalystAgent.
    The nodes keep their shared submission context on the consuming agent."""

    async def tool_retrieve_node(self: Any, state: AnalystAgentsState) -> dict:
        """Retrieve usage instructions for the extracted tools.

        This node queries the knowledge base for documentation, usage examples,
        and instructions for each tool extracted from the plan. The retrieved
        information is formatted and combined into tool_usages for the
        executor.

        Args:
            state: The current workflow state containing extracted_tools.

        Returns:
            A dictionary containing the tool_usages string with all retrieved
            documentation.
        """
        tools = state.get("extracted_tools", [])
        tool_usages = ""
        for tool in tools:
            tool_usages += f"[{tool} Usage START]\n"
            tool_usage_info = await retrieve(
                user_query=tool,
                role="tool",
                limit=self.analyst_config.TOOL_PAGE_SIZE,
                config=self.analyst_config,
            )
            for doc in tool_usage_info["doc_list"]:
                tool_usages += f"{doc['content']}\n"
            tool_usages += f"[{tool} Usage END]\n\n\n"
        logger.debug("Tools usage: %s", tool_usages)
        return {"tool_usages": tool_usages}

    async def submit_node(self: Any, state: AnalystAgentsState):
        """Prepare and submit the analysis task to the computation platform.

        This node constructs the job payload including the analysis plan,
        selected data files, and tool usage instructions. It creates an
        output directory, uploads the metadata to OBS, and submits the job
        to the analysis platform.

        Args:
            state: The current workflow state containing goal_description,
                   data_list, output_dir, plan, tool_usages, and
                   compute_resource.

        Returns:
            A dictionary containing task_id, task_status, job_name, and
            output_dir.

        Raises:
            McpError: If task submission fails after all retries.
        """
        cfg = getattr(self, "analyst_config", None)
        isolated = _is_isolated_state(cfg, state)
        effective_state = cast(
            AnalystAgentsState,
            await acquire_relay_prebind_if_needed(
                cfg,
                state,
                isolated=isolated,
                relay_mode=relay_mode_enabled(),
                relay_client_fn=current_relay_client,
            ),
        )
        _enforce_state_prebind(
            cfg,
            effective_state,
            sensitive_config=getattr(self, "sensitive_config", None),
        )
        run_identity = self._submit_run_identity()
        output_dir = await self._submit_output_dir(
            effective_state, run_identity
        )
        obs_task_path, obs_model_path = await self._upload_submit_meta(
            effective_state,
            output_dir,
            run_identity,
        )
        job_headers = await self._submit_headers()
        job_name, job_data = self._submit_job_data(
            effective_state,
            obs_task_path,
            obs_model_path,
        )
        return await instrument_provider_submission(
            provider_kind="analysis_task_platform",
            operation_key="remote.analysis",
            call=lambda: self._post_submit_job(
                job_headers,
                job_data,
                job_name,
                output_dir,
                research_grant_sidecar=effective_state.get(
                    "research_grant_sidecar"
                ),
                genome_final_binding=effective_state.get(
                    "genome_final_binding"
                ),
                genome_prebind_proof=effective_state.get(
                    "genome_prebind_proof"
                ),
                auth_generation=effective_state.get("auth_generation"),
                expected_auth_generation=effective_state.get(
                    "expected_auth_generation"
                ),
                maintenance_generation=effective_state.get(
                    "maintenance_generation"
                ),
                expected_maintenance_generation=effective_state.get(
                    "expected_maintenance_generation"
                ),
                expected_owner_scope=effective_state.get(
                    "expected_owner_scope"
                ),
                relay_prebound=bool(effective_state.get("_relay_prebound")),
                timeout_projection=effective_state.get(
                    TIMEOUT_PROJECTION_FIELD
                ),
                isolated_execution=isolated,
            ),
            identity_from_result=lambda value: str(value.get("task_id") or ""),
            max_attempts=1,
        )

    def _submit_run_identity(self: Any) -> RunIdentity:
        """Return the shared run identity for one submit request."""
        return RunIdentity.create(
            user_id=self.analyst_config.USER_ID,
            scope="analysis_agents_task",
        )

    async def _submit_output_dir(
        self: Any,
        state: Mapping[str, Any],
        run_identity: RunIdentity,
    ) -> str:
        """Return an existing or newly created submit output directory."""
        cfg = getattr(self, "analyst_config", None)
        sens = getattr(self, "sensitive_config", None)
        _enforce_state_prebind(cfg, state, sensitive_config=sens)
        output_dir = str(state.get("output_dir") or "")
        default = str(getattr(self.analyst_config, "OUTPUT_DIR", "") or "")
        if state.get("output_dir_is_result_child") is True:
            result_run_root_from_child(output_dir)
            reused = reusable_caller_output_dir(output_dir, default)
            if reused:
                return reused
            output_dir = ""
        if not self.analyst_config.CREATE_DIR:
            return output_dir
        output_dir = reusable_caller_output_dir(output_dir, default)
        run_root = output_dir
        if output_dir:
            with suppress(ValueError):
                run_root = result_run_root_from_child(output_dir)
        fingerprint, job_id = _public_job_allocation(state, run_identity)
        isolated = _is_isolated_state(cfg, state)
        return result_child_output_dir(
            await ensure_run_output_dir(
                self.analyst_config,
                "analysis_agents_task",
                run_identity,
                run_root,
                fingerprint=fingerprint,
                job_id=job_id,
                isolated_execution=isolated,
                start_key=state.get("start_key"),
                prebind_proof=state.get("genome_prebind_proof"),
                prebind_guard=(
                    _build_storage_prebind_guard(
                        cfg, state, sensitive_config=sens
                    )
                    if isolated
                    else None
                ),
            ),
            0,
        )

    async def _upload_submit_meta(
        self: Any,
        state: AnalystAgentsState,
        output_dir: str,
        run_identity: RunIdentity,
    ) -> tuple[str, str]:
        """Upload submit metadata content to OBS storage.

        Returns:
            Tuple of OBS paths ``(task_yaml_path, model_yaml_path)``.
        """
        cfg = getattr(self, "analyst_config", None)
        sens = getattr(self, "sensitive_config", None)
        _enforce_state_prebind(cfg, state, sensitive_config=sens)
        isolated = _is_isolated_state(cfg, state)
        state_map: Mapping[str, Any] = state
        task_key, model_key = resolve_isolated_meta_keys(
            run_identity, state_map, isolated=isolated
        )
        if isolated:
            _validate_isolated_meta_paths(state_map, task_key, model_key)
        task_path = await upload_analyst_agents_content(
            content=self._submit_payload(state, output_dir),
            object_name="task.yaml",
            object_key=task_key,
            bucket_name=self.analyst_config.BUCKET_NAME,
        )
        iso_model = state.get("isolated_model_config")
        if iso_model is not None or isolated:
            model_content = _build_isolated_model_payload(
                self.sensitive_config,
                self.analyst_config,
                iso_model,
                state_map,
            )
        else:
            model_content = self._submit_coder_payload()
        model_path = await upload_analyst_agents_content(
            content=model_content,
            object_name="model.yaml",
            object_key=model_key,
            bucket_name=self.analyst_config.BUCKET_NAME,
        )
        return (task_path, model_path)

    def _submit_payload(
        self: Any,
        state: AnalystAgentsState,
        output_dir: str,
    ) -> str:
        """Build the metadata payload consumed by the compute task."""
        json_format = get_prompt(
            self.analyst_config.PROMPT_FILE, "user/analysis_output_format"
        )
        cfg = getattr(self, "analyst_config", None)
        isolated = _is_isolated_state(cfg, state)
        working_dir = resolve_isolated_working_dir(
            cfg, state, isolated=isolated
        )
        task_config_dict = {
            "json_output_format": LiteralString(json_format.strip()),
            "goal_description": LiteralString(
                state.get("goal_description", "").strip()
            ),
            "meta": LiteralString(self._submit_meta(state).strip()),
            "data_list": self._processed_data_list(state),
            "output_dir": str(output_dir),
            "working_dir": working_dir,
        }
        task_config = yaml.dump(
            task_config_dict,
            Dumper=CustomDumper,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
        return task_config

    def _submit_coder_payload(self: Any) -> str:
        """Build the coder/embed model YAML payload for the compute task.

        Delegates to :func:`build_model_yaml`, which rewrites the coder /
        embed endpoints to the relay routes in customer relay mode.
        """
        return build_model_yaml(self.sensitive_config, self.analyst_config)

    @staticmethod
    def _processed_data_list(state: AnalystAgentsState) -> list[str]:
        """Normalize OBS URL keys and return a list of YAML-friendly items."""
        processed_data_list: dict[Any, Any] = {}
        for key, value in state.get("data_list", {}).items():
            if isinstance(key, str) and key.startswith("obs://"):
                processed_data_list["/obs/" + key[6:].lstrip("/")] = value
            else:
                processed_data_list[key] = value
        return [
            f"{key}: {value}" for key, value in processed_data_list.items()
        ]

    @staticmethod
    def _submit_meta(state: AnalystAgentsState) -> str:
        """Return the final submit plan and tool usage metadata."""
        preset_plan = state.get("preset_plan")
        plan = preset_plan if preset_plan else state.get("plan", "") or ""
        plan = plan + (
            "\nWrite only under the given output_dir. Do not zip, tar, or "
            "package parent directories. Summarize files created in "
            "output_dir into result_files.json (path to description). "
            "The numeric or textual answer the user asked for must be a "
            "file declared as scientific_text or scientific_report in "
            ".phytomni-artifacts.json."
        )
        return append_artifact_manifest_contract(
            f"  ### EXECUTION PLAN\n{plan}\n\n"
            f"### TOOL USAGE\n{state.get('tool_usages', '')}"
        )

    async def _submit_headers(self: Any) -> dict[str, str]:
        """Return authenticated submit headers (none minted in relay mode)."""
        if relay_mode_enabled():
            return {"Content-Type": "application/json"}
        token = await get_token(
            request_timeout=self.analyst_config.TIMEOUT,
            region=self.analyst_config.ANALYSIS_REGION,
        )
        return {"Content-Type": "application/json", "X-Auth-Token": token}

    def _submit_job_data(
        self: Any,
        state: AnalystAgentsState,
        obs_task_path: str,
        obs_model_path: str,
        *,
        timeout_projection: TimeoutProjection | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Build analysis platform job name and payload."""
        isolated = _is_isolated_state(
            getattr(self, "analyst_config", None), state
        )
        _verify_optional_final_binding(
            state.get("genome_final_binding"),
            isolated=isolated,
            relay_prebound=(
                relay_mode_enabled()
                and bool(state.get("_relay_prebound"))
                and isinstance(state.get("genome_prebind_proof"), PrebindProof)
            ),
        )
        time_stamp = datetime.datetime.now().strftime("%H%M%S-%f")
        job_name = (
            f"{self.analyst_config.TASK_NAME.replace('_', '-')}-{time_stamp}"
        )
        compute_res = state.get(
            "compute_resource", self.analyst_config.COMPUTE_RESOURCE
        )
        resource = self.analyst_config.RESOURCE[compute_res]
        app_binding = (
            {"compute_resource": compute_res}
            if relay_mode_enabled()
            else {"tool_id": self.analyst_config.APP_ID[compute_res]}
        )
        raw_projection = (
            timeout_projection
            if timeout_projection is not None
            else state.get(TIMEOUT_PROJECTION_FIELD)
        )
        timeout_fields: dict[str, Any]
        if raw_projection is None:
            timeout_fields = {
                "timeout": self.analyst_config.ANALYSIS_JOB_TIMEOUT
            }
        else:
            validated = validate_projection_integrity(raw_projection)
            timeout_fields = {
                "timeout": validated.value,
                TIMEOUT_PROJECTION_FIELD: validated.to_dict(),
            }
        payload: dict[str, Any] = {
            "name": job_name,
            **timeout_fields,
            **app_binding,
            "tool_type": "app",
            "tasks": [
                {
                    "task_name": f"analyst-agents-{compute_res}",
                    "display_name": job_name,
                    "inputs": _build_submit_task_inputs(
                        isolated, obs_model_path, obs_task_path
                    ),
                    "resources": {
                        "cpu": f"{resource['cpu']}C",
                        "memory": f"{resource['memory']}G",
                        "cpu_type": "X86",
                    },
                }
            ],
            "automatic": True,
        }
        if isolated:
            payload["automatic"] = False
        return job_name, payload

    async def _post_submit_job(
        self: Any,
        job_headers: dict[str, str],
        job_data: dict[str, Any],
        job_name: str,
        output_dir: str,
        **options: Any,
    ) -> dict[str, Any]:
        """Submit the job payload to the analysis platform with retries.

        A Research grant sidecar is an operator-relay concern only.  It is
        wrapped around the established analysis request after the job YAML
        has been built; direct platform requests and ordinary relay requests
        therefore retain their historical request bytes.
        """
        cfg = getattr(self, "analyst_config", None)
        isolated = bool(
            options.get("isolated_execution")
            or getattr(cfg, "ISOLATED_EXECUTION", False)
            or options.get("genome_final_binding") is not None
        )
        _verify_optional_final_binding(
            options.get("genome_final_binding"),
            isolated=isolated,
            relay_prebound=bool(
                relay_mode_enabled()
                and options.get("relay_prebound")
                and isinstance(
                    options.get("genome_prebind_proof"), PrebindProof
                )
            ),
        )
        if relay_mode_enabled():
            relay_body, relay_options = _build_relay_submit_args(
                cfg, job_data, isolated, options
            )
            payload = await current_relay_client().post_json(
                "analysis/tasks",
                relay_body,
                pool=OutboundPoolName.ANALYSIS_CONTROL,
                options=relay_options,
            )
            logger.info(
                "Submit (relay): job_name=%s task_id=%s output_dir=%s "
                "task_status=RUNNING",
                job_name,
                payload["id"],
                output_dir,
            )
            return {
                "task_id": payload["id"],
                "task_status": "PENDING",
                "job_name": job_name,
                "output_dir": output_dir,
            }
        if isolated and getattr(cfg, "ISOLATED_EXECUTION", False):
            validate_isolated_platform_config(
                cfg,
                sensitive_config=getattr(self, "sensitive_config", None),
                for_relay=False,
            )
        outbound_body = _prepare_direct_analysis_body(
            job_data, self.analyst_config
        )
        response = await request_response_with_retries(
            current_outbound_http_client(OutboundPoolName.ANALYSIS_CONTROL),
            JsonPostRequest(
                url=self.analyst_config.ANALYSIS_URL,
                headers=job_headers,
                json_body=outbound_body,
            ),
            JsonPostRetry(
                timeout=self.analyst_config.TIMEOUT,
                max_retries=0,
                retriable_codes=self.analyst_config.RETRIABLE_CODES,
                message="Failed to submit task",
            ),
        )
        if response is not None and response.status_code == 201:
            payload = response.json()
            logger.info(
                "Submit: job_name=%s task_id=%s output_dir=%s "
                "task_status=RUNNING",
                job_name,
                payload["id"],
                output_dir,
            )
            return {
                "task_id": payload["id"],
                "task_status": "PENDING",
                "job_name": job_name,
                "output_dir": output_dir,
            }

        raise McpError(
            ErrorData(
                code=INTERNAL_ERROR, message="Submission failed after retries"
            )
        )


def _build_relay_submit_args(
    config: Any,
    job_data: dict[str, Any],
    isolated: bool,
    options: Mapping[str, Any],
) -> tuple[dict[str, Any], RelayRequestOptions]:
    """Build Relay analysis submission body and request options."""
    relay_body = _relay_analysis_body(
        job_data, options.get("research_grant_sidecar")
    )
    extra_headers = (
        build_relay_submit_headers(config, options, job_data)
        if isolated
        else None
    )
    return (
        relay_body,
        RelayRequestOptions(
            message="Failed to submit task",
            extra_headers=extra_headers,
            max_retries=0,
        ),
    )


def _validate_isolated_meta_paths(
    state: Mapping[str, Any], task_key: str, model_key: str
) -> None:
    raw_meta_dest = state.get("metadata_destination")
    meta_dest = str(raw_meta_dest) if raw_meta_dest is not None else None
    for dest in (meta_dest, task_key, model_key):
        dest_errs = validate_isolated_metadata_destination(dest)
        if dest_errs:
            raise PrebindRequiredError(
                dest_errs[0],
                "isolated metadata destination rejected",
            )


def _build_submit_task_inputs(
    isolated: bool, obs_model_path: str, obs_task_path: str
) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    if not isolated:
        inputs.append(
            {
                "name": "obs-mount",
                "type": "DIRECTORY",
                "values": ["phytomni:/agent_data/"],
            }
        )
    inputs.extend(
        [
            {
                "name": "config-file",
                "type": "FILE",
                "values": [obs_model_path],
            },
            {
                "name": "task-yaml",
                "type": "FILE",
                "values": [obs_task_path],
            },
        ]
    )
    return inputs


def _build_isolated_model_payload(
    sensitive_config: Any,
    analyst_config: Any,
    iso_model: Any,
    state_map: Mapping[str, Any],
) -> str:
    raw_now = state_map.get("now_epoch")
    return build_isolated_model_yaml(
        sensitive_config,
        analyst_config,
        capability_refs=(
            getattr(iso_model, "credential_refs", ())
            if iso_model is not None
            else ()
        ),
        model_params=(
            getattr(iso_model, "parameters", None)
            if iso_model is not None
            else None
        ),
        grants=(
            getattr(iso_model, "grants", ()) if iso_model is not None else ()
        ),
        now=int(raw_now) if raw_now is not None else None,
    )


def _is_isolated_state(config: Any, state: Mapping[str, Any]) -> bool:
    """Return True when the submit runs on the isolated execution path."""
    return bool(
        state.get("isolated_execution")
        or state.get("genome_prebind_proof") is not None
        or state.get("genome_final_binding") is not None
        or getattr(config, "ISOLATED_EXECUTION", False)
    )


def _build_storage_prebind_guard(
    config: Any,
    state: Mapping[str, Any],
    *,
    sensitive_config: Any = None,
) -> Any:
    """Return a zero-arg guard rechecking prebind and generation on write."""

    def _guard() -> tuple[bool, str]:
        try:
            _enforce_state_prebind(
                config, state, sensitive_config=sensitive_config
            )
        except CoordinatorError as exc:
            return False, exc.code
        return True, "ok"

    return _guard


def _enforce_state_prebind(
    config: Any,
    state: Mapping[str, Any],
    *,
    sensitive_config: Any = None,
) -> None:
    """Require valid prebind and auth generation before isolated writes."""
    if not _is_isolated_state(config, state):
        return
    proof = state.get("genome_prebind_proof")
    if proof is None:
        raise PrebindRequiredError(
            "missing_prebind_proof",
            "isolated submit requires verified prebind proof before writes",
        )
    if not isinstance(proof, PrebindProof):
        raise PrebindRequiredError(
            "invalid_prebind_proof",
            "isolated submit requires a verified PrebindProof instance",
        )
    now_epoch = int(
        state["now_epoch"]
        if state.get("now_epoch") is not None
        else _direct_now_epoch()
    )
    explicit_authority = state.get("genome_authority")
    if (
        explicit_authority is None
        and relay_mode_enabled()
        and bool(state.get("_relay_prebound"))
    ):
        verify_relay_prebound_proof(proof, state, now_epoch)
    else:
        verify_isolated_prebind_proof(
            proof,
            state,
            config=config,
            now_epoch=now_epoch,
            sensitive_config=sensitive_config,
        )
    expected_gen = state.get("expected_auth_generation")
    current_gen = state.get("auth_generation")
    if expected_gen is None or current_gen is None:
        raise PrebindRequiredError(
            "missing_auth_generation",
            "isolated submit requires expected and current auth generation",
        )
    if int(current_gen) != int(expected_gen):
        raise PrebindRequiredError(
            "auth_generation_drifted",
            "authorization generation drifted before submit side effect",
        )
    exp_maint = state.get("expected_maintenance_generation")
    cur_maint = state.get("maintenance_generation")
    if (
        exp_maint is not None
        and cur_maint is not None
        and int(cur_maint) != int(exp_maint)
    ):
        raise PrebindRequiredError(
            "maintenance_generation_drifted",
            "maintenance generation drifted before submit side effect",
        )


def _verify_optional_final_binding(
    binding: Any,
    *,
    isolated: bool = False,
    relay_prebound: bool = False,
) -> None:
    """Re-verify final binding when supplied or required in isolated mode."""
    if binding is None:
        if isolated and not relay_prebound:
            raise PrebindRequiredError(
                "missing_final_binding",
                "isolated submit requires verified final binding",
            )
        return
    if not isinstance(binding, FinalBindingContext):
        raise PrebindRequiredError(
            "invalid_final_binding",
            "final binding must be a FinalBindingContext instance",
        )
    ok, reasons = verify_final_binding(binding)
    if not ok:
        raise CoordinatorError(
            reasons[0] if reasons else "final_binding_rejected",
            "final dispatch binding verification failed",
            status_code=409,
        )


def _direct_now_epoch() -> int:
    """Return current integer UTC epoch seconds for direct submit checks."""
    return int(time.time())


def _prepare_direct_analysis_body(
    job_data: dict[str, Any], config: Any
) -> dict[str, Any]:
    """Validate and strip an optional timeout projection before direct send."""
    if TIMEOUT_PROJECTION_FIELD not in job_data:
        return job_data
    outbound = dict(job_data)
    raw_projection = outbound.pop(TIMEOUT_PROJECTION_FIELD)
    if "timeout" not in outbound or outbound["timeout"] is None:
        raise TimeBudgetError(
            "missing_timeout_value", "explicit payload timeout required"
        )
    expected_unit, max_cap = resolve_platform_timeout_policy(config)
    validate_projected_timeout(
        raw_projection,
        ValidationOptions(
            now=_direct_now_epoch(),
            expected_unit=expected_unit,
            max_cap_value=max_cap,
            payload_timeout=outbound["timeout"],
        ),
    )
    return outbound


def _relay_analysis_body(
    job_data: dict[str, Any], sidecar: Any
) -> dict[str, Any]:
    """Return the raw Analyst body or a validated private grant envelope."""
    if sidecar is None:
        return job_data
    if not isinstance(sidecar, Mapping):
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="invalid research grant")
        )
    schema_version = sidecar.get("schema_version")
    parent_run_id = sidecar.get("parent_run_id")
    execution_fingerprint = sidecar.get("execution_fingerprint")
    objects = sidecar.get("objects")
    if not _valid_sidecar_header(
        schema_version, parent_run_id, execution_fingerprint, objects
    ):
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="invalid research grant")
        )
    safe_objects: list[dict[str, str]] = []
    sidecar_objects = cast(tuple[Any, ...] | list[Any], objects)
    for item in sidecar_objects:
        if not isinstance(item, Mapping):
            raise McpError(
                ErrorData(
                    code=INTERNAL_ERROR, message="invalid research grant"
                )
            )
        values = {
            key: item.get(key)
            for key in (
                "dataset_id",
                "exact_reference",
                "grant_id",
                "snapshot_digest",
            )
        }
        if not all(
            isinstance(value, str) and value for value in values.values()
        ):
            raise McpError(
                ErrorData(
                    code=INTERNAL_ERROR, message="invalid research grant"
                )
            )
        safe_objects.append({key: cast(str, values[key]) for key in values})
    return {
        "analysis_request": job_data,
        "research_input_grants": {
            "schema_version": 1,
            "parent_run_id": parent_run_id,
            "execution_fingerprint": execution_fingerprint,
            "objects": safe_objects,
        },
    }


def _valid_sidecar_header(
    schema_version: Any,
    parent_run_id: Any,
    execution_fingerprint: Any,
    objects: Any,
) -> bool:
    """Check the envelope fields before inspecting private object values."""
    return (
        schema_version == 1
        and isinstance(parent_run_id, str)
        and bool(parent_run_id)
        and isinstance(execution_fingerprint, str)
        and bool(execution_fingerprint)
        and isinstance(objects, (tuple, list))
        and bool(objects)
    )

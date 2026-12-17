# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""LangGraph agents for plant gene network analysis workflows.

This module exposes `GeneNetworkState`, `GeneNetworkAgents`, and
`network_analysis`. It prepares trait-associated network tasks, dispatches
them through AnalystAgent, and returns submitted task metadata.
"""

import hashlib
import json
import logging
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import (
    Annotated,
    Any,
    Final,
)

from langgraph.checkpoint.base import BaseCheckpointSaver

from ...common.prompts import get_prompt
from ...config.defaults import GeneNetworkConfig, resolve_compute_resource
from ...config.settings import SensitiveConfig, get_sensitive_config
from ...graphs.analyst_dispatch_adapters import submit_analyst_via_subgraph
from ...runtime.artifact_roles import append_artifact_manifest_contract
from ...runtime.langgraph_runner import ensure_checkpointer
from ...runtime.locale import SupportedLocale
from ...runtime.result_run_layout import (
    result_child_output_dir,
    reusable_caller_output_dir,
)
from ...runtime.submission_outcome import (
    AcceptedSubmission,
    RejectedSubmission,
    SubmissionOutcome,
    classify_submissions,
    rejected_child_record,
    rejected_submissions_from_state,
)
from ...storage.path_policy import RunIdentity
from ..analyst.agent import (
    ANALYST_CONFIG_FIELD_MAP,
    AnalystAgent,
)
from ..shared.analysis import (
    AnalysisAgentCacheSpec,
    AnalysisCaptureSpec,
    AnalysisStateSpec,
    capture_dispatched_analysis,
    finalize_analysis_submission,
    get_configured_analysis_agent,
    route_analysis_tasks,
    run_analysis_graph,
)
from ..shared.analysis_storage import create_output_dir, get_data_list
from ..shared.options import resolve_agent_locale
from ..shared.parallel_dispatch import (
    ParallelDispatchSpec,
    ParallelDispatchState,
    build_parallel_dispatch_graph,
)
from ..shared.remote_analysis import (
    REMOTE_SUBMISSION_ERRORS,
    accepted_submission,
    rejected_submission,
)
from .public_trace import (
    publish_gene_network_target_validation,
    publish_gene_network_workflow_selection,
)

logger = logging.getLogger(__name__)

GENE_NETWORK_CONFIG = GeneNetworkConfig()
GENE_NETWORK_CONFIG_FIELD_MAP = {
    **ANALYST_CONFIG_FIELD_MAP,
    "deepgenome_data": "DEEPGENOME_DATA",
}
GENE_NETWORK_TEMPLATE_PATHS = {
    "gene_network_analysis": (
        "user/gene_network_analysis",
        "user/gene_network_analysis_meta",
    )
}
NETWORK_CANDIDATE_SNAPSHOT_ROLE = "network_candidate_snapshot"
NETWORK_CANDIDATE_SNAPSHOT_FILENAME = "network_candidate_snapshot.json"
DEFAULT_TOP20_MAX_ROWS: Final[int] = 20
_CANONICAL_ID_HEADER_CANDIDATES: Final[tuple[str, ...]] = (
    "canonical_gene_id",
    "canonical_id",
)
NETWORK_CANDIDATE_SNAPSHOT_INSTRUCTIONS = """### CANDIDATE SNAPSHOT CONTRACT

Persist the complete pre-cutoff candidate table before applying any top-20
truncation (`scientific_data` in `.phytomni-artifacts.json`). Retain every
candidate row beyond rank 20 and include `source_row_index`, `raw_rank`,
`gene_id`, `entity_id`, `score`, `network_evidence`, `data_version`, and
`source_file_sha256`. When only a truncated top-20 table is available, set
`coverage` to `"partial"` with an explicit `missing_scope_note` instead of
fabricating ranks beyond 20.
"""


def append_network_candidate_snapshot_contract(text: str) -> str:
    """Append the pre-cutoff candidate snapshot contract once to a prompt."""
    if NETWORK_CANDIDATE_SNAPSHOT_INSTRUCTIONS in text:
        return text
    return f"{text.rstrip()}\n\n{NETWORK_CANDIDATE_SNAPSHOT_INSTRUCTIONS}"


def build_network_snapshot_artifact_descriptor(
    snapshot: Mapping[str, Any],
    *,
    name: str = NETWORK_CANDIDATE_SNAPSHOT_FILENAME,
) -> dict[str, Any]:
    """Build a V2-compatible inline JSON artifact descriptor for a snapshot.

    Args:
        snapshot: Serialized pre-cutoff network candidate snapshot mapping.
        name: Bounded filename metadata for the published artifact.

    Returns:
        Artifact descriptor dictionary carrying ``target_kind``, ``role``,
        ``name``, ``media_type``, ``size_bytes``, ``download_ref``, and
        ephemeral ``inline_json`` bytes for V2 runtime target binding.
    """
    payload_bytes = json.dumps(
        dict(snapshot),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload_bytes).hexdigest()[:32]
    target_id = f"artifact-{digest}"
    return {
        "id": target_id,
        "target_kind": "artifact",
        "role": NETWORK_CANDIDATE_SNAPSHOT_ROLE,
        "name": name,
        "media_type": "application/json",
        "size_bytes": len(payload_bytes),
        "download_ref": f"inline-artifact:{target_id}",
        "inline_json": payload_bytes,
    }


def attach_network_snapshot_artifact(
    payload: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a copy of ``payload`` with the snapshot artifact attached.

    Args:
        payload: Agent or chain result dictionary.
        snapshot: Pre-cutoff candidate snapshot dictionary.

    Returns:
        New dictionary with ``execution["artifacts"]`` containing the
        ``network_candidate_snapshot`` descriptor without duplicating entries.
    """
    descriptor = build_network_snapshot_artifact_descriptor(snapshot)
    existing_execution = payload.get("execution")
    execution = (
        dict(existing_execution)
        if isinstance(existing_execution, Mapping)
        else {}
    )
    raw_artifacts = execution.get("artifacts")
    artifacts = (
        [dict(item) for item in raw_artifacts if isinstance(item, Mapping)]
        if isinstance(raw_artifacts, list)
        else []
    )
    if all(item.get("id") != descriptor["id"] for item in artifacts):
        artifacts.append(descriptor)
    execution["artifacts"] = artifacts
    return {**payload, "execution": execution}


def _extract_candidate_snapshot(
    result: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Return a pre-cutoff candidate snapshot from graph result slots."""
    direct = result.get("candidate_snapshot")
    if isinstance(direct, Mapping):
        return direct
    task = result.get("network_task")
    if isinstance(task, Mapping):
        nested = task.get("candidate_snapshot")
        if isinstance(nested, Mapping):
            return nested
    state = result.get("phytomni_state")
    if isinstance(state, Mapping):
        nested = state.get("candidate_snapshot")
        if isinstance(nested, Mapping):
            return nested
    return None


@dataclass(frozen=True, slots=True)
class CandidateSnapshotOptions:
    """Configuration options for pre-cutoff candidate snapshot capture."""

    gene_id_key: str = "gene_id"
    source_file_sha256: str | None = None
    data_version: str | None = None
    full_table: bool | None = None
    alias_map: Mapping[str, str] | None = None
    manual_additions: Sequence[Mapping[str, Any]] | None = None
    max_rows: int = DEFAULT_TOP20_MAX_ROWS


@dataclass(frozen=True, slots=True)
class ManualDecisionContext:
    """Correlation metadata for manual-addition decision events."""

    execution_id: str | None = None
    run_id: str | None = None
    parent_id: str | None = None
    revision: int = 1
    snapshot_sha256: str | None = None


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Encode a mapping as canonical UTF-8 JSON bytes."""
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def compute_snapshot_sha256(snapshot: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of snapshot contents."""
    payload = {k: v for k, v in snapshot.items() if k != "snapshot_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def build_manual_candidate_addition(
    gene_id: str,
    *,
    source: str,
    rationale: str,
    added_at: str | None = None,
) -> dict[str, Any]:
    """Build a manual candidate addition with ``model_raw_rank=None``."""
    clean_gene = gene_id.strip()
    clean_source = source.strip()
    clean_rationale = rationale.strip()
    if not clean_gene or not clean_source or not clean_rationale:
        raise ValueError(
            "manual addition requires non-empty gene_id, source, and rationale"
        )
    if added_at is None:
        timestamp = (
            datetime.now(UTC)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
    else:
        timestamp = added_at.strip()
        if not timestamp:
            raise ValueError("added_at must not be blank")
    return {
        "gene_id": clean_gene,
        "source": clean_source,
        "added_at": timestamp,
        "rationale": clean_rationale,
        "model_raw_rank": None,
    }


def add_manual_candidate(
    snapshot: Mapping[str, Any],
    *,
    gene_id: str,
    source: str,
    rationale: str,
    added_at: str | None = None,
) -> dict[str, Any]:
    """Return a snapshot copy with a manual addition and updated digest."""
    entry = build_manual_candidate_addition(
        gene_id, source=source, rationale=rationale, added_at=added_at
    )
    additions = [
        dict(item)
        for item in snapshot.get("manual_additions", [])
        if isinstance(item, Mapping)
    ]
    additions.append(entry)
    events = [
        dict(item)
        for item in snapshot.get("filter_events", [])
        if isinstance(item, Mapping)
    ]
    next_seq = max(
        (
            int(item["step_seq"])
            for item in events
            if isinstance(item.get("step_seq"), int)
            and not isinstance(item.get("step_seq"), bool)
        ),
        default=0,
    )
    events.append(
        {
            "step_seq": next_seq + 1,
            "stage": "manual_addition",
            "action": "add_manual_candidate",
            "gene_id": entry["gene_id"],
            "entity_id": entry["gene_id"],
            "reason": entry["rationale"],
            "source": entry["source"],
        }
    )
    updated = {
        **snapshot,
        "manual_additions": additions,
        "filter_events": events,
    }
    updated["snapshot_sha256"] = compute_snapshot_sha256(updated)
    return updated


def manual_addition_decision_event_record(
    addition: Mapping[str, Any],
    *,
    context: ManualDecisionContext | None = None,
) -> dict[str, Any]:
    """Build a pure-dict decision-event record for one manual addition."""
    ctx = context or ManualDecisionContext()
    if addition.get("model_raw_rank") is not None:
        raise ValueError("manual addition must keep model_raw_rank as None")
    gene_id = str(addition.get("gene_id") or "").strip()
    source = str(addition.get("source") or "").strip()
    rationale = str(addition.get("rationale") or "").strip()
    added_at = str(addition.get("added_at") or "").strip()
    if not gene_id or not source or not rationale or not added_at:
        raise ValueError("manual addition record is incomplete")
    if ctx.revision < 1:
        raise ValueError("revision must be >= 1")
    digest = hashlib.sha256(
        canonical_json_bytes(
            {
                "gene_id": gene_id,
                "source": source,
                "rationale": rationale,
                "added_at": added_at,
            }
        )
    ).hexdigest()
    evidence_ref: dict[str, Any] = {
        "kind": "network_manual_addition",
        "gene_id": gene_id,
        "source": source,
        "model_raw_rank": None,
    }
    if ctx.snapshot_sha256:
        evidence_ref["snapshot_sha256"] = ctx.snapshot_sha256
    return {
        "decision_id": f"dec-{digest[:24]}",
        "parent_id": ctx.parent_id,
        "revision": ctx.revision,
        "execution_id": ctx.execution_id,
        "run_id": ctx.run_id,
        "operation_id": "",
        "stage": "proposal",
        "actor": "human_override",
        "action": "edit",
        "summary_digest": digest,
        "evidence_refs": [evidence_ref],
        "created_at": added_at,
    }


def order_filter_events(
    filter_events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Sort filter events deterministically by ``step_seq``."""
    normalized: list[dict[str, Any]] = []
    for event in filter_events:
        step_seq = event.get("step_seq")
        if isinstance(step_seq, bool) or not isinstance(step_seq, int):
            raise ValueError("every filter event requires an int step_seq")
        normalized.append(dict(event))
    return sorted(
        normalized,
        key=lambda item: (
            int(item["step_seq"]),
            str(item.get("stage") or ""),
            str(item.get("action") or ""),
            str(item.get("gene_id") or ""),
            str(item.get("entity_id") or ""),
        ),
    )


def _apply_exclude_replay_event(
    event: Mapping[str, Any],
    gene_id: str,
    entity_id: object,
    state: dict[str, Any],
) -> None:
    """Apply an ``exclude`` replay event without dropping canonical genes."""
    selected: list[str] = state["selected_gene_ids"]
    excluded: list[str] = state["excluded_gene_ids"]
    reason = event.get("reason")
    if reason == "duplicate_alias":
        excluded_target = (
            entity_id if isinstance(entity_id, str) and entity_id else gene_id
        )
    else:
        excluded_target = gene_id
        if gene_id in selected:
            selected.remove(gene_id)
    if excluded_target not in excluded:
        excluded.append(excluded_target)
    state["exclusion_reasons"][excluded_target] = (
        str(reason) if reason is not None else None
    )


def _apply_replay_event(
    event: Mapping[str, Any], state: dict[str, Any]
) -> None:
    """Apply one ordered filter event to the replay state."""
    action = str(event.get("action") or "")
    gene_id = event.get("gene_id")
    entity_id = event.get("entity_id")
    if action == "deduplicate_alias":
        if (
            isinstance(entity_id, str)
            and entity_id
            and isinstance(gene_id, str)
            and gene_id
        ):
            state["alias_dedup_map"][entity_id] = gene_id
        return
    if not isinstance(gene_id, str) or not gene_id:
        return
    selected: list[str] = state["selected_gene_ids"]
    excluded: list[str] = state["excluded_gene_ids"]
    if action == "select":
        if gene_id in excluded:
            excluded.remove(gene_id)
        if gene_id not in selected:
            selected.append(gene_id)
    elif action == "exclude":
        _apply_exclude_replay_event(event, gene_id, entity_id, state)
    elif action == "add_manual_candidate":
        if gene_id not in state["manual_gene_ids"]:
            state["manual_gene_ids"].append(gene_id)


def replay_filter_events(
    filter_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay out-of-order ``filter_events`` sorted by ``step_seq``."""
    ordered = order_filter_events(filter_events)
    payload: dict[str, Any] = {
        "ordered_events": ordered,
        "selected_gene_ids": [],
        "excluded_gene_ids": [],
        "exclusion_reasons": {},
        "alias_dedup_map": {},
        "manual_gene_ids": [],
    }
    for event in ordered:
        _apply_replay_event(event, payload)
    digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return {**payload, "replay_sha256": digest}


def first_present(
    row: Mapping[str, Any], candidates: tuple[str, ...]
) -> str | None:
    """Return the first non-empty stripped value across candidate keys."""
    for key in candidates:
        raw = row.get(key)
        if raw is not None and (text := str(raw).strip()):
            return text
    return None


def parse_optional_int(value: str | None, *, minimum: int) -> int | None:
    """Parse an integer string >= ``minimum`` when valid."""
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= minimum else None


def parse_optional_float(value: str | None) -> float | None:
    """Parse a finite float string when valid."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def split_aliases(value: str | None) -> list[str]:
    """Split a delimited alias cell into non-empty tokens."""
    if not value:
        return []
    parts = value.replace(";", ",").replace("|", ",").split(",")
    return [part.strip() for part in parts if part.strip()]


def resolve_canonical_gene_id(
    row: Mapping[str, Any],
    raw_id: str,
    entity_id: str,
    alias_map: Mapping[str, str] | None,
) -> str:
    """Resolve the canonical gene identifier for one candidate row."""
    canonical = first_present(row, _CANONICAL_ID_HEADER_CANDIDATES)
    if canonical is not None:
        return canonical
    if alias_map and raw_id in alias_map:
        return alias_map[raw_id]
    if alias_map and entity_id in alias_map:
        return alias_map[entity_id]
    return raw_id


class GeneNetworkState(ParallelDispatchState):
    """State schema for the gene network analysis workflow.

    Inherits the shared parallel-dispatch bookkeeping fields
    (``analysis_type``, ``task_index``, ``task_ids``,
    ``completed_count``, ``error``, ``failures``) from
    ``ParallelDispatchState`` and
    adds the gene-network-specific fields below.

    Attributes:
        species_code: Three-letter species code (e.g., "osa", "ath").
        to_id: Trait Ontology identifier for the target phenotype,
            formatted like "TO:0000207".
        user_id: User identifier.
        batch: Whether this is batch processing.
        output_dir: Output directory path for results.
        network_tasks: List of network analysis tasks to be executed.
        task_index: Current task index in parallel execution via Send API.
        task_ids: Mapping of task names to their corresponding task IDs.
        completed_count: Counter tracking the number of completed tasks.
        error: Error message if any task failed during execution.
    """

    species_code: str  # Three-letter species code (e.g. "osa")
    to_id: str  # Trait Ontology id formatted like "TO:0000207"
    locale: SupportedLocale
    user_id: str
    batch: bool
    output_dir: str | None
    network_task: Annotated[dict[str, Any], operator.or_]
    network_tasks: list[dict[str, Any]]
    submission_rejections: Annotated[list[dict[str, str]], operator.add]


def _project_network_submission_update(
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Remove a rejection sentinel and retain its safe rejection record."""
    result = updates.get("network_task")
    if not isinstance(result, Mapping):
        return updates
    rejected = result.get("_submission_rejected")
    if not isinstance(rejected, Mapping):
        return updates
    goal = rejected.get("goal")
    code = rejected.get("code")
    kind = result.get("analysis_type") or result.get("kind")
    task_id = result.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        task_id = (
            f"rejected-{kind}" if isinstance(kind, str) and kind else None
        )
    if isinstance(task_id, str) and task_id:
        updates["network_task"] = rejected_child_record(
            task_id=task_id, kind=kind, code=code
        )
    else:
        updates["network_task"] = {}
    if isinstance(goal, str) and isinstance(code, str):
        updates["submission_rejections"] = [{"goal": goal, "code": code}]
    return updates


def _network_submission_outcome(
    result: Mapping[str, Any],
) -> SubmissionOutcome:
    """Classify the one Network submission represented by a result."""
    accepted: list[AcceptedSubmission] = []
    task = result.get("network_task")
    doomed = isinstance(task, Mapping) and (
        task.get("accepted") is False
        or isinstance(task.get("_submission_rejected"), Mapping)
    )
    if isinstance(task, Mapping) and not doomed:
        task_id = task.get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            accepted.append(accepted_submission(task))

    rejected = rejected_submissions_from_state(
        result,
        pending_keys=("goal_description", "analysis_type", "task_id"),
    )
    if not accepted and not rejected:
        state = result.get("phytomni_state")
        target = (
            state.get("to_id")
            if isinstance(state, Mapping)
            else result.get("to_id")
        )
        rejected.append(
            RejectedSubmission(
                goal=(
                    target.strip()
                    if isinstance(target, str) and target.strip()
                    else "gene_network_analysis"
                ),
                code="missing_task_id",
            )
        )
    return classify_submissions(accepted=accepted, rejected=rejected)


class GeneNetworkAgents:
    """LangGraph-based agent for gene network analysis.

    This agent provides a workflow for analyzing gene networks in plant
    genomics, focusing on identifying relationships between genes and their
    regulatory networks. It leverages computational workflows to examine gene
    interactions, co-expression patterns, and functional associations.

    Attributes:
        checkpointer: LangGraph checkpointer for state persistence.
        analyst_agent: AnalystAgent instance for task execution.
        gene_network_config: Gene network configuration.
        sensitive_config: Sensitive configuration settings.
        app: Compiled LangGraph application.

    Example:
        >>> agents = GeneNetworkAgents()
        >>> result = await agents.arun(
        ...     species_code="osa",
        ...     to_id="TO:0000621"
        ... )
    """

    def __init__(
        self,
        checkpointer: BaseCheckpointSaver | None = None,
        analyst_agent: AnalystAgent | None = None,
        gene_network_config=GENE_NETWORK_CONFIG,
        sensitive_config: SensitiveConfig | None = None,
    ):
        """Initialize the GeneNetworkAgents.

        Args:
            checkpointer: LangGraph MemorySaver for state persistence.
            analyst_agent: Optional AnalystAgent instance. Creates one if
                omitted.
            gene_network_config: Gene network configuration object.
            sensitive_config: Sensitive configuration for credentials.
        """
        self.checkpointer = ensure_checkpointer(checkpointer)
        self.gene_network_config = gene_network_config
        self.sensitive_config = sensitive_config or get_sensitive_config()
        self.analyst_agent = analyst_agent or AnalystAgent(
            analyst_config=gene_network_config,
            sensitive_config=self.sensitive_config,
        )
        self.app = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph workflow for gene network analysis tasks."""
        return build_parallel_dispatch_graph(
            ParallelDispatchSpec(
                state_class=GeneNetworkState,
                prepare_node=self.prepare_tasks,
                work_node=self.run_network_node,
                route_fn=self.route_network_tasks,
                work_node_name="network_node",
            ),
            checkpointer=self.checkpointer,
        )

    def route_network_tasks(self, state: GeneNetworkState):
        """Dispatch network analysis tasks in parallel using Send API.

        Args:
            state: Current gene network workflow state.

        Returns:
            LangGraph Send commands for each configured network task.
        """
        return route_analysis_tasks(
            "network_node",
            "to_id",
            "network_tasks",
            state,
        )

    async def _dispatch_and_wait_analysis(
        self,
        analysis_type: str,
        species_code: str,
        to_id: str,
        output_dir: str | None = None,
    ) -> dict:
        """Submit network analysis task and wait for completion.

        Args:
            analysis_type: Type of network analysis.
            species_code: Three-letter species code (e.g., "osa").
            to_id: Target gene identifier.
            output_dir: Optional output directory path.

        Returns:
            Dict containing task_id and output_dir.
        """
        publish_gene_network_workflow_selection(analysis_type)
        goal_description, meta, data_list = self._analysis_prompt_parts(
            analysis_type,
            species_code,
            to_id,
        )
        request = {
            "analysis_type": analysis_type,
            "target_id": to_id,
            "output_dir": output_dir,
            "prompt_parts": (goal_description, meta, data_list),
            "compute_resource": self._get_compute_resource(analysis_type),
            "output_dir_is_result_child": True,
        }
        result = await submit_analyst_via_subgraph(
            self.analyst_agent,
            self.gene_network_config,
            self.sensitive_config,
            request,
            is_polling=False,
        )
        accepted_submission(result)
        return result

    def _analysis_prompt_parts(
        self,
        analysis_type: str,
        species_code: str,
        to_id: str,
    ) -> tuple[str, str, Any]:
        """Return goal, meta, and data list for one network analysis."""
        paths = GENE_NETWORK_TEMPLATE_PATHS.get(analysis_type)
        if paths is None:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
        goal_path, meta_path = paths
        goal_description = get_prompt(
            self.gene_network_config.PROMPT_FILE,
            goal_path,
            {"to_id": to_id},
        )
        meta = append_network_candidate_snapshot_contract(
            append_artifact_manifest_contract(
                get_prompt(self.gene_network_config.PROMPT_FILE, meta_path)
            )
        )
        data_list = get_data_list(
            self.gene_network_config.DEEPGENOME_DATA,
            analysis_type,
            species_code,
        )
        return goal_description, meta, data_list

    def _get_compute_resource(self, _analysis_type: str) -> str:
        """Determine compute resource level based on analysis type."""
        return resolve_compute_resource(self.gene_network_config)

    async def prepare_tasks(self, state: GeneNetworkState) -> dict:
        """Prepare the list of network analysis tasks.

        Args:
            state: Current gene network workflow state.

        Returns:
            State update with network tasks and counters initialized.
        """
        to_id = state.get("to_id")
        species_code = state.get("species_code")
        if isinstance(to_id, str) and isinstance(species_code, str):
            publish_gene_network_target_validation(to_id, species_code)
        run_identity = RunIdentity.create(
            user_id=state.get("user_id"),
            scope="gene_network_task",
        )
        output_dir = reusable_caller_output_dir(
            str(state.get("output_dir") or ""),
            str(self.gene_network_config.OUTPUT_DIR or ""),
        ) or await create_output_dir(
            user_id=run_identity.user_id,
            task="gene_network_task",
            bucket_name=self.gene_network_config.BUCKET_NAME,
            run_identity=run_identity,
        )
        tasks = [
            {
                "analysis_type": "gene_network_analysis",
                "output_dir": result_child_output_dir(output_dir, 0),
            }
        ]
        return {
            "network_tasks": tasks,
            "output_dir": output_dir,
            "task_ids": {},
            "completed_count": 0,
        }

    async def run_network_node(self, state: GeneNetworkState) -> dict:
        """Execute a single network analysis task dispatched via Send API.

        This node is called dynamically for each network task.

        Args:
            state: Current state for one dispatched network task.

        Returns:
            State update with submitted task metadata or error details.
        """
        task_index = state.get("task_index")
        species_code = state["species_code"]
        to_id = state["to_id"]
        analysis_type = state["analysis_type"]

        logger.info(
            "[Network-%s] Executing: %s for %s",
            task_index,
            analysis_type,
            to_id,
        )
        logger.debug("Species code: %s", species_code)

        async def _dispatch(
            a_type: str,
            species: str,
            target: str,
            out_dir: str | None,
        ) -> dict[str, Any]:
            try:
                return await self._dispatch_and_wait_analysis(
                    a_type,
                    species,
                    target,
                    out_dir,
                )
            except REMOTE_SUBMISSION_ERRORS as exc:
                return {
                    "_submission_rejected": {
                        "goal": target,
                        "code": rejected_submission(target, exc).code,
                    }
                }

        updates = await capture_dispatched_analysis(
            state,
            analysis_type,
            "to_id",
            _dispatch,
            AnalysisCaptureSpec(
                result_key="network_task",
                captured_exceptions=(),
            ),
        )
        return _project_network_submission_update(updates)

    async def arun(
        self,
        species_code: str,
        to_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Submit a gene network analysis task and return task_id.

        Args:
            species_code: Three-letter species code (e.g., "osa", "ath").
            to_id: Trait Ontology identifier for the target phenotype,
                formatted like "TO:0000207".
            user_id: Optional user identifier.
            batch: Whether this is batch processing.
            thread_id: Optional thread ID for checkpointer.

        Returns:
            Dict with task_ids on success, or error on failure.
        """
        result = await run_analysis_graph(
            self.app,
            {
                "species_code": species_code,
                "to_id": to_id,
                "locale": resolve_agent_locale(kwargs.get("locale")),
            },
            kwargs,
            ("network_task", "error", "failures"),
            AnalysisStateSpec(
                tasks_key="network_tasks",
                result_inits={
                    "network_task": {},
                    "submission_rejections": [],
                },
            ),
        )
        finalized = finalize_analysis_submission(
            result,
            _network_submission_outcome(result),
        )
        snapshot = _extract_candidate_snapshot(result)
        if snapshot is not None:
            return attach_network_snapshot_artifact(finalized, snapshot)
        return finalized


async def network_analysis(
    species_code: str,
    to_id: str,
    user_id: str | None = None,
    batch: bool = False,
    *,
    locale: SupportedLocale | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility wrapper around the LangGraph gene network agent.

    Args:
        species_code: Three-letter species code (e.g., "osa", "ath").
        to_id: Trait Ontology identifier for the target phenotype.
        user_id: Optional user identifier for output paths.
        batch: Whether to reuse provided output directories.
        **kwargs: Keyword-compatible analysis and sensitive overrides.

    Returns:
        Gene network task submission result.
    """
    effective_locale = resolve_agent_locale(locale)
    # A run root must not become the shared default used by dispatch.
    output_dir = kwargs.pop("output_dir", None)
    agent = get_configured_analysis_agent(
        AnalysisAgentCacheSpec(
            "GeneNetworkAgents",
            "gene_network_config",
            GENE_NETWORK_CONFIG,
            GENE_NETWORK_CONFIG_FIELD_MAP,
            user_id,
        ),
        kwargs,
        get_sensitive_config(),
        lambda config, sensitive: GeneNetworkAgents(
            gene_network_config=config,
            sensitive_config=sensitive,
        ),
    )
    return await agent.arun(
        species_code=species_code,
        to_id=to_id,
        user_id=user_id,
        batch=batch,
        output_dir=output_dir,
        locale=effective_locale,
    )

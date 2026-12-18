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
import logging
import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import (
    Annotated,
    Any,
    Final,
    TypedDict,
    Unpack,
)

from langgraph.checkpoint.base import BaseCheckpointSaver

from ...common.prompts import get_prompt
from ...config.defaults import GeneNetworkConfig, resolve_compute_resource
from ...config.settings import SensitiveConfig, get_sensitive_config
from ...contracts.candidate_snapshot import (
    MAX_DISPATCH,
    TIMESTAMP_PATTERN,
    ReplayItem,
    finalize_candidate_snapshot,
    replay_candidate_snapshot,
    replay_items,
    validate_candidate_snapshot,
)
from ...contracts.canonical_json import canonical_json_bytes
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
truncation (`scientific_data` in `.phytomni-artifacts.json`). Emit the
`candidate-snapshot/v1` schema (`schema_version: 1`) retaining every
candidate row beyond rank 20 with `source_row_index`, `initial_rank`,
`raw_id`, `entity_id`, `score`, `network_evidence`, `data_version`, and
`source_file_sha256`. Set `scope_flag` to `"full_snapshot"` only when the
full pre-truncation table is persisted; when only a truncated top-20 table
is available, set `scope_flag` to `"truncated_only"` with an explicit
`missing_scope_note` instead of fabricating ranks beyond 20.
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
    payload_bytes = canonical_json_bytes(dict(snapshot))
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


@dataclass(frozen=True, slots=True, kw_only=True)
class _SnapshotProvenanceOptions:
    """Optional provenance and scope flags for snapshot capture."""

    source_file_sha256: str | None = None
    data_version: str | None = None
    full_table: bool | None = None
    source_ref: str | None = None


@dataclass(frozen=True, slots=True)
class CandidateSnapshotOptions(_SnapshotProvenanceOptions):
    """Configuration options for pre-cutoff candidate snapshot capture."""

    gene_id_key: str = "gene_id"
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


def _now_ts() -> str:
    """Return the current UTC time with millisecond precision."""
    return (
        datetime.now(UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class _ManualAdditionOptions(TypedDict, total=False):
    """Optional timestamp and target rank for one manual addition."""

    added_ts: str | None
    target_rank: int | None


class _ManualAdditionDetails(_ManualAdditionOptions, total=False):
    """Optional metadata fields for ``build_manual_candidate_addition``."""

    score: float | None
    network_evidence: str | None


_ADDED_TS_RE: Final[re.Pattern[str]] = re.compile(TIMESTAMP_PATTERN)
_MANUAL_ADDITION_OPTION_KEYS: Final[frozenset[str]] = frozenset(
    {"added_ts", "target_rank"}
)
_MANUAL_ADDITION_DETAIL_KEYS: Final[frozenset[str]] = frozenset(
    {"added_ts", "target_rank", "score", "network_evidence"}
)


def _reject_unexpected_kwargs(
    func_name: str,
    kwargs: Mapping[str, object],
    allowed: frozenset[str],
) -> None:
    """Raise TypeError when runtime kwargs contain unaccepted keys."""
    unexpected = sorted(set(kwargs) - allowed)
    if unexpected:
        names = ", ".join(repr(key) for key in unexpected)
        raise TypeError(
            f"{func_name}() got unexpected keyword argument(s): {names}"
        )


def build_manual_candidate_addition(
    entity_id: str,
    *,
    source_ref: str,
    reason: str,
    step_seq: int,
    **details: Unpack[_ManualAdditionDetails],
) -> dict[str, Any]:
    """Build one contract ``manual_additions`` record."""
    _reject_unexpected_kwargs(
        "build_manual_candidate_addition",
        details,
        _MANUAL_ADDITION_DETAIL_KEYS,
    )
    clean_entity = entity_id.strip()
    clean_source = source_ref.strip()
    clean_reason = reason.strip()
    if not clean_entity or not clean_source or not clean_reason:
        raise ValueError(
            "manual addition requires entity_id, source_ref, and reason"
        )
    added_ts = details.get("added_ts")
    if added_ts is None:
        timestamp = _now_ts()
    else:
        if not added_ts.strip():
            raise ValueError("added_ts must not be blank")
        if not _ADDED_TS_RE.fullmatch(added_ts):
            raise ValueError("added_ts must match YYYY-MM-DDTHH:mm:ss.sssZ")
        timestamp = added_ts
    return {
        "entity_id": clean_entity,
        "reason": clean_reason,
        "source_ref": clean_source,
        "added_ts": timestamp,
        "step_seq": step_seq,
        "target_rank": details.get("target_rank"),
        "score": details.get("score"),
        "network_evidence": details.get("network_evidence"),
    }


def cutoff_event(
    step_seq: int, item: ReplayItem, *, keep: bool
) -> dict[str, Any]:
    """Build one ``top20_cutoff`` keep or exclude event."""
    return {
        "step_seq": step_seq,
        "stage": "top20_cutoff",
        "source_row_index": item.source_row_index,
        "entity_id": item.entity_id,
        "action": "keep" if keep else "exclude",
        "reason": None if keep else "below_top20_cutoff",
        "new_rank": None,
        "new_score": None,
    }


def add_manual_candidate(
    snapshot: Mapping[str, Any],
    *,
    entity_id: str,
    source_ref: str,
    reason: str,
    **options: Unpack[_ManualAdditionOptions],
) -> dict[str, Any]:
    """Return a new snapshot with one more manual addition.

    The addition takes the next ``step_seq``; entries pushed past the
    dispatch limit get explicit exclude events, so the replayed list
    stays the dispatched list.
    """
    _reject_unexpected_kwargs(
        "add_manual_candidate",
        options,
        _MANUAL_ADDITION_OPTION_KEYS,
    )
    events = [dict(e) for e in snapshot["filter_events"]]
    manuals = [dict(m) for m in snapshot["manual_additions"]]
    seq = len(events) + len(manuals) + 1
    manuals.append(
        build_manual_candidate_addition(
            entity_id,
            source_ref=source_ref,
            reason=reason,
            step_seq=seq,
            added_ts=options.get("added_ts"),
            target_rank=options.get("target_rank"),
        )
    )
    body = {
        **snapshot,
        "filter_events": events,
        "manual_additions": manuals,
    }
    for item in replay_items(body)[MAX_DISPATCH:]:
        seq += 1
        events.append(cutoff_event(seq, item, keep=False))
    body["top20_gene_ids"] = replay_candidate_snapshot(body)
    result = finalize_candidate_snapshot(body)
    validate_candidate_snapshot(result)
    return result


def manual_addition_decision_event_record(
    addition: Mapping[str, Any],
    *,
    context: ManualDecisionContext | None = None,
) -> dict[str, Any]:
    """Build a pure-dict decision-event record for one manual addition."""
    ctx = context or ManualDecisionContext()
    entity_id = str(addition.get("entity_id") or "").strip()
    source_ref = str(addition.get("source_ref") or "").strip()
    reason = str(addition.get("reason") or "").strip()
    added_ts = str(addition.get("added_ts") or "").strip()
    if not entity_id or not source_ref or not reason or not added_ts:
        raise ValueError("manual addition record is incomplete")
    if ctx.revision < 1:
        raise ValueError("revision must be >= 1")
    digest = hashlib.sha256(
        canonical_json_bytes(
            {
                "entity_id": entity_id,
                "source_ref": source_ref,
                "reason": reason,
                "added_ts": added_ts,
            }
        )
    ).hexdigest()
    evidence_ref: dict[str, Any] = {
        "kind": "network_manual_addition",
        "entity_id": entity_id,
        "source_ref": source_ref,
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
        "created_at": added_ts,
    }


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
    """Parse a float string when valid."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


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

# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Evolution analysis helpers built on Phytomni analyst workflows.

This module exposes ``evo_test_analysis`` plus the public helpers
(``target_taxids`` / ``evolution_output_dir``
/ ``evolution_submit_kwargs`` / ``evolution_chat_kwargs``) the
LangGraph nodes in :mod:`.graph` call into. ``evo_test_analysis``
itself is a thin wrapper that delegates to the compiled evolution
subgraph via :func:`ainvoke_graph`.
"""

import importlib
from functools import lru_cache
from typing import Any

from ...common.prompts import get_prompt
from ...config.defaults import DeepGenomeConfig, resolve_compute_resource
from ...config.settings import get_sensitive_config
from ...runtime.langgraph_runner import ainvoke_graph
from ...storage.path_policy import RunIdentity
from ..analyst.agent import submit
from ..shared.analysis_storage import create_output_dir, get_data_list
from ..shared.options import (
    SubmitKwargsSpec,
    build_chat_kwargs,
    build_submit_kwargs,
    resolve_agent_locale,
)

DEEP_GENOME_CONFIG = DeepGenomeConfig()

__all__ = [
    "DEEP_GENOME_CONFIG",
    "create_output_dir",
    "evo_test_analysis",
    "evolution_chat_kwargs",
    "evolution_output_dir",
    "evolution_submit_kwargs",
    "get_data_list",
    "get_prompt",
    "submit",
    "target_taxids",
]


def evolution_chat_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return chat kwargs for evolution target-species extraction."""
    return build_chat_kwargs(
        kwargs, DEEP_GENOME_CONFIG, get_sensitive_config()
    )


def evolution_submit_kwargs(
    kwargs: dict[str, Any],
    enable_auto_select: bool,
) -> dict[str, Any]:
    """Return Analyst submit kwargs for the evolution workflow."""
    sensitive = get_sensitive_config()
    return build_submit_kwargs(
        kwargs,
        DEEP_GENOME_CONFIG,
        sensitive,
        sensitive.obs_credentials(),
        SubmitKwargsSpec(
            task_name="evolution-agents-evo-task",
            compute_resource=resolve_compute_resource(
                DEEP_GENOME_CONFIG, "evolution_analysis"
            ),
            is_create_dir=False,
            enable_auto_select=enable_auto_select,
        ),
    )


async def target_taxids(query: str, kwargs: dict[str, Any]) -> str | None:
    """Return the default all-species scope without external SPA lookup."""
    del query, kwargs
    return "All"


async def evolution_output_dir(
    user_id: str | None, kwargs: dict[str, Any]
) -> str:
    """Create the output directory for a non-batch evolution task."""
    run_identity = RunIdentity.create(
        user_id=user_id,
        scope="evolution_agents_task",
    )
    return await create_output_dir(
        user_id=run_identity.user_id,
        task="evolution_agents_task",
        bucket_name=kwargs.get("bucket_name", DEEP_GENOME_CONFIG.BUCKET_NAME),
        run_identity=run_identity,
    )


@lru_cache(maxsize=1)
def _cached_evolution_app() -> Any:
    """Lazy singleton of the compiled evolution subgraph.

    Resolves ``builder`` dynamically via ``importlib.import_module``
    rather than a top-level ``from .builder import build_evolution_graph``
    because the builder pulls ``graph.py`` which in turn re-imports
    this module for the helper namespace; deferring the resolve to
    first call lets every module finish loading before the compile
    runs. ``lru_cache`` makes the compile happen at most once and
    gives test suites a ``cache_clear()`` hook.
    """
    builder_module = importlib.import_module(".builder", package=__package__)
    return builder_module.build_evolution_graph()


async def evo_test_analysis(
    query: str,
    species_code: str,
    gene_id: str,
    batch: bool = False,
    enable_auto_select: bool = False,
    **kwargs: Any,
) -> dict:
    """Run an evolution analysis workflow for a target gene.

    Delegates to the compiled evolution subgraph: the
    ``resolve_target_taxids_node`` runs the chat-based taxonomy
    extraction and ``submit_evolution_task_node`` issues the
    analyst submission, with the conditional edge short-circuiting
    to END when taxonomy resolution yields no parseable result.

    Args:
        query: Natural-language evolution analysis request.
        species_code: Three-letter species code used to select
            prepared data (e.g., "osa", "ath").
        gene_id: Target gene identifier for the analysis prompt.
        batch: Whether to reuse the provided output directory.
        enable_auto_select: Whether AnalystAgent may auto-select
            tools.
        locale: Optional response locale.
        **kwargs: Keyword-compatible chat, OBS, and submit overrides.

    Returns:
        Dictionary containing the submitted evolution task, or
        ``{"evolution_agents_task": None}`` when taxonomy
        extraction fails. The failure path now returns the same
        key as the happy path; previously the wrapper inconsistently
        returned ``{"evolution_task": None}`` on failure.
    """
    initial_state: dict[str, Any] = {
        "query": query,
        "species_code": species_code,
        "gene_id": gene_id,
        "batch": batch,
        "enable_auto_select": enable_auto_select,
        "locale": resolve_agent_locale(kwargs.get("locale")),
        "kwargs": kwargs,
    }
    final_state = await ainvoke_graph(_cached_evolution_app(), initial_state)
    return {
        "evolution_agents_task": final_state.get("evolution_agents_task"),
    }

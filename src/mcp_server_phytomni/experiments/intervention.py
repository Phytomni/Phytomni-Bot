# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 whole-chain switch, single-stage intervention, and stage replay API.

Exposes versioned stage/node/role catalog binding (``bind_intervention``),
full 5-hop provenance verification (``verify_provenance_chain``), effective
change scope evaluation (``evaluate_effective_change_scope``), 2x2 matrix
edge/diagonal separation (``partition_2x2_bindings``), and derived local or
downstream stage replay (``replay_stage``).
"""

from __future__ import annotations

from ._intervention_catalog import (
    COMPONENT_KINDS,
    DESIGN_ROLES,
    NON_COUPLABLE_KINDS,
    SWAPPABLE_DIMENSIONS,
    WORKFLOW_FAMILIES,
    bind_intervention,
    default_stage_catalog,
    partition_2x2_bindings,
)
from ._intervention_replay import (
    REPLAY_KINDS,
    SECTION_KINDS,
    StageReplayResult,
    replay_stage,
)
from ._intervention_scope import (
    OBSERVATION_STATUSES,
    EffectiveChangeScope,
    evaluate_effective_change_scope,
    verify_provenance_chain,
)

__all__ = [
    "COMPONENT_KINDS",
    "DESIGN_ROLES",
    "NON_COUPLABLE_KINDS",
    "OBSERVATION_STATUSES",
    "REPLAY_KINDS",
    "SECTION_KINDS",
    "SWAPPABLE_DIMENSIONS",
    "WORKFLOW_FAMILIES",
    "EffectiveChangeScope",
    "StageReplayResult",
    "bind_intervention",
    "default_stage_catalog",
    "evaluate_effective_change_scope",
    "partition_2x2_bindings",
    "replay_stage",
    "verify_provenance_chain",
]

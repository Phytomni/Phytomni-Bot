# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Process-owned outbound request runtime.

Replaces the removed common HTTP factory. One process owns twelve
logical pools, two HTTP profiles (trusted and direct upstream), and
one OpenAI client with retries disabled. Callers lease a named pool;
they do not construct shared HTTP clients.
"""

from .http import (
    BoundAsyncRequestClient,
    OutboundHttpFactories,
    OutboundHttpProfile,
    OutboundHttpRuntime,
    build_outbound_http_runtime,
)
from .lifecycle import (
    OutboundResourceFactories,
    OutboundRuntime,
    OutboundRuntimeStateError,
    aclose_outbound_runtime,
    current_obs_runtime,
    current_outbound_http_client,
    current_outbound_runtime,
    init_outbound_runtime,
)
from .models import (
    OutboundPoolName,
    OutboundPoolSnapshot,
    OutboundRuntimeClosedError,
)
from .obs import (
    ObsClientFactory,
    ObsClientRuntime,
    ObsProfileName,
)
from .registry import (
    OutboundPoolRegistry,
    current_task_pool_lease_counts,
    task_pool_lease_counter_scope,
)

__all__ = [
    "BoundAsyncRequestClient",
    "OutboundHttpFactories",
    "OutboundHttpProfile",
    "OutboundHttpRuntime",
    "OutboundPoolName",
    "OutboundPoolRegistry",
    "OutboundPoolSnapshot",
    "OutboundResourceFactories",
    "OutboundRuntime",
    "OutboundRuntimeClosedError",
    "OutboundRuntimeStateError",
    "ObsClientFactory",
    "ObsClientRuntime",
    "ObsProfileName",
    "aclose_outbound_runtime",
    "build_outbound_http_runtime",
    "current_obs_runtime",
    "current_outbound_http_client",
    "current_outbound_runtime",
    "current_task_pool_lease_counts",
    "init_outbound_runtime",
    "task_pool_lease_counter_scope",
]

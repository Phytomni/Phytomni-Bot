---
name: phytomni-config-sync
description: >-
  Use when changing Phytomni settings, required environment fields, relay
  templates, stdio subprocess forwarding or outbound concurrency limits.
---

# Synchronize Phytomni configuration

Follow the [settings checklist](../../docs/guides/extending-phytomni.md#change-a-setting)
and run its offline tests. Server paths start at `src/mcp_server_phytomni/`.

1. Classify the setting before editing. Check `config/required_env.py`:
   `REQUIRED_DEPLOYMENT_FIELDS`, `REQUIRED_OPERATOR_SECRET_FIELDS`
   and `REQUIRED_OUTBOUND_FIELDS` differ in purpose and relay behavior.
   Leave optional switches out of all three.
1. For a new outbound pool, connect `config/models/outbound.py`,
   `runtime/outbound/models.py:OutboundPoolName` and
   `runtime/outbound/lifecycle.py:_CAPACITY_FIELDS`. Insert its cap
   **before** the wait threshold: `scripts/check_ci_config.py` treats
   the last entry separately. Test zero, invalid values and relay startup
   with `tests/unit/test_outbound_architecture.py` and
   `tests/agents/test_outbound_service_classification.py`.
1. Check root test bootstrap, `config/.env.example`,
   `config/.env.customer.example` and `.github/workflows/e2e-nightly.yml`.
   Relay still needs explicit pool limits. Use placeholders only.
1. The stdio client's `_FORWARDED_ENV_VARS` expands the required lists.
   Add optional subprocess names explicitly in
   `src/mcp_client_phytomni/client.py`. Test canonical names, aliases
   and explicit overrides. Never forward the entire environment.

Stop for separate approval before template or workflow edits. Do not
access secrets, run live tests, commit, push or deploy.

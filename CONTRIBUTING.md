# Contributing to Phytomni-Bot

Thanks for your interest in contributing. This guide covers the setup,
local validation gate, test markers, commit convention, and dependency
policy for working in this repository.

## Before you change behavior

For a new feature or agent, an architectural change, or a change to a
public interface, permission or data model, agree on the design first.
Read and follow any applicable OpenSpec or other approved design. Link
to it instead of writing a second proposal. Otherwise, a short decision
record or structured Markdown document is enough. No particular design
tool is required.

Keep the decision and testable acceptance criteria in version control.
Identify affected consumers, ownership, failure cases and how to verify
the change. Confirm cross-repository commitments with their owners.
Routine fixes and documentation edits need no separate proposal.

Use the [extension guide](docs/guides/extending-phytomni.md) to identify
the code, tests and reference material owned by each interface.

## Setup

Using `uv`:

```bash
uv venv --python=3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,demo]"
```

The `[demo]` extra pulls `reportlab` and `openpyxl`, which the local
gate needs to regenerate `demo_data/` before running the test suite.

Using conda or mamba instead:

```bash
conda env create -f environment.yml
conda activate phytomni-bot
pip install -e ".[dev,demo]"
```

Python 3.12, 3.13, and 3.14 are all supported; 3.12 is the default
local example. For live runs, copy
`src/mcp_server_phytomni/config/.env.example` to
`src/mcp_server_phytomni/config/.env` only if the destination is absent.
Do not overwrite local settings or commit real secrets.

## The Local Gate

Install repository hooks with `./scripts/install_git_hooks.sh`. Run
`make hooks-check` to verify them without publishing. `make push` repeats
the check before contacting the remote. The
[pre-push gate](docs/guides/development.md#git-hooks) runs once per
distinct outgoing commit tip in a disposable checkout with a fresh
Python environment. Prepare the offline dependency cache first. To run the
full checks on your working tree without pushing:

```bash
make full
```

Local success is not a CI result or live service acceptance.

For faster feedback while iterating, run the scoped gate over just the
active change region:

```bash
make scoped
```

See [docs/guides/development.md](docs/guides/development.md) for the
full command matrix, CI scope, config normalization, and
troubleshooting notes — this file intentionally does not duplicate it.

## Tests

```bash
uv run pytest
```

Default `pytest` runs offline tests only. Tests are grouped by marker:

- `unit` — fast offline unit tests.
- `server` — MCP server schema and dispatch tests.
- `agent` — offline agent smoke tests with mocked external services.
- `integration` — configured external-service tests.
- `network` — real network, OBS, or LLM calls.

The default marker expression excludes both external groups. An authorized
run must select the relevant markers and enable `PHYTOMNI_RUN_INTEGRATION=1`
or `PHYTOMNI_ALLOW_NETWORK=1` respectively (both for dual-marked tests).
The separate [live suite](e2e/README.md) has its own configuration.

For behavior changes, add or update focused tests covering the change.

## Commit Convention

Write the subject and body in English. Start with one emoji, a capitalized
category and a capitalized imperative. Leave a blank line after the subject
and between bullets. Start each bullet with a hyphen and a space.
State the problem first, then describe the change.

```text
🐛 Fix: Keep staged checks independent of local edits

- Editing a file after staging it could change the validation result.

- Read the staged version and leave the working file untouched.
```

Describe the technical change without internal planning labels. Never add
automatic co-author or AI credits. See the
[commit message checks](docs/guides/development.md#commit-message-checks)
for attribution, references and the generated merge exception.

The installer enables `pre-commit`, `commit-msg` and `pre-push`.
`make commit-check` validates every unpublished commit;
the pre-push gate and CI run the same checker over their effective ranges.

## Dependency Policy

Explain the need, alternatives, license, maintenance, security, size
and performance impact before proposing a dependency. Follow the
[dependency policy and checks](docs/guides/development.md#dependency-policy)
for declarations, version constraints and validation.

## Further Reading

- [STYLE.md](STYLE.md): naming, docstrings, imports, and
  repository-specific code style.
- [CHANGELOG.md](CHANGELOG.md): dated release history.
- [SECURITY.md](SECURITY.md): supported versions and how to report a
  vulnerability.

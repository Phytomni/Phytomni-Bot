# Verify a release candidate

A merge, a package release and a deployment are separate decisions. This
guide separates automated gates from owner review. Neither a push nor a
passing source test proves that a wheel can be installed.

## Freeze the inputs

1. Review the actual changes since the previous approved tag. Include
   user-visible changes in [Unreleased](../../CHANGELOG.md#unreleased) and
   operator actions, verification and rollback in the
   [upgrade notes](../ops/upgrading.md). Exclude unmerged branch work.
1. After authorized integration and version selection, use a clean checkout
   of the candidate. Record the full output of `git rev-parse HEAD`, the
   preceding tag, requested version and UTC time. Require empty
   `git status --porcelain`. Stop on a mismatch.
1. Finalize the version heading in the changelog and review the upgrade
   note. Use a named branch with complete local history and verified
   release tags. Confirm the greatest earlier reachable stable version
   is the intended comparison baseline. Missing history stops the check.

## Verify the wheel

The only version declaration is in
[version.py](../../src/mcp_server_phytomni/version.py).
Hatchling reads it as text at build time. Changing it requires separate
version approval. Do not add a second version to
[pyproject.toml](../../pyproject.toml).

From the repository root, use `make wheel-check` for an unpublished
preview. This builds the tracked packages with the current working file
contents. It does not include untracked modules. Stage new source files
for a complete preview. The wheel and temporary environments are discarded
unless you request an external output directory for the evidence and wheel.
A preview never certifies a commit.

For a **frozen candidate**, supply the independently approved inputs.
Replace the placeholders. Choose a new absolute `EVIDENCE_OUT` path under
an existing private directory outside the checkout, without symlinks.
A repeat build needs a new evidence root, even for the same SHA.

```bash
export RELEASE_SHA='<full-commit-sha>'
export RELEASE_VERSION='<major.minor.patch>'
export RELEASE_TAG="v${RELEASE_VERSION}"
export EVIDENCE_OUT='<absolute-new-evidence-directory>'
mkdir -m 700 "$EVIDENCE_OUT"
```

Stop if directory creation fails. Otherwise, run the following command
in the same shell. Leave `candidate/` for the command to create.

```bash
make release-prepare RELEASE_OUT="$EVIDENCE_OUT/candidate"
```

The check requires a clean checkout without hidden index entries and
matching HEAD, version and planned tag name before and after installation.
It checks the actual build inputs against the approved Git blobs.
If the tag already exists locally, it must resolve to that commit.
The command neither fetches nor creates tags. Check the remote separately
before tagging.

Both commands use uv and the same [verification script](../../scripts/release_gate.py):

1. Build one wheel from explicit inputs in a temporary directory. Reject
   unexpected members, mismatched metadata and changes to source bytes.
   Match console entry names and targets to `[project.scripts]`.
   Both packages, type markers, config JSON, prompts, graph manifests and
   schema must ship. Environment templates, local settings, keys, databases
   and development files are not distribution inputs.
1. In fresh environments for Python 3.12, 3.13 and 3.14, install that
   same wheel with its runtime dependencies and run `uv pip check`.
   These commands can download packages and interpreters. With local
   interpreters and a warm cache, use `UV_OFFLINE=1` for offline checks.
   Missing dependencies or interpreters fail the check.
1. Outside the source tree, load both packages and the five executable
   [console entry points](../reference/cli.md). With synthetic settings,
   compare installed metadata, runtime, OpenAPI and A2A versions. This
   neither launches a service nor exercises live business operations.

## Collect evidence

With `RELEASE_OUT`, success writes the tested wheel and
`dependencies.json`, followed by `checksums.sha256`. Retain the check
mode, candidate SHA and planned tag (both null in a preview), UTC time,
OS and architecture, uv and
builder versions, wheel name and SHA-256, and each interpreter's results
and resolved direct and transitive runtime package versions. The snapshot
records package identities, not installation URLs or environment dumps.
It is provenance, not a lock file or a reproducibility guarantee. Preserve
CI and test environment evidence separately. A failed command or missing
report does not count as success. Formal preparation also records a unique
execution ID, build Python, UTC build and verification times, byte size,
and a separate fresh Python 3.12 install with both dev and demo requirements.

Run the [focused checks and full gate](../ops/bot-contract-acceptance-runbook.md#focused-packet).
Follow the [collection instructions](../ops/bot-contract-acceptance-runbook.md)
to run `make ci-evidence` (read-only GitHub access) and capture the contract
packet under the same `EVIDENCE_OUT`. A preview or a different workflow
attempt is insufficient. Obtain separately authorized live and external
evidence and archive the [review packet](../ops/release-acceptance.md#offline-review-packet).

## Decide offline

From the same clean checkout, use the prepared development environment
(`python3` must have the existing `packaging` library for requirement
markers) and the three approved variables above:

```bash
make release-check RELEASE_EVIDENCE="$EVIDENCE_OUT"
```

This [offline decision](../../scripts/release_check.py) never builds,
installs, contacts GitHub, executes live tests or publishes. It prints
R01–R11 with owners and writes `decision.json` and a checksum list to a
fresh `decision-*` sibling of the input directory. Keep its parent writable.
Only `PASS` exits successfully. `BLOCKED` means a failed check or invalid
record; `INCOMPLETE` means required evidence is missing or unverifiable.
A known failure takes precedence. Both stop publication. Correct the gap
and retain earlier decisions. A technical pass is not release approval.
Each pass records the version, tag, wheel, review and original CI digests,
execution IDs and any exception scopes and expiry times. Verify them against
the controlled archive, not just a standalone copy of a passing report.

The offline check replays both original gate receipts, checks the wheel's
console entries directly and validates applicable direct dependency
constraints for each recorded Python version. A clean checkout at
collection cannot override a dirty gate execution. The review digest
identifies the exact bytes evaluated. If the review or associated evidence
changes before the final check, stop and review a fresh packet.

## Before tagging

Complete the [acceptance checklist](../ops/release-acceptance.md). The
release owner must [read CI again](../ops/bot-contract-acceptance-runbook.md#pre-tag-ci-recheck)
immediately before tagging. Neither the first collection nor the offline
decision detects later reruns. Stop on changed, missing or unverifiable
checks, even if a newer attempt passed. Review new evidence separately.

Compare HEAD, the approved SHA, the planned tag version and wheel
digest again. A changed SHA needs a new evidence record, a rebuild and
revalidation; never transfer a passing status to it. Stop on missing
required evidence or a mismatch. Obtain explicit release approval before
creating a tag or publishing. Publish only the exact archived wheel,
never a rebuild. Deployment and any data cutover require
their own approval and rollback check.

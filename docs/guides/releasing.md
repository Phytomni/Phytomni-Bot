# Verify a release candidate

A merge, a package release and a deployment are separate decisions. This
is a manual checklist. Neither a push nor a passing source test proves that
a wheel can be installed.

## Freeze the inputs

1. Review the actual changes since the previous approved tag. Include
   user-visible changes in [Unreleased](../../CHANGELOG.md#unreleased) and
   operator actions, verification and rollback in the
   [upgrade notes](../ops/upgrading.md). Exclude unmerged branch work.
1. After authorized integration and version selection, use a clean checkout
   of the candidate. Record the full output of `git rev-parse HEAD`, the
   preceding tag, requested version and UTC time. Require empty
   `git status --porcelain`. Stop on a mismatch.
1. Run the [focused checks and full gate](../ops/bot-contract-acceptance-runbook.md#focused-packet)
   and collect CI for this SHA on Python 3.12, 3.13 and 3.14. Record the
   actual outcomes. A preview or an earlier push is insufficient.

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
Replace the placeholders; the output directory must not exist and its
parent must already exist outside the checkout.

```bash
make release-check RELEASE_SHA='<full-commit-sha>' \
  RELEASE_VERSION='<major.minor.patch>' RELEASE_TAG='v<major.minor.patch>' \
  RELEASE_OUT='<absolute-new-evidence-directory>'
```

The check requires a clean checkout without hidden index entries and
matching HEAD, version and planned tag name before and after installation.
It checks the actual build inputs against the approved Git blobs.
If the tag already
exists locally, it must resolve to that commit. The command neither
fetches nor creates tags. Check the remote separately before tagging.

Both commands use uv and the same [verification script](../../scripts/release_gate.py):

1. Build one wheel from explicit inputs in a temporary directory. Reject
   unexpected members, mismatched metadata and changes to source bytes.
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

## Record and decide

With `RELEASE_OUT`, success writes the tested wheel and
`dependencies.json`. Retain the check mode, candidate SHA and planned
tag (both null in a preview), UTC time, OS and architecture, uv and
builder versions, wheel name and SHA-256, and each interpreter's results
and resolved direct and transitive runtime package versions. The snapshot
records package identities, not installation URLs or environment dumps.
It is provenance, not a lock file or a reproducibility guarantee. Preserve
CI and test environment evidence separately. A failed command or missing
report does not count as success.

Complete the [acceptance checklist](../ops/release-acceptance.md). Before
tagging, compare HEAD, the approved SHA, the planned tag version and wheel
digest again. A changed SHA needs a new evidence record, a rebuild and
revalidation; never transfer a passing status to it. Stop on missing
required evidence or a mismatch. Obtain explicit release approval before
creating a tag or publishing. Deployment and any data cutover require
their own approval and rollback check.

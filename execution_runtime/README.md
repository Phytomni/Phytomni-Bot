# Independent Execution Runtime Baseline

`execution_runtime` is an independent, standard-library-only Python package
for building, verifying, and immutably publishing the platform-owned,
publicly cleared execution runtime baseline.

## Isolation Boundaries

- **Separate artifact lifecycle:** `execution_runtime` is maintained outside
  `src/` and is excluded from the Bot Python wheel (`mcp_server_phytomni` and
  `mcp_client_phytomni`).
- **Standard library only:** modules in this package do not import
  `mcp_server_phytomni`, `mcp_client_phytomni`, or third-party dependencies.
- **Public-cleared contents only:** only platform-owned, license-cleared
  components with `public_bundle_eligible=True` are packaged into the public
  archive. Third-party private components may appear only as sanitized
  reference metadata (`origin="third_party_private_ref"`,
  `license_status="private_controlled"`, `public_bundle_eligible=False`) and
  are never copied into the public bundle.
- **No local configuration:** `.env*`, `.envrc`, `.license_key`, private
  keys, databases (`.db`, `.sqlite`, `.sqlite3`), cache directories
  (`.cache`, `cache`, `caches`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`),
  `__pycache__`, local tooling directories, `.git/`, historical task outputs,
  snapshots, and user workspace files are rejected by path rules and never
  bundled.

## Baseline Manifest Contract

`build_manifest(parts: tuple[Component, ...]) -> Manifest` orders components
by actual load sequence (`load_order`, `load_path`, `name`) rather than
archive filename and computes a canonical SHA-256 digest using compact UTF-8
JSON (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False`,
`allow_nan=False`).

- **Single active generation:** `contract_name` is `"genome-execution"` and
  `contract_generation` is `1`.
- **Digest format:** component and manifest digests use
  `sha256:<64-lowercase-hex>`. When binding into the `genome-execution`
  generation `1` admission contract's `runtime_manifest_digest` field, pass
  the 64-character lowercase hex value without the `sha256:` prefix.
- **Pinned versions:** floating tokens (`latest`, `default`, `auto`,
  `current`, `head`, `*`) are rejected for component versions, manifest
  versions, publishers, and target location path segments.
- **Provenance and read-only baseline:** every component records `origin`,
  `owner`, `version`, `digest`, `load_path`, `load_order`, optional
  `overrides`, read-only `permissions` (`r`, `rx`, `0444`, or `0555`),
  `license_status`, `verifier`, and `evidence_ref`. Unknown or historical
  origins, missing evidence, duplicate names or load paths, override cycles,
  missing override targets, and cross-origin overrides fail closed.

Use `compare_load_order(baseline, observed)` to detect missing, unexpected,
reordered, version-drifted, digest-drifted, or override-drifted components
between a baseline manifest and an observed runtime load sequence.

## Independent Build, Verification, and Publishing

1. Build a reproducible release archive (`mtime=0`, `uid=0`, `gid=0`, empty
   owner/group names, sorted members, read-only permissions) into a versioned
   staging directory:

   ```python
   artifact = build_bundle(
       manifest,
       source_root,
       staging_root,
       publisher="phytomni-release",
       target_location="obs://runtime-releases/runtime-1.0.0",
   )
   ```

1. Verify outer metadata, canonical `manifest.json`, archive SHA-256, member
   paths, symlink confinement, read-only archive modes, and absence of
   private or unlisted members:

   ```python
   verified_manifest, verified_artifact = verify_bundle(
       artifact.archive_path.parent,
       expected_manifest_digest=manifest.digest,
   )
   ```

1. Publish the verified bundle to an immutable versioned location:

   ```python
   published = publish_bundle(
       artifact.archive_path.parent,
       destination_root,
       publisher="phytomni-release",
       target_location="obs://runtime-releases/runtime-1.0.0",
   )
   ```

Same-version publication is idempotent only when `manifest.json`,
`metadata.json`, and `runtime-<version>.tar.gz` match byte for byte. Any
same-version content swap raises `BuildError` with code
`immutable_version_conflict` without overwriting existing files.

## Verification Status

Offline unit tests verify manifest validation, reproducible builds, archive
safety, non-overwrite publishing, stdlib-only isolation, and wheel exclusion.
Live object-storage immutability enforcement, remote deployment, container
image mirroring, and target-runtime readback remain **Needs Verification**.

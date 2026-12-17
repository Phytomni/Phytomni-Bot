# Claim-to-evidence binding contract fixtures (v1)

These synthetic JSON fixtures freeze the v1 contract for binding individual
claims in Knowledge and Review answers to specific document versions and
evidence locators.

## V2 artifact transport and backward compatibility

- On the V2 execution mainline, `claim_evidence` is published as a standard
  `PublicTargetKind.ARTIFACT` (`target_kind: "artifact"`,
  `role: "claim_evidence"`, `media_type: "application/json"`) so the closed V2
  event enum and `MessagePublicPayload.references` stay unchanged.
- Blocking tool responses and opt-in AG-UI/MCP streams (`phyto.claim_evidence`)
  carry the exact same redacted list.
- Legacy messages that omit `claim_evidence` remain valid.

## Version source and evidence relations

- Each binding records `doc_id`, `doc_version`, `version_source`
  (`"upstream"` when supplied by the retrieval service, `"content_hash"` when
  derived deterministically from slice content SHA-256, or `null` when no
  supporting document exists for an `"unsupported"` claim), `locator`,
  `relation` (`"supports"`, `"contradicts"`, `"related_only"`, or
  `"unsupported"`), and `verification_origin` (`"auto_suggested"` versus
  `"human_verified"`).
- Conflicts, related-only matches, and unsupported claims are never collapsed
  into `"supports"`.

## Fixture inventory

- [Artifact payload](artifact_payload.json): V2 artifact descriptor, two claims
  bound to distinct locators in the same document, two same-title documents
  distinguished by version (`upstream` and `content_hash`), `contradicts`,
  `related_only`, `unsupported`, and a legacy message omitting
  `claim_evidence`.

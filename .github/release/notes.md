# aclarai-reasoning changelog

## 0.4.0 · Linked chat digests

- Select attributed passages from distinct turns and link recurring wording across chats with exact offsets. This local path needs no model or reader.
- Retain the evidence synthesis and comparison APIs and pin contracts 0.4.0.

## 0.2.1 · Observation excerpts

- Prefer reported measurements and their conditions when presenting the observed comparison. Keep proposals and speculative explanations distinct from recorded outcomes.
- Preserve the complete citation set and model input when selecting excerpts.

## 0.2.0 · Coordinated beta

- Added source-aware local comparison, uncertainty, counterevidence and abstention for reviewable syntheses.
- Consolidated reusable Tier 2, concept and subject summary behavior with injected retrieval and completion. YAML template support is an extra.
- Resolved nested observations to their distinct independent source units, with exact revision, scope and cycle checks.
- Local inference quality depends on source context. Keep editorial review enabled.

The package version is independent of the shared interface level, which remains at 1. Use the matching [coordinated release](https://github.com/robbiemu/aclarai/releases) and its exact dependency set in a fresh environment.

# aclarai-reasoning

This Python 3.11+ package evaluates bounded, scoped evidence without storage,
graph drivers, network clients or vault access. It depends only on v1 contracts.

From this checkout, with the contracts repository alongside it, run these
commands in a fresh virtual environment.

```sh
python -m pip install ../aclarai-contracts '.[test]'
python -m pytest tests
```

## Provider-side synthesis

Call `synthesize(evidence, group_id="stable-topic")` on one related set of
current, provider-verified records. For a single source, omit the group ID.
`originals` verifies scope and resolves observation chains to exact backing
records. Include those backing facts in the tuple. Independent records with
identical text retain distinct citations. A missing, invalid or unauthorized
dependency withholds the group. The caller owns inventory completeness,
revalidation, and preservation of the last verified publication.

Tier 2 separates recorded evidence from interpretation, uncertainty and a
proposed test. Tier 3 links a subject and question to that synthesis and adds
a concept when the evidence identifies one. Resolve the
`[[generated:page-id|label]]` placeholders against the page set before use.
IDs depend on group and scope, independent of titles, event order and revisions.

An optional `model(prompt) -> str` supplied by the host sees only instructions,
record indexes, text and conditions. It must return a JSON object with
`evidence` (all zero-based indexes, once each) and plain strings
`interpretation`, `uncertainty` and `test`. The call accepts up to 24 records
and 12,000 bytes of JSON. Invalid responses raise ValueError. The host owns
egress policy, screening, inference limits, timeout, budget and recovery.
Structural validation cannot establish the truth of model-generated prose.
Keep the model path isolated from all private note processing.

## Local assessment

The editor calls `compare` and `risks` on resolved source facts and human
paragraphs in memory. English patterns distinguish treatment, operation,
outcome direction, exposure, hypothetical language, and conflicting findings.
A separate rule assesses selection bias from omitted inputs and checks for
existing safeguards. These rules cover a limited vocabulary and can miss
nuance. They produce review candidates only. Neither similarity nor a proposed
experiment establishes support. A completed rerun requires separately sourced
evidence with a new identity and a derived_from relationship.

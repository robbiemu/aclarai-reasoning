# aclarai-reasoning

This Python 3.11+ library selects attributed excerpts, connects related chats and prepares evidence syntheses for review. It contains no graph drivers, network clients or vault access. The
0.4.2 coordinated beta uses `API_VERSION = 1` and requires
`aclarai-contracts==0.4.0`. Release versions and interface versions are independent.

## Installation

The [aclarai client](https://github.com/robbiemu/aclarai) includes this
component. For standalone use, install it from the coordinated wheelhouse
in a fresh environment.

```sh
python -m pip install --no-index --find-links ./wheels aclarai-reasoning==0.4.2
```

Once published, `python -m pip install aclarai-reasoning==0.4.2` installs
the same release from PyPI. The optional `[prompts]` extra adds PyYAML for
rendering legacy subject and claim evaluation prompts. The `[clustering]`
extra adds NumPy and scikit-learn for matrix preparation and the built-in
estimators. For offline use of an extra, include its dependencies and
platform-specific wheels in your wheelhouse.

## Link related chats locally

Pass `summarize_chats` a tuple of distinct conversation documents from `aclarai_import.parse_chats` in one local scope. The client includes both packages. The following standalone example needs only the reasoning package and its contracts dependency.

```python
from aclarai_contracts import Document, Passage, Ref, Scope
from aclarai_reasoning import summarize_chats

scope = Scope("chats", "local")
text = "We chose the west lawn."
turn = Passage("site", "r1", text, 0, len(text), "Site", "user")
doc = Document(Ref(scope, "site", "doc", "r1"), "conversation", (turn,))
(digest,) = summarize_chats((doc,))
assert digest.highlights[0].resolve(doc) == text
assert not digest.connections  # A shared topic requires at least two chats.
```

A digest keeps up to four excerpts. It includes the opening passage and ranks other turns by speaker coverage, title wording, specific details and English cues for decisions or corrections. Shared phrases and longer words can connect different conversations. Each connection points to its actual wording. Matching is literal and can miss paraphrases or suggest unrelated chats. The library makes no model calls for this workflow.

## Write summaries, concepts and subjects

Continue from the digest above. The writer reads the underlying turns, including relevant sentences outside the digest. Each `Page` carries revision-bound citations and unresolved links. Pass the entire set to the Markdown publisher with the same digests.

```python
from aclarai_reasoning import synthesize_chats

pages = synthesize_chats((digest,))
assert {p.kind for p in pages} == {"synthesis", "concept", "subject"}
assert any(p.title == "West lawn" for p in pages)
```

Tier 2 summaries separate proposals, decisions, reported results and corrections. Tier 3 concepts collect examples and point back to the summaries. Subjects explain what the concepts have in common. English rules can miss paraphrases or conflate meanings. Sparse chats may have no higher tiers. Always check the original turns.

For optional writing, `write_chats(digests, pages, complete=writer, limit=5)` preflights the whole set and requests one paragraph per page. Choose a limit you are prepared to pay for. The callback receives titles and attributed source text. The writer processes all higher-tier pages in one request to the library. Each page requires 1–24 cited passages and at most 12,000 UTF-8 bytes of input JSON. Each reply must be a JSON string of at most 4,096 characters containing 15–1,400 characters of plain prose in `text` and every one-based passage index exactly once in `sources`. Treat the output as unverified. For a private preview and explicit approval, use `aclarai.synthesis.prepare_draft` in the matching host.

## Synthesis from verified reader evidence

Use `consolidate_references(evidence, groups)` after preparing every group with `synthesize` in one verified inventory. Supply unresolved pages and each verified native Page as its own one-element group. The result preserves source summaries and native Pages and brings matching concepts and subjects together. An observation that cites existing facts adds no independent support. Resolve every generated link against this complete result before publication.

Call `synthesize(evidence, group_id="stable-topic")` on one related set of
current, provider-verified records. For a single source, omit the group ID.
`originals` verifies scope and resolves observation chains to exact backing
records. Include those backing facts in the tuple. Independent records with
identical text retain distinct citations. A missing, invalid or unauthorized
dependency withholds the group. The caller owns inventory completeness,
revalidation, and preservation of the last verified publication.

`observation_support(evidence)` applies the same checks and returns an
`Answer` with one `(observation_ref, tuple_of_originals)` pair per observation,
including those with one source. It follows intermediate records of any kind
and counts each exact source reference once per observation. Both observations
and their sources are ordered by source ID and unit ID. A complete answer can
be empty when there are no observations. Failed validation returns no pairs.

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

## Legacy integrations

Legacy jobs keep their existing agent entry points in the application.
The following modules also work independently on supplied inputs.

| Module | Responsibility |
| --- | --- |
| `summaries.tier2` | Rank up to 50 seeds that pass the quality threshold, group disjoint source blocks through supplied search and resolution callbacks, and build a summary prompt. |
| `summaries.concepts` | Parse retrieval responses, choose examples, prepare concept prompts and supply fallback sections. |
| `summaries.subjects` | Group assigned concepts, check cluster size and shared evidence, and generate a definition, per-concept blurbs and common threads. |
| `thresholds` | Compute geometric means and gate promotion, summary inclusion and concept links. |
| `prompts` | Supply packaged YAML defaults, validate variables and format a user prompt while keeping system instructions separate. |
| `evaluation` | Evaluate coverage, entailment and decontextualization and validate returned scores. |
| `concept_linking` | Build prompts with `classification_prompt`, validate model responses with `parse_classification` and select candidates for review. |
| `noun_phrases` and `concept_detection` | Extract candidates with `NounPhraseAnalyzer` and an injected language processor. Use `detect_action` with supplied neighbors to recommend a merge or promotion. |
| `chunking` and `embeddings` | Merge and number segments from a supplied splitter, batch embedding calls, validate vectors and filter hits. |
| `clustering` | Group concept embeddings using a supplied estimator or the optional scikit-learn implementations. |

For example, this synthetic Tier 2 input produces a prompt in memory.

```python
from aclarai_reasoning.summaries import tier2

group = tier2.SummaryInput(
    claims=[{"text": "A sample completed in ten seconds.", "source_block_id": "b1"}],
    sentences=[{"text": "The timer started at launch.", "source_block_id": "b2"}],
)
prompt = tier2.summary_prompt(group)
assert group.source_block_ids == ["b1", "b2"]
```

Pass a synchronous `complete(prompt) -> str` callback to `tier2.summarize`,
`concepts.generate_concept` or `subjects.SubjectWriter`. Subject sections
can fall back independently. `subjects.template_sections` requires no model.
For user-customized templates, supply `render(name, **values) -> str` to
`SubjectWriter`. The host controls retrieval, authorization, inference limits,
retries and publication. Treat retrieved text as data. Keep private notes
and derived queries local. Legacy prompts and generated drafts carry no
independent evidence verification or permission to publish.

Use `prompts.load_prompt_template(name, return_dict=True, **values)` for a
formatted `template` with a separate `system_prompt`. The default returns only
the formatted text. The legacy host merges its configured YAML overrides with
these packaged resources. Obsidian's `summary_pages` module renders the
original Markdown layout, anchors, filenames and related links.

`evaluation.evaluate_claim(kind, claim_id, claim_text, source_text, complete=...)`
accepts `coverage`, `entailment` or `decontextualization`. Supply
`complete(user_prompt, system_prompt) -> str` and either install `[prompts]`
or pass a compatible `load_prompt` callback. A missing score requires review.
The host selects the model, handles retries and provides any LlamaIndex,
spaCy, Hugging Face, pgvector and HNSW integrations.

The legacy concept job needs explicit `tools.agent_tool_mappings` for the
`claim_retrieval` and `related_concepts` roles. Supply them on the host's
configuration object or through its configuration dump. Each role requires
usable retrieval tools. A role with no tools returns no results and the
default job skips concepts without claims. Legacy subject web context
requires both `allow_web_search` and a separate `web_search` tool mapping.

## Development

With the matching contracts wheel and test dependencies available, run
`python -m pip install '.[test]'` and `python -m pytest tests` from this
checkout. When using a local wheelhouse, add
`--no-index --find-links ./wheels` and include the build dependencies.
See the [changelog](https://github.com/robbiemu/aclarai-reasoning/blob/main/CHANGELOG.md)
and [license](https://github.com/robbiemu/aclarai-reasoning/blob/main/LICENSE).

## Resuming local analysis

Use `originals` to obtain the verified, ordered independent evidence. Pass consecutive nonempty slices to `analyze_batch`. Store each `BatchAnalysis` privately with the matching source revision. Keep the complete record together. Its versioned checksum binds the classifications to the evidence and detects accidental substitutions. Callers must still protect storage and trust the producer. Restore it with the contract helpers `to_dict` and `from_dict`. Check the current source authorization and revision again before using those results.

Call `finish_batches(evidence, batches, group_id=...)` with every part in order. The reducer checks coverage against the complete evidence, applies corrections across slices and produces the same pages as a single local `synthesize` call. It never dispatches a model. Use `requires_correction` on the complete group before considering separate model requests.

Use `model_prompt(ordered_originals)` to compare a candidate with a recorded request without running local analysis. It only formats the input. Eligibility checks and model dispatch still belong to the normal screened synthesis path.

Use `correction_support(items)` on the complete, verified originals for the relevant sources. It maps each affected reference to one correcting fact. An explicit retraction applies source-wide. Counting audits must name the same missing population in the same source. If several audits match, the smallest unit ID wins. An observation that cites two different claims can need two different audits. Recheck these citations before publication.

Matching uses explicit names in the English evidence. It recognizes “silent beacons” and “missing beacons” as the same population and keeps “backup beacons” separate. It does not resolve pronouns or infer synonyms. An ambiguous count can still block a proposed edit or model request without becoming a published correction.

Use `prior_omission_checkpoint` only to compare historical private pages against their original receipts. Publish the current reading after verification.

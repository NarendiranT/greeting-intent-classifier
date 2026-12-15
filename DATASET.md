# Greeting intent datasets · local experiment

**Release status — local experimentation only.** Do not publish these CSVs,
the fitted artifact, reports containing examples or an image bundling the
model until the organization clears distribution and human review is complete.

## Human review pending

Review the [1,000 training records](greeting_dataset.csv) and
[100 frozen challenge records](data/evaluation_dataset.csv) for label
accuracy, sensitive details and possible third-party content. Record
findings separately so the evaluated challenge set remains unchanged.

## Origin and intended use

On 15 December 2026, Narendiran Thirunavukkarasu specified the task, class
counts and scope. OpenAI Codex drafted and labeled synthetic messages in
two passes for a short-text greeting classifier. No web examples were
scraped or imported. The earlier datasets were used for exclusion checks,
not as generation sources. The authoring session also had project context.
Messages are mostly English, with informal spelling, emoji and a few
multilingual salutations. They describe fictional situations. No real
customer records, credentials or personal identifiers were requested.
Check for accidental identifying details and unintended similarities before
sharing. No line-by-line human review or independent annotation is claimed.

## Labeling policy

A standalone conversational opening or salutation is `1` (`greeting`).
Conventional social check-ins such as “How are you?” and “What's up?” count
as greetings when used alone. A specific question about a delivery, task,
person or system is substantive, even if it opens with a greeting.
Requests, statements, questions about greeting words, thanks, acknowledgments
and farewells are `0` (`non_greeting`). When a plausible request is present,
prefer the non-greeting label. Labels were assigned before prediction.

| Authoring category | Training CSV | Challenge CSV |
|---|---:|---:|
| Pure salutation | 400 | 30 |
| General question, request or statement | 300 | 25 |
| Greeting plus substantive intent | 150 | 20 |
| Technical or unfamiliar vocabulary | 100 | 15 |
| Ambiguous conversational non-greeting | 50 | 10 |

Training categories are authoring counts. Only `Sentence,Label` is stored.
The challenge CSV retains `text,expected_intent,category`. Technical queries
use the existing `unfamiliar_vocabulary` category regardless of feature coverage.

## Separation and review

The challenge set was written first, separately from the training pass,
and frozen before any predictions. Both passes used the same AI session.
This is a synthetic challenge, not an independently sampled production study.
The training pool was shuffled with seed 42 before the existing stratified
split. Both new datasets had zero normalized duplicates and zero normalized
overlap with each other or either historical CSV. The validator uses NFC,
case folding and whitespace normalization. No two new examples differed
only by punctuation or case in a secondary word-token check.

Before scoring, a separate review used word-boundary character 3–5 gram
TF-IDF cosine similarity on case-folded word tokens. Training variants
were revised while the challenge stayed fixed. No cross-split pair reached
0.80 in the final internal or external checks. This heuristic cannot rule
out semantic overlap or shared writing style. It was never a model feature.
No examples were edited in response to predictions.

| File | SHA-256 |
|---|---|
| Training | `3de8b0428aabcf80f5537d8f5ffe03cb3e2706b68d01a953f6189689919ba1d2` |
| Frozen challenge | `248045117ae7a790ae07045ed0b258020486cbd168225ee2110cb72e7669efa0` |
| Fitted pipeline | `1893f8736b32702e2d3c17b0c4b60a332e14ed420e0724c3c30fa02770819bb0` |

## Permissions and historical material

The maintainer identified an organization or API agreement and authorized
local experiments. The [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)
addresses customer output rights, similarity and restrictions on competing
models. The organization's specific contract and authority to sublicense
have not been verified. Check those terms and the applicable
[sharing policy](https://openai.com/policies/sharing-publication-policy/)
before release.

| Material | License | Status |
|---|---|---|
| Original project source code | [MIT](LICENSE) | In effect |
| Replacement training CSV | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | Intended only |
| Frozen evaluation CSV | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | Intended only |
| Replacement Joblib model | MIT | Intended only |

The maintainer explicitly selected attribution for both datasets during
Task 12A. No public license is granted here for the data or model.
Review the applicable organizational agreement, confirm redistribution
authority and attribution details, and complete human review before release.
Public availability alone does not establish permission to redistribute.
Third-party software keeps its own terms.

The old CSV contained some internet-sourced sentences with unresolved
permissions. The prior 50 examples and old model have no confirmed public
license. The [historical archive](reports/baseline_v1/manifest.json)
preserves aggregates and original checksums without duplicating old messages
or model files. The detailed old evaluation report is omitted.

Replacement does not erase Git history. Review `dd15155` (traingingdata.csv,
greeting_model.pkl and vectorizer.pkl), `47401c6` (rename to greeting_dataset.csv),
`cd707e5` (models/greeting_pipeline.joblib), `f688db9` (updated pipeline)
and `7b5d828` (data/evaluation_dataset.csv and evaluation report).
Check later snapshots, example text, images and releases as well. Restrict
access pending clearance if necessary. With separate approval, publish a
clean history or coordinate removal across affected branches and tags.
A rewrite changes commit IDs and requires collaborators to refresh clones.
Forks, caches and external copies may retain the old material.

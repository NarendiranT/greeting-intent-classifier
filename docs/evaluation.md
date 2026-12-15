# Model evaluation

[Back to the project](../readme.md)

## Dataset quality

The [quality report](../reports/dataset_quality.json) covers the training CSV.
Both datasets were AI-assisted. Expanding the range of requests and mixed
intents gave the same bag-of-words model more negative examples and a larger
vocabulary. Keeping the pipeline and routing rules fixed makes the data
change easier to assess. This comparison cannot isolate which new examples
helped most.

The [new training CSV](../greeting_dataset.csv) contains 1,000 usable AI-assisted
messages. There are 400 pure greetings and 600 non-greetings (300 general,
150 mixed, 100 technical and 50 conversational). Standalone social check-ins
count as greetings. A substantive request always takes precedence. See
[DATASET.md](../DATASET.md) for the full policy and data review.

Validation found no missing, blank or invalid fields, conflicting labels,
exact duplicates or normalized duplicate groups. The 1.5 majority/minority
ratio raises an informational warning. Training preserves those proportions.
NFC normalization, case folding and whitespace collapsing serve comparison
only. Same-label duplicates keep their first original text in memory.
Conflicting labels stop training. The 800 training and 200 held-out rows
shared zero normalized sentences.

## Internal holdout

The unchanged stratified split (seed 42) left 80 greetings and 120
non-greetings for testing. Accuracy was 89.50%, greeting precision 84.71%,
recall 90.00% and F1 87.27%. The confusion matrix was
`[[107, 13], [8, 72]]`. All matrices below use actual rows and predicted
columns in non-greeting, greeting order.

## Frozen synthetic challenge

The [100 external cases](../data/evaluation_dataset.csv) were labeled and
frozen before training or scoring. They share no normalized sentences
with either training CSV or the earlier 50 cases. Both datasets were
written in the same AI session, so shared phrasing and style remain possible.

[Paired comparison](../reports/model_comparison.json) ·
[Replacement evaluation](../reports/model_evaluation.json)

| Same 100 cases | Original | Replacement |
|---|---:|---:|
| Accuracy | 56.00% | 91.00% |
| Greeting precision | 39.71% | 83.87% |
| Greeting recall | 90.00% | 86.67% |
| Greeting F1 | 55.10% | 85.25% |
| False positives among 70 non-greetings | 41 (58.57%) | 5 (7.14%) |
| Confusion matrix | [[29, 41], [3, 27]] | [[65, 5], [4, 26]] |
| Genuine greeting bypasses at 0.90 | 0/30 (0%) | 9/30 (30%) |
| Incorrect greeting bypasses at 0.90 | 0/70 | 0/70 |
| Mean vocabulary coverage | 50.85% | 79.54% |
| Complete / partial / unknown | 3 / 92 / 5 | 37 / 63 / 0 |
| Vocabulary size | 427 | 1,233 |
| Model bytes | 9,488 | 25,680 |

The replacement correctly classified 26/30 greetings, 25/25 general
messages, 16/20 mixed requests, 15/15 technical queries and 9/10
conversational cases. It reduced greeting overprediction on this sample at the cost of one more missed greeting.
Complete coverage yielded 35/37 correct and partial coverage 56/63.
No case had zero coverage, so its accuracy is undefined.

## Exploratory routing comparison

All five thresholds produced zero false bypasses out of 70 non-greetings
for each model. This small sample cannot establish zero production risk.
The original routed all 100 to RAG at 0.90, making route precision undefined.
Replacement route precision was 100% at each tested threshold. Only the
replacement's routes are shown in the last three columns.

| Threshold | Original correct bypasses | New correct bypasses / 30 | New RAG | New overall bypass |
|---|---:|---:|---:|---:|
| 0.70 | 3 | 21 (70%) | 79 | 21% |
| 0.80 | 1 | 16 (53.33%) | 84 | 16% |
| 0.85 | 0 | 12 (40%) | 88 | 12% |
| 0.90 (default) | 0 | 9 (30%) | 91 | 9% |
| 0.95 | 0 | 4 (13.33%) | 96 | 4% |

All five classification false positives had partial coverage and went to
RAG. At the default, 21 genuine greetings also went to RAG. Thresholds
were observed only. Use a separate development set and fresh final test
cases for any future tuning.

## Historical results on other data

The [baseline archive](../reports/baseline_v1/manifest.json) records the
original 346 rows, 296 after deduplication, and 86.67% accuracy on that
60-row holdout. On the [former 50 cases](../reports/baseline_v1/model_evaluation.json)
accuracy was 54%, precision 39.47%, recall 100% and F1 56.60%. There were
23/35 false positives, 0/35 false bypasses and 1/15 greeting bypasses at
0.90. These figures describe different inputs and are excluded from the
paired comparison.

## Interpreting errors

Four of the five false positives came from mixed requests. A greeting
at the start of a request can outweigh the words that carry its purpose.
Greeting recall measures label recovery. The genuine bypass rate counts
greeting routes among all 30 real greetings, while the false bypass rate
uses all 70 non-greetings as its denominator. Neither dataset has completed
human review. Shared authorship and a small English-language sample limit
generalization to live conversations.

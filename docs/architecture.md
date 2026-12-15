# Architecture

[Back to the project](../readme.md) · [Evaluation](evaluation.md)

## Offline training

```mermaid
flowchart TD
    A[Load training CSV] --> B[Validate schema, text and binary labels]
    B --> C[Normalize comparison keys and check duplicates]
    C --> D{Valid and consistent?}
    D -->|No| E[Record errors and stop]
    D -->|Yes| F[Keep first text per same-label group]
    F --> G[Stratified 80/20 split and overlap check]
    G --> H[Write dataset quality report]
    H --> I[Fit CountVectorizer and LogisticRegression on 800 rows]
    I --> J[Transform 200 held-out rows and predict]
    J --> K[Print classification metrics and confusion matrix]
    K --> L[Save fitted pipeline with Joblib]
```

[Validation](../dataset_validator.py) compares Unicode NFC, case-folded,
whitespace-normalized sentences. It preserves the original text for fitting.
Conflicting labels block training. Failed validation writes diagnostics
to the quality report and leaves the existing model alone.

[Training](../trainer.py) uses seed 42 for the split. The vectorizer learns
its vocabulary only from the fit partition. The classifier uses the default
scikit-learn 1.6.1 logistic regression settings. Both fitted steps travel
together in one file. The separate [challenge evaluation](../evaluate.py)
loads that file and scores a different CSV.

## Inference and routing

```mermaid
flowchart TD
    A[Single text or ordered batch] --> B[Validate all messages]
    C[Load trusted pipeline once per GreetingClassifier] --> D[Transform with fitted vectorizer]
    B --> D
    D --> E[Predict labels and class probabilities]
    E --> F[Compute vocabulary coverage per message]
    F --> G{Any known tokens?}
    G -->|No| R[RAG recommendation]
    G -->|Yes| H{Full coverage?}
    H -->|No| R
    H -->|Yes| I{Greeting label?}
    I -->|No| R
    I -->|Yes| J{Greeting probability at least threshold?}
    J -->|No| R
    J -->|Yes| K[Greeting recommendation]
    R --> L[Return PredictionResult with reason]
    K --> L
    L --> M[Display or serialize]
```

[GreetingClassifier](../predictor.py) loads on construction. It checks the
fitted pipeline and maps probabilities by class. A batch shares one feature
matrix and one call each to `predict` and `predict_proba`. The analyzer
also scans each message to count recognized token occurrences, including
repeats. Coverage is known occurrences divided by all analyzed occurrences,
or zero when the analyzer produces none.

The first matching condition determines the route and reason.

| Condition in order | Reason | Route |
|---|---|---|
| No known tokens | `unknown_vocabulary` | `rag` |
| Some tokens missing | `partial_vocabulary_coverage` | `rag` |
| Label 0 | `predicted_non_greeting` | `rag` |
| Greeting probability below threshold | `low_greeting_probability` | `rag` |
| All checks passed | `high_confidence_greeting` | `greeting` |

**Intent** is the model’s class. **Confidence** is the probability of that
class. **Greeting probability** always refers to class 1. A confident
non-greeting can therefore have a very low greeting probability.
The low-confidence flag compares confidence with the configured threshold
(default 0.90, allowed range 0.50–1.00). Changing it leaves the class intact.

**Route** is a recommendation for the caller. A correct greeting prediction
can still fall back to RAG. Conversely, the safeguards caught all five
false-positive classifications on the challenge set. That distinction
explains why classification accuracy alone cannot measure routing risk.

## Reuse and errors

The interactive CLI keeps one classifier. Streamlit caches the default
classifier and makes a shallow copy for each rerun so threshold changes
can share the fitted model. Restart after replacing an artifact.
[PredictionResult](../schemas.py) preserves the input and reports amortized
timing for batch items.

Inference failures raise `RuntimeError`. The caller decides how to recover.

The constructor accepts `max_input_length=10000` characters per message
and `max_batch_size=1000` messages as configurable engineering defaults.
Supply nonblank strings and a nonempty sequence for batches. A bare
string is invalid as a batch. Type errors raise `TypeError` and invalid
sizes or blank messages raise `ValueError`. The entire batch is checked
before inference. Original text and order are preserved without truncation.

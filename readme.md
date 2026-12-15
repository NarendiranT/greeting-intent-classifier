
<div align="center">

<img src="https://repository-images.githubusercontent.com/1296119780/9f8a66c0-e4a6-45a1-8e02-9590aaa475e3" alt="Greeting Intent Classifier" width="100%"/>

# Greeting Intent Classifier

**Lightweight Machine Learning for Conversational AI**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text_Classification-0D9488?style=for-the-badge)

</div>

## Overview

A lightweight machine learning model designed to classify
text messages as greetings or non-greetings.

The project uses Bag-of-Words feature extraction and
Logistic Regression to perform binary text classification
without requiring a large language model.

It can serve as an intent detection component in
chatbots, virtual assistants, and RAG-based applications.

## Motivation

Not every user message requires an LLM.

Simple conversational greetings can potentially be
handled by a lightweight classifier before invoking
a computationally expensive AI pipeline.

This approach can help:

- Avoid unnecessary LLM requests.
- Reduce potential inference costs.
- Improve response latency for simple greetings.
- Separate conversational greetings from actual queries.

These are intended benefits of integration, rather
than measured performance results.

## Key Features

- Binary greeting intent classification.
- Bag-of-Words text representation.
- Logistic Regression classifier.
- CSV-based training dataset.
- Model evaluation using classification metrics.
- Reusable model and vectorizer artifacts.
- No LLM dependency for classification.

## Training Architecture

```mermaid
flowchart TD
    A[Labeled CSV Dataset] --> B[CountVectorizer]
    B --> C[Train-Test Split]
    C --> D[Logistic Regression]
    D --> E[Model Evaluation]
    E --> F[greeting_model.pkl]
    B --> G[vectorizer.pkl]
```

## Potential Application Architecture

```mermaid
flowchart TD
    A[User Message] --> B[Greeting Classifier]
    B --> C{Greeting?}
    C -->|Yes| D[Direct Greeting Response]
    C -->|No| E[RAG or LLM Pipeline]
    D --> F[Return Response]
    E --> F
```

The application architecture above illustrates a
possible integration. The RAG and LLM components
are not included in this repository.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Dataset processing |
| Scikit-learn | Machine learning |
| CountVectorizer | Feature extraction |
| Logistic Regression | Classification |
| Joblib | Model persistence |

## Project Structure

```text
greeting_ml_model/
├── assets/
│   └── banner.png
├── greeting_model.pkl
├── vectorizer.pkl
├── greeting_dataset.csv
├── trainer.py
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/NarendiranT/greeting_ml_model.git
cd greeting_ml_model
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install pandas scikit-learn joblib
```

### 4. Train the model

Run the training script:

```bash
python trainer.py
```

The script reads `greeting_dataset.csv` from the same
directory as `trainer.py`, so it can be run from any
working directory, for example
`python /path/to/greeting-intent-classifier/trainer.py`.

The script generates the following files next to
`trainer.py`:

- `greeting_model.pkl`
- `vectorizer.pkl`

## Model Inference

```python
import joblib

model = joblib.load("greeting_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

messages = [
    "Hello, good morning!",
    "How does vector search work?"
]

features = vectorizer.transform(messages)
predictions = model.predict(features)

for message, prediction in zip(messages, predictions):
    print(f"{message}: {prediction}")
```

Predictions use the label encoding defined in
the training dataset.

Only load trusted serialized model artifacts.
Use compatible versions of scikit-learn and joblib.

## Illustrative Use Cases

| Input | Intended Classification |
|---|---|
| Hello | Greeting |
| Good morning | Greeting |
| Hey there | Greeting |
| Explain machine learning | Non-greeting |
| What is Docker? | Non-greeting |

These examples illustrate expected behavior,
not verified model predictions.

## Model Evaluation

The training script reports:

- Accuracy
- Precision
- Recall
- F1-score
- Class-level support

Verified evaluation results will be added after
retraining with a leakage-safe preprocessing pipeline.

## Limitations

- Performance depends on the training dataset.
- Bag-of-Words does not capture full semantic context.
- Unseen vocabulary may affect predictions.
- Mixed greeting and question messages require
  additional evaluation.

## Author

**Narendiran T**

[GitHub](https://github.com/NarendiranT)

# Code Risk Dataset

This folder stores labelled code samples used to train and evaluate the CodeMentor AI risk classifier.

## CSV schema

`code_risk_dataset.csv` uses one row per complete code sample.

| Column | Required | Meaning |
| --- | --- | --- |
| `sample_id` | Yes | Stable, unique ID for the sample (for example, `py_0001`). |
| `language` | Yes | Programming language, such as `python`, `javascript`, or `cpp`. |
| `code` | Yes | Full source code. CSV quoting must be preserved for commas and multi-line code. |
| `risk_label` | Yes | One of `Low`, `Medium`, or `High`. |
| `label_source` | Yes | `expert_review` or `benchmark`. |
| `label_reason` | Yes | Short explanation supporting the assigned label. |
| `source_url` | No | Public source or benchmark record, when applicable. |
| `license` | No | License under which the source code can be used. |

## Label meaning

Labels represent **expert-assessed code risk**, not a verified probability that a program contains a bug.

- **Low:** straightforward code with no apparent high-risk logic or edge-case hazard in the reviewed sample.
- **Medium:** non-trivial branching, state changes, boundary-sensitive logic, or other patterns that deserve targeted tests.
- **High:** a clear, explainable risk pattern such as a likely boundary error, missing validation/guard, unsafe state/resource handling, or particularly fragile control flow.

Do not assign `High` merely because a file has many lines or loops. Code size and complexity are signals, not proof of a defect. Every label must have a written reason.

## Data collection rules

1. Prefer real, independently reviewed code samples or documented benchmark labels.
2. Keep one complete function or small, self-contained program per row. Do not mix unrelated functions in one sample.
3. Record the original language and preserve the code exactly (apart from removing secrets and personal data).
4. Add the source URL and license for public code. Only include code that can legally be used for this project.
5. Avoid duplicates and near-duplicates. Related versions of the same function must stay in the same train/test group later to prevent leakage.
6. Include representative samples from all three classes and more than one language. Do not balance classes by copying or lightly editing the same sample.
7. Keep `label_reason` specific and reviewable. When a label is uncertain, leave the sample out until it can be reviewed.
8. Never put API keys, passwords, tokens, private repository code, or personal information into this dataset.

## Evaluation integrity

The training/evaluation pipeline must split data before fitting preprocessing or the model. A held-out test set must not be used for feature selection, model tuning, or threshold selection. Cross-validation belongs on the training split only. Report per-class precision/recall/F1, macro F1, accuracy, and a confusion matrix.

A useful pilot needs enough distinct examples in every class to support stratified splitting and cross-validation. More importantly, examples must be genuinely independent and correctly labelled; a larger synthetic dataset is not a substitute for that.

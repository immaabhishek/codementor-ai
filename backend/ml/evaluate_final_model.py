
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "code_risk_features.csv"
CANDIDATE_FILE = BASE_DIR / "ml" / "artifacts" / "tuned_candidate.joblib"
FINAL_MODEL_FILE = BASE_DIR / "ml" / "artifacts" / "code_vulnerability_classifier_tuned_v4.joblib"
REPORT_DIR = BASE_DIR / "reports"
REPORT_FILE = REPORT_DIR / "tuned_final_test_evaluation_v4.json"
CONFUSION_FILE = REPORT_DIR / "tuned_test_confusion_matrix_v4.csv"

BETA = 2
MIN_VULNERABLE_PRECISION = 0.50
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(
            precision_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "precision_vulnerable": float(
            precision_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "recall_vulnerable": float(
            recall_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "f1_vulnerable": float(
            f1_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "f2_vulnerable": float(
            fbeta_score(y_true, predictions, beta=BETA, pos_label=1, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Secure", "Vulnerable"],
            output_dict=True,
            zero_division=0,
        ),
    }


def main():
    print("=" * 60)
    print("CODEMENTOR AI - FINAL MODEL EVALUATION V4")
    print("=" * 60)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(CANDIDATE_FILE)

    if FINAL_MODEL_FILE.exists() or REPORT_FILE.exists() or CONFUSION_FILE.exists():
        raise FileExistsError(
            "V4 output already exists. Review existing files before rerunning."
        )

    df = pd.read_csv(DATA_FILE)
    candidate = joblib.load(CANDIDATE_FILE)

    feature_names = candidate["feature_names"]
    model = candidate["model"]

    required = {
        "sample_id",
        "split",
        "is_vulnerable",
        *feature_names,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    if df["sample_id"].isna().any() or df["sample_id"].duplicated().any():
        raise ValueError("Missing or duplicate sample IDs found.")

    if df["is_vulnerable"].isna().any():
        raise ValueError("Missing labels found.")

    if not set(df["is_vulnerable"].unique()).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1.")

    validation_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()
    train_df = df[df["split"] == "train"].copy()

    if validation_df.empty or test_df.empty or train_df.empty:
        raise ValueError("One or more dataset splits are empty.")

    X_validation = validation_df[feature_names]
    y_validation = validation_df["is_vulnerable"].astype(int)

    X_test = test_df[feature_names]
    y_test = test_df["is_vulnerable"].astype(int)

    if y_validation.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Validation and test splits must contain both classes.")

    validation_probabilities = model.predict_proba(X_validation)[:, 1]

    threshold_results = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            y_validation,
            validation_probabilities,
            threshold,
        )
        threshold_results.append(metrics)

    eligible_results = [
        result
        for result in threshold_results
        if result["precision_vulnerable"] >= MIN_VULNERABLE_PRECISION
    ]

    if not eligible_results:
        raise ValueError(
            "No threshold satisfies the minimum vulnerable precision constraint."
        )

    selected = max(
        eligible_results,
        key=lambda result: (
            result["f2_vulnerable"],
            result["precision_vulnerable"],
        ),
    )

    selected_threshold = selected["threshold"]

    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        selected_threshold,
    )

    default_threshold_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        0.50,
    )

    confusion = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=["Actual Secure", "Actual Vulnerable"],
        columns=["Predicted Secure", "Predicted Vulnerable"],
    )

    final_artifact = {
        "model": model,
        "model_name": candidate["model_name"],
        "feature_names": feature_names,
        "label_mapping": candidate["label_mapping"],
        "dataset": candidate["dataset"],
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "test_samples": len(test_df),
        "threshold": selected_threshold,
        "threshold_metric": "validation_f2_vulnerable_with_min_precision",
        "minimum_vulnerable_precision": MIN_VULNERABLE_PRECISION,
        "validation_threshold_metrics": selected,
        "evaluation_metrics": test_metrics,
        "test_used_for_tuning": False,
        "evaluation_version": "v4",
    }

    report = {
        "dataset": candidate["dataset"],
        "model_name": candidate["model_name"],
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "test_samples": len(test_df),
        "threshold_selection": {
            "metric": "F2 vulnerable with minimum precision constraint",
            "beta": BETA,
            "minimum_vulnerable_precision": MIN_VULNERABLE_PRECISION,
            "selected_threshold": selected_threshold,
            "selected_validation_metrics": selected,
            "eligible_threshold_count": len(eligible_results),
            "all_threshold_results": threshold_results,
        },
        "test_metrics_selected_threshold": test_metrics,
        "test_metrics_default_threshold": default_threshold_metrics,
        "test_used_for_threshold_selection": False,
        "test_used_for_model_selection": False,
        "test_set_limitation": (
            "The test split was consulted in earlier experiments. "
            "Treat these results as benchmark evaluation, not a pristine "
            "independent holdout."
        ),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_artifact, FINAL_MODEL_FILE)
    confusion.to_csv(CONFUSION_FILE)

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nThreshold selection")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Minimum precision constraint: {MIN_VULNERABLE_PRECISION:.2f}")
    print(f"Eligible thresholds: {len(eligible_results)}")
    print(f"Validation vulnerable recall: {selected['recall_vulnerable']:.4f}")
    print(f"Validation vulnerable precision: {selected['precision_vulnerable']:.4f}")
    print(f"Validation vulnerable F2: {selected['f2_vulnerable']:.4f}")

    print("\nFinal test evaluation")
    for metric in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_vulnerable",
        "recall_vulnerable",
        "f1_vulnerable",
        "f2_vulnerable",
        "roc_auc",
        "pr_auc",
    ]:
        print(f"{metric}: {test_metrics[metric]:.4f}")

    print("\nConfusion matrix")
    print(confusion)

    print(f"\nFinal model: {FINAL_MODEL_FILE}")
    print(f"Evaluation report: {REPORT_FILE}")
    print(f"Confusion matrix CSV: {CONFUSION_FILE}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()

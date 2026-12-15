
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR.parent
    / "data"
    / "code_risk_features.csv"
)

CANDIDATE_FILE = (
    BASE_DIR
    / "artifacts"
    / "tuned_candidate.joblib"
)

REPORT_DIR = BASE_DIR.parent / "reports"

IMPORTANCE_FILE = REPORT_DIR / "feature_importance.csv"

THRESHOLD_FILE = REPORT_DIR / "threshold_analysis.json"

THRESHOLDS = np.round(
    np.arange(0.25, 0.751, 0.05),
    2,
)


def calculate_metrics(y_true, y_pred, threshold):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "vulnerable_precision": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),
        "vulnerable_recall": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),
        "vulnerable_f1": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),
        "confusion_matrix": matrix.tolist(),
    }


def get_feature_importance(model, feature_names):

    if hasattr(model, "feature_importances_"):

        importance = model.feature_importances_

    elif hasattr(model, "coef_"):

        importance = np.abs(model.coef_).mean(axis=0)

    else:

        raise ValueError(
            "Selected model does not expose feature importance "
            "or coefficients."
        )

    if len(importance) != len(feature_names):
        raise ValueError(
            "Feature importance count does not match feature names."
        )

    result = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    })

    result = result.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    return result


def analyze_thresholds(y_true, probabilities):

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            y_true,
            predictions,
            threshold,
        )

        results.append(metrics)

    return results


def main():

    print("=" * 55)
    print("CODEMENTOR AI - MODEL ANALYSIS")
    print("=" * 55)

    if not DATASET_FILE.exists():
        raise FileNotFoundError(DATASET_FILE)

    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(CANDIDATE_FILE)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = joblib.load(CANDIDATE_FILE)

    model = artifact["model"]
    model_name = artifact["model_name"]
    feature_names = artifact["feature_names"]

    df = pd.read_csv(DATASET_FILE)

    validation_df = df[
        df["split"] == "validation"
    ].copy()

    if validation_df.empty:
        raise ValueError("Validation dataset is empty.")

    X_val = validation_df[feature_names].astype(float)

    y_val = validation_df["is_vulnerable"].astype(int)

    print(f"\nSelected model: {model_name}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Features: {len(feature_names)}")

    print("\nFEATURE IMPORTANCE")
    print("-" * 55)

    importance_df = get_feature_importance(
        model,
        feature_names,
    )

    importance_df.to_csv(
        IMPORTANCE_FILE,
        index=False,
    )

    print(
        importance_df.head(15).to_string(
            index=False,
        )
    )

    print(f"\nFull feature report: {IMPORTANCE_FILE}")

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Selected model does not support probability predictions."
        )

    class_labels = list(model.classes_)

    if 1 not in class_labels:
        raise ValueError(
            "Vulnerable class is missing from model classes."
        )

    positive_index = class_labels.index(1)

    probabilities = model.predict_proba(X_val)[
        :, positive_index
    ]

    print("\nTHRESHOLD ANALYSIS")
    print("-" * 55)

    threshold_results = analyze_thresholds(
        y_val,
        probabilities,
    )

    results_df = pd.DataFrame(threshold_results)

    display_columns = [
        "threshold",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "vulnerable_precision",
        "vulnerable_recall",
        "vulnerable_f1",
    ]

    print(
        results_df[display_columns].round(4).to_string(
            index=False,
        )
    )

    best_macro = max(
        threshold_results,
        key=lambda item: item["f1_macro"],
    )

    best_recall = max(
        threshold_results,
        key=lambda item: item["vulnerable_recall"],
    )

    current_threshold = next(
        item
        for item in threshold_results
        if item["threshold"] == 0.50
    )

    report = {
        "model_name": model_name,
        "analysis_split": "validation",
        "test_set_used": False,
        "feature_importance": importance_df.to_dict(
            orient="records"
        ),
        "threshold_results": threshold_results,
        "current_threshold_0_50": current_threshold,
        "best_macro_f1_threshold": best_macro,
        "best_vulnerable_recall_threshold": best_recall,
    }

    with THRESHOLD_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nBEST MACRO F1 THRESHOLD")
    print(best_macro)

    print("\nBEST VULNERABLE RECALL THRESHOLD")
    print(best_recall)

    print("\nCURRENT THRESHOLD: 0.50")
    print(current_threshold)

    print("\nREPORTS SAVED")
    print(IMPORTANCE_FILE)
    print(THRESHOLD_FILE)

    print("\nModel analysis completed successfully.")


if __name__ == "__main__":
    main()

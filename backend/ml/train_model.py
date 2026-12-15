import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_extractor import FEATURE_NAMES

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR.parent
    / "data"
    / "code_risk_features.csv"
)

ARTIFACT_DIR = BASE_DIR / "artifacts"

REPORT_DIR = BASE_DIR.parent / "reports"

MODEL_FILE = (
    ARTIFACT_DIR
    / "code_vulnerability_classifier.joblib"
)

REPORT_FILE = REPORT_DIR / "model_evaluation.json"

CONFUSION_FILE = REPORT_DIR / "test_confusion_matrix.csv"

RANDOM_STATE = 42
CV_FOLDS = 5

DIAGNOSTIC_FEATURES = {
    "syntax_error_count",
    "has_syntax_error",
}

MODEL_FEATURES = [
    name
    for name in FEATURE_NAMES
    if name not in DIAGNOSTIC_FEATURES
]

LABEL_MAPPING = {
    0: "Secure",
    1: "Vulnerable",
}


def calculate_metrics(y_true, y_pred):
    return {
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

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Secure", "Vulnerable"],
            output_dict=True,
            zero_division=0,
        ),
    }


def print_metrics(name, metrics):
    print(f"\n{name}")
    print("-" * 45)

    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Precision Macro: {metrics['precision_macro']:.4f}")
    print(f"Recall Macro:    {metrics['recall_macro']:.4f}")
    print(f"Macro F1:        {metrics['f1_macro']:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])


def load_dataset():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATASET_FILE}"
        )

    print("Loading feature dataset...")

    df = pd.read_csv(DATASET_FILE)

    required_columns = {
        "sample_id",
        "split",
        "is_vulnerable",
        *MODEL_FEATURES,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs detected.")

    if df["split"].isna().any():
        raise ValueError("Missing split values detected.")

    if df["is_vulnerable"].isna().any():
        raise ValueError("Missing labels detected.")

    if set(df["split"].unique()) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("Unexpected dataset splits.")

    labels = set(df["is_vulnerable"].unique())

    if labels != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1.")

    X = df[MODEL_FEATURES].apply(
        pd.to_numeric,
        errors="raise",
    )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values detected.")

    assert not DIAGNOSTIC_FEATURES.intersection(MODEL_FEATURES)

    df[MODEL_FEATURES] = X

    print(f"Total samples: {len(df)}")
    print(f"Model features: {len(MODEL_FEATURES)}")

    return df


def create_models():
    logistic_regression = Pipeline([
        ("scaler", StandardScaler()),

        (
            "classifier",
            LogisticRegression(
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    random_forest = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return {
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest,
    }


def evaluate_cross_validation(models, X_train, y_train):
    print("\n" + "=" * 55)
    print("5-FOLD STRATIFIED CROSS VALIDATION")
    print("=" * 55)

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    cv_results = {}

    for model_name, model in models.items():
        print(f"\nEvaluating {model_name}...")

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )

        cv_results[model_name] = {}

        for metric in scoring:
            train_scores = scores[f"train_{metric}"]
            validation_scores = scores[f"test_{metric}"]

            train_mean = float(np.mean(train_scores))
            validation_mean = float(np.mean(validation_scores))
            validation_std = float(np.std(validation_scores))

            cv_results[model_name][metric] = {
                "train_mean": train_mean,
                "validation_mean": validation_mean,
                "validation_std": validation_std,
            }

            print(
                f"{metric}: "
                f"CV={validation_mean:.4f} "
                f"+/- {validation_std:.4f} "
                f"| Train={train_mean:.4f}"
            )

    return cv_results


def evaluate_validation(models, X_train, y_train, X_val, y_val):
    print("\n" + "=" * 55)
    print("MODEL COMPARISON ON VALIDATION SET")
    print("=" * 55)

    validation_results = {}

    for model_name, model in models.items():
        print(f"\nFitting {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        validation_results[model_name] = metrics

        print_metrics(model_name, metrics)

    return validation_results


def train_final_model(
    models,
    selected_model_name,
    train_df,
    validation_df,
    test_df,
):
    print("\n" + "=" * 55)
    print("FINAL MODEL TRAINING")
    print("=" * 55)

    train_val_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )

    X_train_val = train_val_df[MODEL_FEATURES]
    y_train_val = train_val_df["is_vulnerable"].astype(int)

    X_test = test_df[MODEL_FEATURES]
    y_test = test_df["is_vulnerable"].astype(int)

    final_model = clone(models[selected_model_name])

    final_model.fit(X_train_val, y_train_val)

    print(f"Selected model: {selected_model_name}")
    print(f"Final training samples: {len(X_train_val)}")

    print("\nEvaluating final model on held-out test set...")

    test_predictions = final_model.predict(X_test)

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
    )

    print_metrics(
        "FINAL TEST RESULTS",
        test_metrics,
    )

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "model": final_model,
        "model_name": selected_model_name,
        "feature_names": MODEL_FEATURES,
        "label_mapping": LABEL_MAPPING,
        "dataset": "CodeXGLUE Devign",
    }

    joblib.dump(
        artifact,
        MODEL_FILE,
    )

    print(f"\nSaved model: {MODEL_FILE}")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    confusion = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=["Actual Secure", "Actual Vulnerable"],
        columns=["Predicted Secure", "Predicted Vulnerable"],
    )

    confusion.to_csv(CONFUSION_FILE)

    return test_metrics, len(X_train_val)


def main():
    print("=" * 55)
    print("CODEMENTOR AI - MODEL TRAINING PIPELINE")
    print("=" * 55)

    df = load_dataset()

    train_df = df[df["split"] == "train"].copy()

    validation_df = df[
        df["split"] == "validation"
    ].copy()

    test_df = df[df["split"] == "test"].copy()

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["is_vulnerable"].astype(int)

    X_val = validation_df[MODEL_FEATURES]
    y_val = validation_df["is_vulnerable"].astype(int)

    print("\nDATA SPLITS")

    print(f"Train: {len(train_df)}")
    print(f"Validation: {len(validation_df)}")
    print(f"Test: {len(test_df)}")

    print("\nTRAIN CLASS DISTRIBUTION")
    print(y_train.value_counts().sort_index())

    models = create_models()

    cv_results = evaluate_cross_validation(
        models,
        X_train,
        y_train,
    )

    validation_results = evaluate_validation(
        models,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    selected_model_name = max(
        validation_results,
        key=lambda name: validation_results[name]["f1_macro"],
    )

    print("\n" + "=" * 55)
    print("MODEL SELECTION")
    print("=" * 55)

    print(f"Selected model: {selected_model_name}")



    test_metrics, final_train_size = train_final_model(
        models,
        selected_model_name,
        train_df,
        validation_df,
        test_df,
    )


    report = {
        "dataset": "CodeXGLUE Devign",
        "task": "Binary C vulnerability classification",
        "total_samples": len(df),
        "model_features": MODEL_FEATURES,
        "data_splits": {
            "train": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
            "final_training_samples": final_train_size,
        },
        "cross_validation": cv_results,
        "validation_results": validation_results,
        "selected_model": selected_model_name,
        "final_test_results": test_metrics,
    }


    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print("TRAINING PIPELINE COMPLETED")
    print("=" * 55)

    print(f"Selected model: {selected_model_name}")
    print(f"Model artifact: {MODEL_FILE}")
    print(f"Evaluation report: {REPORT_FILE}")
    print(f"Confusion matrix: {CONFUSION_FILE}")


if __name__ == "__main__":
    main()

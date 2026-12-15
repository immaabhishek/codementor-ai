
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_extractor import FEATURE_NAMES


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "code_risk_features.csv"
ARTIFACT_DIR = BASE_DIR / "ml" / "artifacts"
REPORT_DIR = BASE_DIR / "reports"
CANDIDATE_FILE = ARTIFACT_DIR / "tuned_candidate.joblib"
REPORT_FILE = REPORT_DIR / "tuning_report_v3.json"

MODEL_FEATURES = [
    name for name in FEATURE_NAMES
    if name not in {"syntax_error_count", "has_syntax_error"}
]

RANDOM_STATE = 42
CV_SPLITS = 3


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required = {
        "sample_id",
        "split",
        "is_vulnerable",
        *MODEL_FEATURES,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["sample_id"].isna().any():
        raise ValueError("Missing sample IDs found.")

    if df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs found.")

    if df["is_vulnerable"].isna().any():
        raise ValueError("Missing labels found.")

    if not set(df["is_vulnerable"].unique()).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1.")

    if not set(df["split"].unique()).issubset(
        {"train", "validation", "test"}
    ):
        raise ValueError("Unexpected dataset split found.")

    feature_data = df[MODEL_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    if feature_data.isna().any().any():
        raise ValueError("Missing or non-numeric model features found.")

    if not np.isfinite(feature_data.to_numpy()).all():
        raise ValueError("Non-finite feature values found.")

    train_df = df[df["split"] == "train"].copy()
    validation_df = df[df["split"] == "validation"].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError("Training or validation split is empty.")

    if train_df["is_vulnerable"].nunique() != 2:
        raise ValueError("Training data must contain both classes.")

    if validation_df["is_vulnerable"].nunique() != 2:
        raise ValueError("Validation data must contain both classes.")

    if train_df["is_vulnerable"].value_counts().min() < CV_SPLITS:
        raise ValueError("Not enough samples per class for cross-validation.")

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["is_vulnerable"].astype(int)

    X_val = validation_df[MODEL_FEATURES]
    y_val = validation_df["is_vulnerable"].astype(int)

    return X_train, y_train, X_val, y_val, train_df, validation_df


def get_metrics(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_macro": float(
            precision_score(y, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y, predictions, average="macro", zero_division=0)
        ),
        "precision_vulnerable": float(
            precision_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "recall_vulnerable": float(
            recall_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "f1_vulnerable": float(
            f1_score(y, predictions, pos_label=1, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "classification_report": classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["Secure", "Vulnerable"],
            output_dict=True,
            zero_division=0,
        ),
    }


def create_searches():
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    logistic_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])

    logistic_search = RandomizedSearchCV(
        estimator=logistic_pipeline,
        param_distributions={
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__class_weight": [None, "balanced"],
            "model__solver": ["lbfgs"],
        },
        n_iter=10,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        error_score="raise",
        refit=True,
    )

    forest_search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        param_distributions={
            "n_estimators": [200, 300, 400, 500],
            "max_depth": [None, 10, 20, 30, 40],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": [1, 2, 4, 6],
            "max_features": ["sqrt", "log2", 0.5],
            "class_weight": [None, "balanced", "balanced_subsample"],
        },
        n_iter=20,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        error_score="raise",
        refit=True,
    )

    return {
        "Logistic Regression": logistic_search,
        "Random Forest": forest_search,
    }


def main():
    print("=" * 60)
    print("CODEMENTOR AI - MODEL TUNING V3")
    print("=" * 60)

    X_train, y_train, X_val, y_val, train_df, validation_df = load_data()

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Model features: {len(MODEL_FEATURES)}")

    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_metrics = get_metrics(dummy, X_val, y_val)

    searches = create_searches()
    results = {}
    candidates = {}

    for model_name, search in searches.items():
        print(f"\nTuning {model_name}...")

        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        validation_metrics = get_metrics(best_model, X_val, y_val)

        results[model_name] = {
            "best_cv_macro_f1": float(search.best_score_),
            "best_parameters": search.best_params_,
            "validation_metrics": validation_metrics,
        }

        candidates[model_name] = best_model

        print(f"Best CV Macro F1: {search.best_score_:.4f}")
        print(
            f"Validation Macro F1: "
            f"{validation_metrics['f1_macro']:.4f}"
        )
        print(
            f"Validation ROC-AUC: "
            f"{validation_metrics['roc_auc']:.4f}"
        )
        print(
            f"Validation PR-AUC: "
            f"{validation_metrics['pr_auc']:.4f}"
        )

    selected_name = max(
        results,
        key=lambda name: results[name]["validation_metrics"]["f1_macro"],
    )

    selected_model = candidates[selected_name]

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = {
        "model": selected_model,
        "model_name": selected_name,
        "feature_names": MODEL_FEATURES,
        "label_mapping": {
            0: "Secure",
            1: "Vulnerable",
        },
        "dataset": "CodeXGLUE Devign",
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "selection_metric": "validation_macro_f1",
        "test_used_for_tuning": False,
        "cv_configuration": {
            "strategy": "StratifiedKFold",
            "splits": CV_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "validation_metrics": results[selected_name]["validation_metrics"],
    }

    joblib.dump(candidate, CANDIDATE_FILE)

    report = {
        "dataset": "CodeXGLUE Devign",
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "training_class_distribution": {
            str(k): int(v)
            for k, v in y_train.value_counts().sort_index().items()
        },
        "validation_class_distribution": {
            str(k): int(v)
            for k, v in y_val.value_counts().sort_index().items()
        },
        "cross_validation": {
            "strategy": "StratifiedKFold",
            "splits": CV_SPLITS,
            "scoring": "f1_macro",
            "random_state": RANDOM_STATE,
        },
        "dummy_baseline": dummy_metrics,
        "model_results": results,
        "selected_model": selected_name,
        "selection_metric": "validation_macro_f1",
        "test_used_for_tuning": False,
    }

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print(f"Selected model: {selected_name}")
    print(f"Candidate saved: {CANDIDATE_FILE}")
    print(f"Report saved: {REPORT_FILE}")
    print("Test split was not loaded or used.")
    print("=" * 60)


if __name__ == "__main__":
    main()

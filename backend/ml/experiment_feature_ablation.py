import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    fbeta_score,
)
from sklearn.model_selection import StratifiedGroupKFold


BACKEND_DIR = Path(__file__).resolve().parent.parent
FEATURE_FILE = BACKEND_DIR / "data" / "code_risk_features.csv"
METADATA_FILE = BACKEND_DIR / "data" / "code_risk_dataset_cleaned.csv"
CANDIDATE_FILE = BACKEND_DIR / "ml" / "artifacts" / "tuned_candidate.joblib"
REPORT_DIR = BACKEND_DIR / "reports"
RANDOM_STATE = 42
N_SPLITS = 3
THRESHOLD = 0.50

FEATURE_VIEWS = {
    "all_40_features": set(),
    "without_line_counts": {
        "total_lines",
        "non_empty_lines",
    },
    "without_volume_proxies": {
        "total_lines",
        "non_empty_lines",
        "function_count",
        "parameter_count",
        "declaration_count",
    },
}


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "threshold": THRESHOLD,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "vulnerable_precision": float(
            precision_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "vulnerable_recall": float(
            recall_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "vulnerable_f1": float(
            f1_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "vulnerable_f2": float(
            fbeta_score(y_true, predictions, beta=2, pos_label=1, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
    }


def load_data(feature_names):
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)
    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(CANDIDATE_FILE)

    feature_df = pd.read_csv(FEATURE_FILE)
    metadata_df = pd.read_csv(
        METADATA_FILE,
        usecols=["sample_id", "project", "commit_id"],
    )

    merged = feature_df.merge(
        metadata_df,
        on="sample_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise ValueError(f"Feature/metadata rows do not match: {counts}")

    merged = merged.drop(columns="_merge")

    required = set(feature_names) | {
        "sample_id",
        "is_vulnerable",
        "project",
        "commit_id",
    }
    missing = required - set(merged.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if merged[list(feature_names)].isna().any().any():
        raise ValueError("Missing values found in model features.")
    if merged["commit_id"].isna().any():
        raise ValueError("Missing commit IDs prevent grouped validation.")
    if merged["project"].isna().any():
        raise ValueError("Missing project names found.")
    if set(merged["is_vulnerable"].unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1.")

    return merged


def evaluate_direction(data, estimator, feature_names, source_project, target_project):
    source = data[data["project"] == source_project].reset_index(drop=True)
    target = data[data["project"] == target_project].reset_index(drop=True)

    if source.empty or target.empty:
        raise ValueError(f"Missing rows for {source_project} or {target_project}.")

    X_source = source[list(feature_names)]
    y_source = source["is_vulnerable"].astype(int).to_numpy()
    groups = source["commit_id"].astype(str).to_numpy()

    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError(f"Not enough unique commits in {source_project}.")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = np.full(len(source), np.nan, dtype=float)
    fold_details = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X_source, y_source, groups),
        start=1,
    ):
        train_groups = set(groups[train_indices])
        validation_groups = set(groups[validation_indices])
        overlap = train_groups.intersection(validation_groups)
        if overlap:
            raise RuntimeError(
                f"Commit leakage detected in {source_project}, fold {fold_number}."
            )

        fold_model = clone(estimator)
        fold_model.fit(
            X_source.iloc[train_indices],
            y_source[train_indices],
        )
        oof_probabilities[validation_indices] = fold_model.predict_proba(
            X_source.iloc[validation_indices]
        )[:, 1]

        fold_details.append({
            "fold": fold_number,
            "training_samples": int(len(train_indices)),
            "validation_samples": int(len(validation_indices)),
            "training_commits": int(len(train_groups)),
            "validation_commits": int(len(validation_groups)),
            "commit_overlap": 0,
        })

    if np.isnan(oof_probabilities).any():
        raise RuntimeError(f"Incomplete out-of-fold predictions for {source_project}.")

    source_oof_metrics = calculate_metrics(y_source, oof_probabilities)

    final_model = clone(estimator)
    final_model.fit(X_source, y_source)

    X_target = target[list(feature_names)]
    y_target = target["is_vulnerable"].astype(int).to_numpy()
    target_probabilities = final_model.predict_proba(X_target)[:, 1]
    target_metrics = calculate_metrics(y_target, target_probabilities)

    return {
        "source_project": source_project,
        "target_project": target_project,
        "source_samples": int(len(source)),
        "target_samples": int(len(target)),
        "source_unique_commits": int(source["commit_id"].nunique()),
        "target_unique_commits": int(target["commit_id"].nunique()),
        "source_oof_metrics_at_0_50": source_oof_metrics,
        "source_grouped_cv_folds": fold_details,
        "target_metrics_at_0_50": target_metrics,
    }


def main():
    print("=" * 76)
    print("CODEMENTOR AI - CONTROLLED FEATURE ABLATION")
    print("=" * 76)
    print("Threshold is fixed at 0.50; no target-project threshold tuning.")
    print("Existing production artifacts and source datasets will not be modified.")

    candidate = joblib.load(CANDIDATE_FILE)
    estimator = candidate["model"]
    original_features = list(candidate["feature_names"])

    data = load_data(original_features)
    projects = sorted(data["project"].unique().tolist())

    if len(projects) != 2:
        raise ValueError(f"Expected exactly two projects, found: {projects}")

    print(f"Matched samples: {len(data)}")
    print(f"Projects: {', '.join(projects)}")
    print(f"Candidate estimator: {candidate['model_name']}")
    print(f"Original features: {len(original_features)}")

    results = []

    for view_name, excluded_features in FEATURE_VIEWS.items():
        selected_features = [
            name for name in original_features if name not in excluded_features
        ]
        if not selected_features:
            raise ValueError(f"Feature view {view_name} has no features left.")

        print("\n" + "=" * 76)
        print(f"FEATURE VIEW: {view_name}")
        print(f"Features retained: {len(selected_features)}")
        print(f"Features removed: {sorted(excluded_features)}")
        print("=" * 76)

        for source_project, target_project in [
            (projects[0], projects[1]),
            (projects[1], projects[0]),
        ]:
            print(f"\nTRAIN: {source_project} | TEST: {target_project}")
            result = evaluate_direction(
                data,
                estimator,
                selected_features,
                source_project,
                target_project,
            )
            result["feature_view"] = view_name
            result["feature_count"] = len(selected_features)
            result["excluded_features"] = sorted(excluded_features)
            results.append(result)

            metrics = result["target_metrics_at_0_50"]
            print(f"Target accuracy: {metrics['accuracy']:.4f}")
            print(f"Target macro F1: {metrics['macro_f1']:.4f}")
            print(
                "Vulnerable precision/recall: "
                f"{metrics['vulnerable_precision']:.4f}/"
                f"{metrics['vulnerable_recall']:.4f}"
            )
            print(f"Target ROC-AUC: {metrics['roc_auc']:.4f}")
            print(f"Target PR-AUC: {metrics['pr_auc']:.4f}")
            print(f"Confusion matrix: {metrics['confusion_matrix']}")

    report = {
        "evaluation_name": "Controlled cross-project feature ablation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": candidate.get("dataset", "Unknown"),
        "candidate_model": candidate["model_name"],
        "candidate_hyperparameters": estimator.get_params(),
        "projects": projects,
        "threshold": THRESHOLD,
        "cv_method": "StratifiedGroupKFold grouped by commit, source project only",
        "feature_views": {
            name: {
                "feature_count": len([
                    feature for feature in original_features
                    if feature not in excluded
                ]),
                "excluded_features": sorted(excluded),
            }
            for name, excluded in FEATURE_VIEWS.items()
        },
        "methodology": (
            "Each direction trains only on one source project. Source-project "
            "out-of-fold metrics use commit-grouped folds. A fresh estimator "
            "is then fitted on all source-project rows and evaluated on the "
            "other project. The target threshold is fixed at 0.50 for all "
            "feature views, so target labels are not used for threshold selection."
        ),
        "limitations": [
            "Both projects and candidate hyperparameters were involved in prior model-development experiments.",
            "This is exploratory cross-project diagnosis, not pristine independent validation.",
            "Only two C repositories are available; results do not establish generalization to other repositories or languages.",
            "Feature ablation is diagnostic and does not by itself prove causal feature reliance.",
        ],
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = REPORT_DIR / f"feature_ablation_{timestamp}.json"
    with report_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\n" + "=" * 76)
    print("FEATURE ABLATION COMPLETED")
    print("=" * 76)
    print(f"Report saved to: {report_file}")
    print("No production model artifact or source dataset was modified.")


if __name__ == "__main__":
    main()

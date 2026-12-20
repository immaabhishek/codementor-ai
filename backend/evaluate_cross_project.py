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
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


BASE_DIR = Path(__file__).resolve().parent
FEATURE_FILE = BASE_DIR / "data" / "code_risk_features.csv"
METADATA_FILE = BASE_DIR / "data" / "code_risk_dataset_cleaned.csv"
CANDIDATE_FILE = BASE_DIR / "ml" / "artifacts" / "tuned_candidate.joblib"
REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
CV_FOLDS = 5
BETA = 2
MIN_VULNERABLE_PRECISION = 0.50
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.01), 2)


def load_data():
    for path in [FEATURE_FILE, METADATA_FILE, CANDIDATE_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading feature data and project metadata...")
    features = pd.read_csv(FEATURE_FILE)
    metadata = pd.read_csv(
        METADATA_FILE,
        usecols=["sample_id", "project", "commit_id", "split"],
    )

    if features["sample_id"].isna().any() or features["sample_id"].duplicated().any():
        raise ValueError("Feature dataset contains missing or duplicate sample IDs.")

    if metadata["sample_id"].isna().any() or metadata["sample_id"].duplicated().any():
        raise ValueError("Metadata contains missing or duplicate sample IDs.")

    merged = features.merge(
        metadata,
        on="sample_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"Could not match {unmatched} feature rows to metadata.")

    merged = merged.drop(columns=["_merge"])

    if merged["project"].isna().any() or merged["commit_id"].isna().any():
        raise ValueError("Project or commit metadata contains missing values.")

    if merged["is_vulnerable"].isna().any():
        raise ValueError("Missing target labels found.")

    labels = set(pd.to_numeric(merged["is_vulnerable"], errors="raise").unique())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, found {labels}.")

    project_names = sorted(merged["project"].astype(str).unique().tolist())
    if len(project_names) != 2:
        raise ValueError(
            f"Expected exactly two projects for cross-project evaluation, found {project_names}."
        )

    candidate = joblib.load(CANDIDATE_FILE)
    required_keys = {"model", "model_name", "feature_names"}
    missing_keys = required_keys - set(candidate)
    if missing_keys:
        raise ValueError(f"Candidate artifact is missing keys: {sorted(missing_keys)}")

    feature_names = candidate["feature_names"]
    missing_features = set(feature_names) - set(merged.columns)
    if missing_features:
        raise ValueError(
            f"Feature dataset is missing model features: {sorted(missing_features)}"
        )

    X = merged[feature_names].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in model features.")

    merged[feature_names] = X
    merged["is_vulnerable"] = pd.to_numeric(
        merged["is_vulnerable"], errors="raise"
    ).astype(int)
    merged["commit_id"] = merged["commit_id"].astype(str)

    print(f"Matched feature rows: {len(merged)}")
    print(f"Model features: {len(feature_names)}")
    print(f"Projects: {', '.join(project_names)}")
    print(f"Model configuration source: {candidate['model_name']} candidate")

    return merged, candidate, project_names


def select_threshold(model, X_validation, y_validation):
    probabilities = model.predict_proba(X_validation)
    vulnerable_index = list(model.classes_).index(1)
    probabilities = probabilities[:, vulnerable_index]

    eligible = []

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)
        vulnerable_precision = precision_score(
            y_validation,
            predictions,
            pos_label=1,
            zero_division=0,
        )
        vulnerable_f2 = fbeta_score(
            y_validation,
            predictions,
            beta=BETA,
            pos_label=1,
            zero_division=0,
        )

        if vulnerable_precision >= MIN_VULNERABLE_PRECISION:
            eligible.append({
                "threshold": float(threshold),
                "precision_vulnerable": float(vulnerable_precision),
                "f2_vulnerable": float(vulnerable_f2),
                "recall_vulnerable": float(
                    recall_score(
                        y_validation,
                        predictions,
                        pos_label=1,
                        zero_division=0,
                    )
                ),
            })

    if not eligible:
        raise ValueError(
            "No validation threshold met the minimum vulnerable precision "
            f"constraint of {MIN_VULNERABLE_PRECISION:.2f}."
        )

    return max(
        eligible,
        key=lambda item: (
            item["f2_vulnerable"],
            item["precision_vulnerable"],
        ),
    )


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(
            precision_score(
                y_true, predictions, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, predictions, average="macro", zero_division=0
            )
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
            fbeta_score(
                y_true, predictions, beta=BETA, pos_label=1, zero_division=0
            )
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


def evaluate_direction(data, candidate, source_project, target_project):
    source = data[data["project"] == source_project].reset_index(drop=True)
    target = data[data["project"] == target_project].reset_index(drop=True)
    feature_names = candidate["feature_names"]
    base_model = candidate["model"]

    if source.empty or target.empty:
        raise ValueError("Source or target project has no samples.")

    source_commits = set(source["commit_id"])
    target_commits = set(target["commit_id"])
    cross_project_commit_overlap = len(source_commits & target_commits)

    if cross_project_commit_overlap:
        raise ValueError(
            f"Found {cross_project_commit_overlap} commit IDs shared by "
            f"{source_project} and {target_project}."
        )

    X_source = source[feature_names]
    y_source = source["is_vulnerable"]
    groups = source["commit_id"]

    splitter = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    selected_fold = None
    for train_indices, validation_indices in splitter.split(
        X_source, y_source, groups
    ):
        y_train_fold = y_source.iloc[train_indices]
        y_validation_fold = y_source.iloc[validation_indices]

        if y_train_fold.nunique() == 2 and y_validation_fold.nunique() == 2:
            selected_fold = (train_indices, validation_indices)
            break

    if selected_fold is None:
        raise ValueError(
            f"Could not create a grouped validation fold with both classes for {source_project}."
        )

    train_indices, validation_indices = selected_fold
    X_train_fold = X_source.iloc[train_indices]
    y_train_fold = y_source.iloc[train_indices]
    X_validation = X_source.iloc[validation_indices]
    y_validation = y_source.iloc[validation_indices]

    train_commit_ids = set(groups.iloc[train_indices])
    validation_commit_ids = set(groups.iloc[validation_indices])
    internal_commit_overlap = len(train_commit_ids & validation_commit_ids)

    if internal_commit_overlap:
        raise ValueError("Commit overlap detected between grouped training and validation.")

    threshold_model = clone(base_model)
    threshold_model.fit(X_train_fold, y_train_fold)
    threshold_result = select_threshold(
        threshold_model,
        X_validation,
        y_validation,
    )
    selected_threshold = threshold_result["threshold"]

    final_model = clone(base_model)
    final_model.fit(X_source, y_source)

    X_target = target[feature_names]
    y_target = target["is_vulnerable"]
    vulnerable_index = list(final_model.classes_).index(1)
    target_probabilities = final_model.predict_proba(X_target)[:, vulnerable_index]

    selected_threshold_metrics = calculate_metrics(
        y_target,
        target_probabilities,
        selected_threshold,
    )
    default_threshold_metrics = calculate_metrics(
        y_target,
        target_probabilities,
        0.50,
    )

    split_distribution = (
        target.groupby("split").size().astype(int).to_dict()
        if "split" in target.columns
        else {}
    )

    result = {
        "source_project": source_project,
        "target_project": target_project,
        "source_samples": int(len(source)),
        "target_samples": int(len(target)),
        "source_unique_commits": int(len(source_commits)),
        "target_unique_commits": int(len(target_commits)),
        "source_class_distribution": {
            str(key): int(value)
            for key, value in y_source.value_counts().sort_index().items()
        },
        "target_class_distribution": {
            str(key): int(value)
            for key, value in y_target.value_counts().sort_index().items()
        },
        "threshold_selection": {
            "method": "StratifiedGroupKFold by commit within source project",
            "training_samples_for_threshold": int(len(train_indices)),
            "validation_samples_for_threshold": int(len(validation_indices)),
            "training_commits_for_threshold": int(len(train_commit_ids)),
            "validation_commits_for_threshold": int(len(validation_commit_ids)),
            "commit_overlap_between_training_and_validation": internal_commit_overlap,
            "minimum_vulnerable_precision": MIN_VULNERABLE_PRECISION,
            "objective": f"F{BETA} vulnerable",
            "selected_validation_metrics": threshold_result,
        },
        "commit_overlap_between_source_and_target": cross_project_commit_overlap,
        "target_original_split_distribution": split_distribution,
        "target_metrics_selected_threshold": selected_threshold_metrics,
        "target_metrics_default_threshold": default_threshold_metrics,
    }

    return result


def main():
    print("=" * 72)
    print("CODEMENTOR AI - EXPLORATORY CROSS-PROJECT EVALUATION")
    print("=" * 72)

    data, candidate, projects = load_data()
    first_project, second_project = projects

    model = candidate["model"]
    safe_params = {
        key: value if isinstance(value, (str, int, float, bool, type(None))) else repr(value)
        for key, value in model.get_params().items()
    }

    directions = [
        (first_project, second_project),
        (second_project, first_project),
    ]

    results = []
    for source_project, target_project in directions:
        print("\n" + "=" * 72)
        print(f"TRAIN: {source_project} | EVALUATE: {target_project}")
        print("=" * 72)

        result = evaluate_direction(
            data,
            candidate,
            source_project,
            target_project,
        )
        results.append(result)

        metrics = result["target_metrics_selected_threshold"]
        print(f"Source samples: {result['source_samples']}")
        print(f"Target samples: {result['target_samples']}")
        print(
            "Selected threshold: "
            f"{result['threshold_selection']['selected_validation_metrics']['threshold']:.2f}"
        )
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['f1_macro']:.4f}")
        print(f"Vulnerable precision: {metrics['precision_vulnerable']:.4f}")
        print(f"Vulnerable recall: {metrics['recall_vulnerable']:.4f}")
        print(f"Vulnerable F2: {metrics['f2_vulnerable']:.4f}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"PR-AUC: {metrics['pr_auc']:.4f}")
        print("Confusion matrix:")
        print(metrics["confusion_matrix"])

    report = {
        "evaluation_name": "Exploratory cross-project evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": candidate.get("dataset", "Unknown"),
        "model_name": candidate["model_name"],
        "model_class": type(model).__name__,
        "model_parameters": safe_params,
        "feature_count": len(candidate["feature_names"]),
        "total_samples": int(len(data)),
        "projects": projects,
        "methodology": (
            "For each direction, a fresh clone of the candidate estimator is trained "
            "only on the source project. A commit-grouped validation fold from the "
            "source project selects the vulnerable-class F2 threshold subject to a "
            "minimum precision constraint. The estimator is then refit on all source "
            "project rows and evaluated on the other project."
        ),
        "important_limitations": [
            "This is not a pristine independent holdout. Both projects were used in earlier model-development experiments.",
            "The candidate estimator hyperparameters and feature design were selected during prior experiments involving this dataset.",
            "The target project is kept out of fitting and threshold selection within this evaluation run, but prior exposure means these results are exploratory diagnostics only.",
            "The two-project dataset does not establish generalization to unrelated repositories, languages, or real-world security outcomes.",
        ],
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = REPORT_DIR / f"cross_project_evaluation_{timestamp}.json"
    with report_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 72)
    print("CROSS-PROJECT EVALUATION COMPLETED")
    print("=" * 72)
    print(f"Report saved to: {report_file}")
    print("No existing model artifact or dataset was modified.")
    print("Interpretation: exploratory cross-project diagnostic, not pristine holdout.")


if __name__ == "__main__":
    main()

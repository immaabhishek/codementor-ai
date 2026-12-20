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


BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR.parent
FEATURE_FILE = BACKEND_DIR / "data" / "code_risk_features.csv"
METADATA_FILE = BACKEND_DIR / "data" / "code_risk_dataset_cleaned.csv"
CANDIDATE_FILE = BASE_DIR / "artifacts" / "tuned_candidate.joblib"
REPORT_DIR = BACKEND_DIR / "reports"

RANDOM_STATE = 42
CV_SPLITS = 3
MIN_VULNERABLE_PRECISION = 0.50
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)
PROJECTS = ("FFmpeg", "qemu")

RATE_FEATURES = {
    "parameter_count",
    "declaration_count",
    "loop_count",
    "for_loop_count",
    "while_loop_count",
    "do_while_loop_count",
    "if_count",
    "switch_count",
    "ternary_count",
    "case_count",
    "function_call_count",
    "unique_function_call_count",
    "array_access_count",
    "pointer_dereference_count",
    "pointer_member_access_count",
    "pointer_declaration_count",
    "assignment_count",
    "update_count",
    "binary_expression_count",
    "unary_expression_count",
    "return_count",
    "break_count",
    "continue_count",
    "goto_count",
    "preprocessor_directive_count",
    "null_check_count",
    "comparison_count",
    "division_modulo_count",
    "sizeof_count",
    "cast_expression_count",
}

SIZE_FEATURES = {"total_lines", "non_empty_lines"}


def load_data():
    for path in (FEATURE_FILE, METADATA_FILE, CANDIDATE_FILE):
        if not path.exists():
            raise FileNotFoundError(path)

    features_df = pd.read_csv(FEATURE_FILE)
    metadata_df = pd.read_csv(
        METADATA_FILE,
        usecols=["sample_id", "project", "commit_id"],
    )

    merged = features_df.merge(
        metadata_df,
        on="sample_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        missing_count = int((merged["_merge"] != "both").sum())
        raise ValueError(
            f"Feature/metadata join failed for {missing_count} samples."
        )

    merged = merged.drop(columns=["_merge"])

    if merged["commit_id"].isna().any():
        raise ValueError("Missing commit IDs prevent grouped evaluation.")

    if set(merged["project"].unique()) != set(PROJECTS):
        raise ValueError("Expected exactly FFmpeg and qemu projects.")

    candidate = joblib.load(CANDIDATE_FILE)
    feature_names = candidate["feature_names"]
    missing_features = set(feature_names) - set(merged.columns)

    if missing_features:
        raise ValueError(
            f"Candidate features missing from dataset: {sorted(missing_features)}"
        )

    return merged, candidate, feature_names


def make_feature_views(data, feature_names):
    raw_features = data[feature_names].apply(pd.to_numeric, errors="raise")

    rate_features = RATE_FEATURES.intersection(feature_names)
    size_features = SIZE_FEATURES.intersection(feature_names)

    if not rate_features:
        raise ValueError("No configured count features found for normalization.")

    normalized = raw_features.drop(
        columns=sorted(rate_features | size_features),
    ).copy()

    denominator = raw_features["non_empty_lines"].clip(lower=1)

    for feature in sorted(rate_features):
        normalized[f"{feature}_per_100_lines"] = (
            raw_features[feature] * 100.0 / denominator
        )

    if not np.isfinite(normalized.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in normalized features.")

    return {
        "raw_counts": raw_features,
        "normalized_counts_per_100_lines": normalized,
    }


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
            fbeta_score(y_true, predictions, beta=2, pos_label=1, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
    }


def select_threshold(y_true, probabilities):
    eligible = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(y_true, probabilities, threshold)
        if metrics["precision_vulnerable"] >= MIN_VULNERABLE_PRECISION:
            eligible.append(metrics)

    if not eligible:
        return 0.50, {
            "selection_note": (
                "No out-of-fold threshold met the minimum precision; "
                "default threshold 0.50 was used."
            )
        }

    selected = max(
        eligible,
        key=lambda item: (
            item["f2_vulnerable"],
            item["precision_vulnerable"],
        ),
    )

    return selected["threshold"], {
        "selection_note": "Selected using source-project out-of-fold predictions.",
        "selected_validation_metrics": selected,
        "eligible_threshold_count": len(eligible),
        "minimum_vulnerable_precision": MIN_VULNERABLE_PRECISION,
    }


def evaluate_direction(data, candidate, X_all, feature_view_name, source, target):
    source_mask = data["project"] == source
    target_mask = data["project"] == target

    source_indices = np.flatnonzero(source_mask.to_numpy())
    target_indices = np.flatnonzero(target_mask.to_numpy())

    X_source = X_all.iloc[source_indices].reset_index(drop=True)
    y_source = data.iloc[source_indices]["is_vulnerable"].astype(int).reset_index(drop=True)
    groups_source = data.iloc[source_indices]["commit_id"].astype(str).reset_index(drop=True)

    X_target = X_all.iloc[target_indices]
    y_target = data.iloc[target_indices]["is_vulnerable"].astype(int)

    if y_source.nunique() != 2 or y_target.nunique() != 2:
        raise ValueError(f"Both classes must exist in {source} and {target}.")

    splitter = StratifiedGroupKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    out_of_fold_probabilities = np.full(len(X_source), np.nan, dtype=float)
    fold_summaries = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X_source, y_source, groups_source),
        start=1,
    ):
        fold_model = clone(candidate["model"])
        fold_model.fit(
            X_source.iloc[train_indices],
            y_source.iloc[train_indices],
        )
        probabilities = fold_model.predict_proba(
            X_source.iloc[validation_indices]
        )[:, 1]
        out_of_fold_probabilities[validation_indices] = probabilities

        train_groups = set(groups_source.iloc[train_indices])
        validation_groups = set(groups_source.iloc[validation_indices])
        overlap = len(train_groups & validation_groups)

        if overlap:
            raise RuntimeError("Commit overlap detected inside grouped CV.")

        fold_summaries.append({
            "fold": fold_number,
            "training_samples": int(len(train_indices)),
            "validation_samples": int(len(validation_indices)),
            "training_commits": int(len(train_groups)),
            "validation_commits": int(len(validation_groups)),
            "commit_overlap": overlap,
        })

    if np.isnan(out_of_fold_probabilities).any():
        raise RuntimeError("Some source samples did not receive OOF predictions.")

    selected_threshold, threshold_details = select_threshold(
        y_source,
        out_of_fold_probabilities,
    )

    final_model = clone(candidate["model"])
    final_model.fit(X_source, y_source)
    target_probabilities = final_model.predict_proba(X_target)[:, 1]

    selected_metrics = calculate_metrics(
        y_target,
        target_probabilities,
        selected_threshold,
    )
    default_metrics = calculate_metrics(
        y_target,
        target_probabilities,
        0.50,
    )

    return {
        "feature_view": feature_view_name,
        "source_project": source,
        "target_project": target,
        "source_samples": int(len(X_source)),
        "target_samples": int(len(X_target)),
        "source_unique_commits": int(groups_source.nunique()),
        "target_unique_commits": int(data.iloc[target_indices]["commit_id"].nunique()),
        "feature_count": int(X_all.shape[1]),
        "threshold_selection": {
            "method": "StratifiedGroupKFold out-of-fold predictions grouped by commit",
            "folds": fold_summaries,
            "selected_threshold": float(selected_threshold),
            **threshold_details,
        },
        "target_metrics_selected_threshold": selected_metrics,
        "target_metrics_default_threshold": default_metrics,
    }


def main():
    print("=" * 76)
    print("CODEMENTOR AI - RAW VS NORMALIZED FEATURE EXPERIMENT")
    print("=" * 76)
    print("This experiment does not modify the production model or source datasets.")

    data, candidate, feature_names = load_data()
    feature_views = make_feature_views(data, feature_names)

    print(f"Matched samples: {len(data)}")
    print(f"Candidate model: {candidate['model_name']}")
    print(f"Original feature count: {len(feature_names)}")
    print(f"Raw feature count: {feature_views['raw_counts'].shape[1]}")
    print(
        "Normalized feature count: "
        f"{feature_views['normalized_counts_per_100_lines'].shape[1]}"
    )
    print(f"Grouped CV folds: {CV_SPLITS}")

    results = []
    feature_view_mapping = {
        "raw_counts": feature_views["raw_counts"],
        "normalized_counts_per_100_lines": feature_views[
            "normalized_counts_per_100_lines"
        ],
    }

    for feature_view_name, X_all in feature_view_mapping.items():
        for source, target in (("FFmpeg", "qemu"), ("qemu", "FFmpeg")):
            print("\n" + "=" * 76)
            print(f"FEATURES: {feature_view_name} | TRAIN: {source} | TEST: {target}")
            print("=" * 76)

            result = evaluate_direction(
                data,
                candidate,
                X_all,
                feature_view_name,
                source,
                target,
            )
            results.append(result)

            selected = result["target_metrics_selected_threshold"]
            default = result["target_metrics_default_threshold"]

            print(f"Selected threshold: {selected['threshold']:.2f}")
            print(f"Selected-threshold accuracy: {selected['accuracy']:.4f}")
            print(f"Selected-threshold macro F1: {selected['f1_macro']:.4f}")
            print(
                "Selected-threshold vulnerable precision/recall: "
                f"{selected['precision_vulnerable']:.4f}/"
                f"{selected['recall_vulnerable']:.4f}"
            )
            print(f"Selected-threshold ROC-AUC: {selected['roc_auc']:.4f}")
            print(f"Selected-threshold PR-AUC: {selected['pr_auc']:.4f}")
            print(f"Default-threshold macro F1: {default['f1_macro']:.4f}")
            print(f"Default-threshold vulnerable recall: {default['recall_vulnerable']:.4f}")
            print("Selected-threshold confusion matrix:")
            print(selected["confusion_matrix"])

    report = {
        "evaluation_name": "Raw versus normalized feature cross-project experiment",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "CodeXGLUE Devign",
        "candidate_model": candidate["model_name"],
        "candidate_hyperparameters": candidate["model"].get_params(),
        "projects": list(PROJECTS),
        "original_feature_count": len(feature_names),
        "feature_views": {
            "raw_counts": {
                "description": "Original 40 candidate features without transformations.",
                "feature_count": int(feature_views["raw_counts"].shape[1]),
            },
            "normalized_counts_per_100_lines": {
                "description": (
                    "Length columns and selected raw count columns are removed; "
                    "selected counts are replaced by counts per 100 non-empty lines. "
                    "Rare security API counters and nesting depth remain raw."
                ),
                "feature_count": int(
                    feature_views["normalized_counts_per_100_lines"].shape[1]
                ),
            },
        },
        "methodology": (
            "For each direction, source-project out-of-fold probabilities are generated "
            "using StratifiedGroupKFold grouped by commit. Threshold is selected only "
            "from source-project OOF probabilities, then a fresh clone is fitted on "
            "all source-project rows and evaluated on the target project. The candidate "
            "hyperparameters were selected in prior experiments involving both projects; "
            "therefore this is exploratory, not pristine independent validation."
        ),
        "important_limitations": [
            "Both projects were involved in earlier model-development experiments.",
            "Candidate hyperparameters were selected before this experiment using prior data splits.",
            "Only two projects are available; results do not establish generalization to unrelated repositories.",
            "Normalized features are an experimental feature view, not a production feature schema.",
        ],
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = REPORT_DIR / f"raw_vs_normalized_features_{timestamp}.json"

    with report_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\n" + "=" * 76)
    print("EXPERIMENT COMPLETED")
    print("=" * 76)
    print(f"Report saved to: {report_file}")
    print("No production model artifact or source dataset was modified.")


if __name__ == "__main__":
    main()

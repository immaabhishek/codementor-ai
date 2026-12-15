
import joblib
import pandas as pd

from pathlib import Path
from sklearn.inspection import permutation_importance


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR.parent / "data" / "code_risk_features.csv"
MODEL_FILE = BASE_DIR / "artifacts" / "tuned_candidate.joblib"
REPORT_DIR = BASE_DIR.parent / "reports"
OUTPUT_FILE = REPORT_DIR / "permutation_importance.csv"


def main():

    print("Loading model and validation data...")

    artifact = joblib.load(MODEL_FILE)
    model = artifact["model"]
    feature_names = artifact["feature_names"]

    df = pd.read_csv(DATASET_FILE)
    validation_df = df[df["split"] == "validation"].copy()

    X_val = validation_df[feature_names].astype(float)
    y_val = validation_df["is_vulnerable"].astype(int)

    print("Calculating permutation importance...")

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="f1_macro",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    importance_df.to_csv(OUTPUT_FILE, index=False)

    print("\nTOP 15 PERMUTATION FEATURES")
    print(
        importance_df.head(15).round(5).to_string(index=False)
    )

    print("\nFull report saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()

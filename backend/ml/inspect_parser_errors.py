
from pathlib import Path

import pandas as pd

from feature_extractor import extract_c_features


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR.parent
    / "data"
    / "code_risk_dataset_cleaned.csv"
)

REPORT_DIR = BASE_DIR.parent / "reports"

REPORT_FILE = REPORT_DIR / "parser_error_samples.csv"

SAMPLES_PER_SPLIT = 30


def main():

    print("Loading cleaned dataset...")

    df = pd.read_csv(
        DATASET_FILE,
        usecols=[
            "sample_id",
            "code",
            "split",
            "is_vulnerable"
        ]
    )

    sampled = (
        df.groupby("split", group_keys=False)
        .sample(
            n=SAMPLES_PER_SPLIT,
            random_state=42
        )
    )

    errors = []

    print("\nInspecting parser errors...")

    for row in sampled.itertuples(index=False):

        features = extract_c_features(row.code)

        if features["has_syntax_error"] == 1:

            preview = " ".join(row.code.split())

            errors.append({
                "sample_id": row.sample_id,
                "split": row.split,
                "is_vulnerable": row.is_vulnerable,
                "syntax_error_count": features[
                    "syntax_error_count"
                ],
                "code_preview": preview[:250]
            })

    error_df = pd.DataFrame(errors)

    print("\nPARSER ERROR SUMMARY")
    print("=" * 45)

    print(f"Samples tested: {len(sampled)}")
    print(f"Parser errors: {len(error_df)}")

    if error_df.empty:
        print("No parser errors found.")
        return

    print("\nERRORS BY SPLIT AND LABEL")

    print(
        pd.crosstab(
            error_df["split"],
            error_df["is_vulnerable"]
        )
    )

    print("\nFAILED SAMPLE DETAILS")

    for row in error_df.itertuples(index=False):

        print(f"\nSample ID: {row.sample_id}")
        print(f"Split: {row.split}")
        print(f"Label: {row.is_vulnerable}")
        print(f"Syntax errors: {row.syntax_error_count}")
        print(f"Code preview: {row.code_preview}")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    error_df.to_csv(
        REPORT_FILE,
        index=False
    )

    print("\nReport saved:")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()

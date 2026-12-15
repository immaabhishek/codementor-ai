
from pathlib import Path

import pandas as pd

from feature_extractor import extract_c_features


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR.parent
    / "data"
    / "code_risk_dataset_cleaned.csv"
)

SAMPLES_PER_SPLIT = 30


def main():

    print("Loading cleaned dataset...")

    df = pd.read_csv(
        DATASET_FILE,
        usecols=["code", "split", "is_vulnerable"]
    )

    sampled = (
        df.groupby("split", group_keys=False)
        .sample(
            n=SAMPLES_PER_SPLIT,
            random_state=42
        )
    )

    results = []

    print("\nExtracting features from real C samples...")

    for _, row in sampled.iterrows():

        features = extract_c_features(row["code"])

        results.append({
            "split": row["split"],
            "label": row["is_vulnerable"],
            **features
        })

    result_df = pd.DataFrame(results)

    print("\nFEATURE EXTRACTION SUMMARY")
    print("=" * 45)

    print(f"Total samples tested: {len(result_df)}")

    print(
        "Expected features:",
        len(result_df.columns) - 2
    )

    print(
        "Samples with syntax errors:",
        int(result_df["has_syntax_error"].sum())
    )

    print(
        "Successful parses:",
        int((result_df["has_syntax_error"] == 0).sum())
    )

    print("\nRESULTS BY SPLIT")

    for split, group in result_df.groupby("split"):

        print(f"\n{split.upper()}")

        print(f"Samples: {len(group)}")

        print(
            "Syntax errors:",
            int(group["has_syntax_error"].sum())
        )

        print(
            "Average loops:",
            round(group["loop_count"].mean(), 2)
        )

        print(
            "Average functions:",
            round(group["function_count"].mean(), 2)
        )

    print("\nFEATURE STATISTICS")

    print(
        result_df.drop(
            columns=["split", "label"]
        ).describe().round(2)
    )

    print("\nValidation completed.")


if __name__ == "__main__":
    main()

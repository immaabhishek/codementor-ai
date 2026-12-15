
from pathlib import Path

import numpy as np
import pandas as pd

from feature_extractor import FEATURE_NAMES


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR.parent
    / "data"
    / "code_risk_features.csv"
)

DIAGNOSTIC_COLUMNS = {
    "parser_syntax_error_count",
    "parser_has_syntax_error",
}

DIAGNOSTIC_FEATURES = {
    "syntax_error_count",
    "has_syntax_error",
}

MODEL_FEATURES = [
    feature
    for feature in FEATURE_NAMES
    if feature not in DIAGNOSTIC_FEATURES
]

EXPECTED_ROWS = 27198

EXPECTED_SPLITS = {
    "train": 21750,
    "validation": 2723,
    "test": 2725,
}


def main():

    print("=" * 55)
    print("FEATURE DATASET QUALITY VALIDATION")
    print("=" * 55)

    if not DATASET_FILE.exists():
        raise FileNotFoundError(DATASET_FILE)

    df = pd.read_csv(DATASET_FILE)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")

    print("Shape:", df.shape)

    assert len(df) == EXPECTED_ROWS, (
        "Unexpected dataset row count."
    )

    # 2. Column validation
    print("\n2. COLUMN VALIDATION")

    metadata_columns = {
        "sample_id",
        "split",
        "is_vulnerable",
    }

    expected_columns = (
        metadata_columns
        | set(MODEL_FEATURES)
        | DIAGNOSTIC_COLUMNS
    )

    missing_columns = expected_columns - set(df.columns)

    unexpected_columns = set(df.columns) - expected_columns

    print("Missing columns:", missing_columns)
    print("Unexpected columns:", unexpected_columns)

    assert not missing_columns
    assert not unexpected_columns

    print("Total model features:", len(MODEL_FEATURES))
    print("Diagnostic columns:", len(DIAGNOSTIC_COLUMNS))

    # 3. Missing values
    print("\n3. MISSING VALUES")

    missing_values = int(df.isna().sum().sum())

    print("Total missing values:", missing_values)

    assert missing_values == 0

    # 4. Unique sample IDs
    print("\n4. SAMPLE ID VALIDATION")

    duplicate_ids = int(
        df["sample_id"].duplicated().sum()
    )

    print("Duplicate sample IDs:", duplicate_ids)

    assert duplicate_ids == 0

    # 5. Split distribution
    print("\n5. SPLIT DISTRIBUTION")

    actual_splits = df["split"].value_counts().to_dict()

    for split, expected in EXPECTED_SPLITS.items():

        actual = actual_splits.get(split, 0)

        print(f"{split}: {actual} (expected {expected})")

        assert actual == expected

    assert set(actual_splits) == set(EXPECTED_SPLITS)

    # 6. Class distribution
    print("\n6. CLASS DISTRIBUTION")

    print(
        pd.crosstab(
            df["split"],
            df["is_vulnerable"]
        )
    )

    assert set(df["is_vulnerable"].unique()) == {0, 1}

    # 7. Numerical feature validation
    print("\n7. NUMERICAL FEATURE VALIDATION")

    features = df[MODEL_FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    assert features.notna().all().all(), (
        "Missing or non-numeric ML feature values found."
    )

    assert np.isfinite(features.to_numpy()).all(), (
        "Infinite feature values found."
    )

    negative_features = [
        name
        for name in MODEL_FEATURES
        if (features[name] < 0).any()
    ]

    print("ML input features:", len(MODEL_FEATURES))
    print("Negative-valued features:", negative_features)

    assert not negative_features

    # 8. Constant feature detection
    print("\n8. CONSTANT FEATURE CHECK")

    constant_features = [
        name
        for name in MODEL_FEATURES
        if features[name].nunique() <= 1
    ]

    print("Constant features:", constant_features)

    # 9. Diagnostic columns
    print("\n9. PARSER DIAGNOSTICS")

    parser_errors = df["parser_syntax_error_count"]

    parser_flags = df["parser_has_syntax_error"]

    assert parser_errors.ge(0).all()
    assert parser_flags.isin([0, 1]).all()

    print(
        pd.crosstab(
            [df["split"], df["is_vulnerable"]],
            parser_flags
        )
    )

    print("Total parser errors:", int(parser_flags.sum()))

    # 10. Final validation
    print("\n" + "=" * 55)
    print("FEATURE DATASET VALIDATION PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()

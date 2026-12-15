import csv
import sys
from collections import Counter
from pathlib import Path

from feature_extractor import (
    FEATURE_NAMES,
    extract_c_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"

INPUT_FILE = DATA_DIR / "code_risk_dataset_cleaned.csv"

OUTPUT_FILE = DATA_DIR / "code_risk_features.csv"

TEMP_FILE = DATA_DIR / "code_risk_features.tmp"

VALID_SPLITS = {"train", "validation", "test"}
VALID_LABELS = {"0", "1"}

DIAGNOSTIC_FEATURES = {
    "syntax_error_count",
    "has_syntax_error",
}

MODEL_FEATURES = [
    feature
    for feature in FEATURE_NAMES
    if feature not in DIAGNOSTIC_FEATURES
]

PROGRESS_INTERVAL = 1000


def set_csv_field_limit():
    limit = sys.maxsize

    while limit > 0:
        try:
            csv.field_size_limit(limit)
            return

        except OverflowError:
            limit //= 10

    raise RuntimeError(
        "Unable to configure CSV field size."
    )


def main():
    set_csv_field_limit()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_FILE}\n"
            "Remove or rename the old output before rerunning."
        )

    columns = [
        "sample_id",
        "split",
        "is_vulnerable",
        *MODEL_FEATURES,
        "parser_syntax_error_count",
        "parser_has_syntax_error",
    ]

    total_samples = 0

    split_counts = Counter()
    parser_errors = Counter()
    label_counts = Counter()

    print("=" * 55)
    print("CODEMENTOR AI - DATASET FEATURE EXTRACTION")
    print("=" * 55)

    print(f"\nInput: {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Model features: {len(MODEL_FEATURES)}")

    try:
        with INPUT_FILE.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as input_file:
            reader = csv.DictReader(input_file)

            required = {
                "sample_id",
                "code",
                "split",
                "is_vulnerable",
            }

            missing = required - set(reader.fieldnames or [])

            if missing:
                raise ValueError(
                    f"Missing input columns: {missing}"
                )

            with TEMP_FILE.open(
                "w",
                encoding="utf-8",
                newline=""
            ) as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=columns,
                )

                writer.writeheader()

                for row in reader:
                    sample_id = row["sample_id"].strip()
                    code = row["code"]

                    split = row["split"].strip().lower()

                    label = row["is_vulnerable"].strip()

                    if not sample_id or not code.strip():
                        raise ValueError(
                            f"Missing sample ID or code: {sample_id}"
                        )

                    if split not in VALID_SPLITS:
                        raise ValueError(
                            f"Invalid split: {split}"
                        )

                    if label not in VALID_LABELS:
                        raise ValueError(
                            f"Invalid label: {label}"
                        )

                    try:
                        features = extract_c_features(code)

                    except Exception as error:
                        raise RuntimeError(
                            f"Feature extraction failed for "
                            f"{sample_id}: {error}"
                        ) from error

                    if set(features) != set(FEATURE_NAMES):
                        raise ValueError(
                            f"Feature mismatch for {sample_id}"
                        )

                    output_row = {
                        "sample_id": sample_id,
                        "split": split,
                        "is_vulnerable": int(label),
                    }

                    for name in MODEL_FEATURES:
                        output_row[name] = features[name]

                    output_row["parser_syntax_error_count"] = (
                        features["syntax_error_count"]
                    )

                    output_row["parser_has_syntax_error"] = (
                        features["has_syntax_error"]
                    )

                    writer.writerow(output_row)

                    total_samples += 1

                    split_counts[split] += 1
                    label_counts[(split, label)] += 1

                    if features["has_syntax_error"]:
                        parser_errors[split] += 1

                    if total_samples % PROGRESS_INTERVAL == 0:
                        print(
                            f"Processed: {total_samples} samples"
                        )

        if total_samples == 0:
            raise ValueError("No dataset samples were processed.")

        TEMP_FILE.replace(OUTPUT_FILE)

    finally:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()

    print("\n" + "=" * 55)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 55)

    print(f"Total samples processed: {total_samples}")

    print(f"Model input features: {len(MODEL_FEATURES)}")

    print(
        "Diagnostic features: "
        f"{len(DIAGNOSTIC_FEATURES)}"
    )

    for split in ["train", "validation", "test"]:
        total = split_counts[split]
        errors = parser_errors[split]

        print(f"\n{split.upper()}")

        print(f"Total samples: {total}")

        print(f"Parser errors: {errors}")

        print(
            f"Successful parses: {total - errors}"
        )

        print(
            f"Secure: {label_counts[(split, '0')]}"
        )

        print(
            f"Vulnerable: {label_counts[(split, '1')]}"
        )

    print("\nOUTPUT FILE")
    print(OUTPUT_FILE)

    print("\nFeature extraction completed successfully.")


if __name__ == "__main__":
    main()

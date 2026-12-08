
import csv
import hashlib
from collections import Counter
from pathlib import Path

from datasets import load_dataset


# Dataset configuration
DATASET_ID = "google/code_x_glue_cc_defect_detection"

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "data" / "code_risk_dataset.csv"
TEMP_FILE = OUTPUT_FILE.with_suffix(".tmp")

SPLITS = ["train", "validation", "test"]

CSV_COLUMNS = [
    "sample_id",
    "language",
    "code",
    "is_vulnerable",
    "project",
    "commit_id",
    "split",
    "source_dataset",
]


def has_existing_data(file_path):
    """Prevent accidentally overwriting an existing dataset."""

    if not file_path.exists() or file_path.stat().st_size == 0:
        return False

    with file_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        reader = csv.reader(file)
        next(reader, None)
        return next(reader, None) is not None


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    if has_existing_data(OUTPUT_FILE):
        raise SystemExit(
            "Dataset already contains records. "
            "Backup it before running this script again."
        )

    print("Downloading CodeXGLUE Devign dataset...")

    dataset = load_dataset(DATASET_ID)

    missing_splits = [
        split for split in SPLITS
        if split not in dataset
    ]

    if missing_splits:
        raise ValueError(
            f"Missing dataset splits: {missing_splits}"
        )

    counts = {
        split: Counter()
        for split in SPLITS
    }

    hashes_by_split = {
        split: set()
        for split in SPLITS
    }

    duplicate_counts = Counter()
    total_skipped = 0

    print("Preparing CSV file...")

    try:
        with TEMP_FILE.open(
            "w", encoding="utf-8", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS,
                quoting=csv.QUOTE_ALL,
            )

            writer.writeheader()

            for split in SPLITS:

                print(f"Processing {split}...")

                records = dataset[split]

                required = {
                    "id",
                    "func",
                    "target",
                    "project",
                    "commit_id",
                }

                missing_columns = (
                    required - set(records.column_names)
                )

                if missing_columns:
                    raise ValueError(
                        f"{split} is missing columns: "
                        f"{missing_columns}"
                    )

                for row in records:

                    code = row["func"]
                    target = row["target"]

                    if not isinstance(code, str) or not code.strip():
                        total_skipped += 1
                        continue

                    if isinstance(target, bool):
                        label = int(target)

                    elif isinstance(target, int) and target in (0, 1):
                        label = target

                    else:
                        raise ValueError(
                            f"Invalid target label: {target}"
                        )

                    code_hash = hashlib.sha256(
                        code.strip().encode("utf-8")
                    ).hexdigest()

                    if code_hash in hashes_by_split[split]:
                        duplicate_counts[split] += 1

                    hashes_by_split[split].add(code_hash)

                    writer.writerow({
                        "sample_id": f"{split}_{row['id']}",
                        "language": "c",
                        "code": code,
                        "is_vulnerable": label,
                        "project": row["project"] or "",
                        "commit_id": row["commit_id"] or "",
                        "split": split,
                        "source_dataset": DATASET_ID,
                    })

                    counts[split][label] += 1

        TEMP_FILE.replace(OUTPUT_FILE)

    finally:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()

    print("\nDataset preparation completed!")

    total_samples = 0

    for split in SPLITS:

        secure = counts[split][0]
        vulnerable = counts[split][1]
        total = secure + vulnerable

        total_samples += total

        print(f"\n{split.upper()}")
        print(f"Total samples: {total}")
        print(f"Secure: {secure}")
        print(f"Vulnerable: {vulnerable}")
        print(
            f"Repeated code within split: "
            f"{duplicate_counts[split]}"
        )

    cross_split_duplicates = (
        hashes_by_split["train"] & hashes_by_split["validation"]
        | hashes_by_split["train"] & hashes_by_split["test"]
        | hashes_by_split["validation"] & hashes_by_split["test"]
    )

    print("\nSUMMARY")
    print(f"Total samples: {total_samples}")
    print(f"Skipped empty samples: {total_skipped}")
    print(
        "Exact code duplicates across splits: "
        f"{len(cross_split_duplicates)}"
    )
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

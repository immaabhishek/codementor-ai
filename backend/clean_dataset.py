import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "code_risk_dataset.csv"
OUTPUT_FILE = BASE_DIR / "data" / "code_risk_dataset_cleaned.csv"
TEMP_FILE = BASE_DIR / "data" / "code_risk_dataset_cleaned.tmp"
VALID_SPLITS = {"train", "validation", "test"}
VALID_LABELS = {"0", "1"}


def set_csv_field_limit():
    limit = sys.maxsize
    while limit > 0:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10
    raise RuntimeError("Unable to configure CSV field limit.")


def get_code_hash(code):
    normalized = (
        code.replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )
    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def analyze_dataset():
    metadata = defaultdict(
        lambda: {
            "count": 0,
            "labels": set(),
            "splits": set(),
        }
    )
    total_rows = 0

    print("Pass 1: Analyzing duplicate groups...")

    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Dataset CSV has no header.")

        required_columns = {
            "code",
            "is_vulnerable",
            "split",
        }

        missing = required_columns - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        fieldnames = reader.fieldnames

        for row in reader:
            total_rows += 1
            code = row["code"]
            label = row["is_vulnerable"].strip()
            split = row["split"].strip().lower()

            if not code or not code.strip():
                raise ValueError(f"Empty code at CSV row {total_rows + 1}")

            if label not in VALID_LABELS:
                raise ValueError(f"Invalid label at row {total_rows + 1}")

            if split not in VALID_SPLITS:
                raise ValueError(f"Invalid split at row {total_rows + 1}")

            code_hash = get_code_hash(code)
            metadata[code_hash]["count"] += 1
            metadata[code_hash]["labels"].add(label)
            metadata[code_hash]["splits"].add(split)

    conflicting_hashes = {
        code_hash
        for code_hash, info in metadata.items()
        if len(info["labels"]) > 1
    }

    cross_split_hashes = {
        code_hash
        for code_hash, info in metadata.items()
        if len(info["splits"]) > 1
    }

    excluded_hashes = conflicting_hashes | cross_split_hashes

    excluded_rows = sum(
        metadata[code_hash]["count"]
        for code_hash in excluded_hashes
    )

    print(f"Original rows: {total_rows}")
    print(f"Unique code groups: {len(metadata)}")
    print(f"Conflicting groups: {len(conflicting_hashes)}")
    print(f"Cross-split groups: {len(cross_split_hashes)}")
    print(f"Groups excluded: {len(excluded_hashes)}")
    print(f"Rows excluded: {excluded_rows}")

    return fieldnames, metadata, excluded_hashes


def create_clean_dataset(fieldnames, metadata, excluded_hashes):
    seen_hashes = set()
    split_counts = Counter()
    label_counts = defaultdict(Counter)
    duplicates_removed = 0
    rows_written = 0

    print("\nPass 2: Creating cleaned dataset...")

    try:
        with INPUT_FILE.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as input_file:
            reader = csv.DictReader(input_file)

            with TEMP_FILE.open(
                "w",
                encoding="utf-8",
                newline=""
            ) as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=fieldnames,
                    quoting=csv.QUOTE_ALL
                )
                writer.writeheader()

                for row in reader:
                    code_hash = get_code_hash(row["code"])

                    if code_hash in excluded_hashes:
                        continue

                    if code_hash in seen_hashes:
                        duplicates_removed += 1
                        continue

                    seen_hashes.add(code_hash)
                    split = row["split"].strip().lower()
                    label = row["is_vulnerable"].strip()

                    writer.writerow(row)
                    rows_written += 1
                    split_counts[split] += 1
                    label_counts[split][label] += 1

        if rows_written == 0:
            raise ValueError("No samples remained after cleaning.")

        TEMP_FILE.replace(OUTPUT_FILE)

    finally:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()

    return (
        rows_written,
        duplicates_removed,
        split_counts,
        label_counts,
    )


def main():
    set_csv_field_limit()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    print("=" * 55)
    print("CODEMENTOR AI - DATASET CLEANING")
    print("=" * 55)

    fieldnames, metadata, excluded_hashes = analyze_dataset()

    (
        rows_written,
        duplicates_removed,
        split_counts,
        label_counts,
    ) = create_clean_dataset(
        fieldnames,
        metadata,
        excluded_hashes
    )

    print("\n" + "=" * 55)
    print("CLEANING RESULTS")
    print("=" * 55)
    print(f"Original unique code groups: {len(metadata)}")
    print(f"Excluded code groups: {len(excluded_hashes)}")
    print(f"Rows written: {rows_written}")
    print(f"Repeated rows removed: {duplicates_removed}")

    print("\nCLEANED CLASS DISTRIBUTION")
    for split in ["train", "validation", "test"]:
        secure = label_counts[split]["0"]
        vulnerable = label_counts[split]["1"]
        total = split_counts[split]
        print(f"\n{split.upper()}")
        print(f"Total: {total}")
        print(f"Secure: {secure}")
        print(f"Vulnerable: {vulnerable}")

    print("\nOUTPUT FILE")
    print(OUTPUT_FILE)
    print("\nOriginal dataset remains unchanged.")
    print("Dataset cleaning completed successfully.")


if __name__ == "__main__":
    main()

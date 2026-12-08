import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = BASE_DIR / "data" / "code_risk_dataset.csv"
EXPECTED_SPLITS = {"train", "validation", "test"}
REQUIRED_COLUMNS = {
    "sample_id",
    "language",
    "code",
    "is_vulnerable",
    "project",
    "commit_id",
    "split",
    "source_dataset",
}


def set_csv_field_limit():
    limit = sys.maxsize
    while limit > 0:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10
    raise RuntimeError("Unable to configure CSV field size limit.")


def normalize_code(code):
    return code.replace("\r\n", "\n").replace("\r", "\n").strip()


def calculate_code_hash(code):
    normalized = normalize_code(code)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def main():
    set_csv_field_limit()
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    print("=" * 55)
    print("CODEMENTOR AI - DATASET QUALITY AUDIT")
    print("=" * 55)

    total_rows = 0
    duplicate_ids = 0
    empty_code = 0
    invalid_labels = 0
    invalid_splits = 0
    missing_counts = Counter()
    split_counts = Counter()
    label_counts = defaultdict(Counter)

    seen_ids = set()
    seen_codes_by_split = defaultdict(set)
    repeated_codes = Counter()
    code_splits = defaultdict(set)
    code_labels = defaultdict(set)
    code_hashes_by_split = defaultdict(set)

    print("\nReading dataset...")
    print(f"File: {DATASET_FILE}")

    try:
        with DATASET_FILE.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            actual_columns = set(reader.fieldnames or [])
            missing_columns = REQUIRED_COLUMNS - actual_columns
            if missing_columns:
                raise ValueError(f"Missing CSV columns: {sorted(missing_columns)}")

            for row in reader:
                total_rows += 1

                for column in REQUIRED_COLUMNS:
                    value = row.get(column)
                    if value is None or not str(value).strip():
                        missing_counts[column] += 1

                sample_id = (row.get("sample_id") or "").strip()
                if sample_id:
                    if sample_id in seen_ids:
                        duplicate_ids += 1
                    else:
                        seen_ids.add(sample_id)

                code = row.get("code") or ""
                split = (row.get("split") or "").strip().lower()
                label = (row.get("is_vulnerable") or "").strip()

                if split not in EXPECTED_SPLITS:
                    invalid_splits += 1
                    continue
                if label not in {"0", "1"}:
                    invalid_labels += 1
                    continue

                split_counts[split] += 1
                label_counts[split][label] += 1

                if not code.strip():
                    empty_code += 1
                    continue

                code_hash = calculate_code_hash(code)
                if code_hash in seen_codes_by_split[split]:
                    repeated_codes[split] += 1
                seen_codes_by_split[split].add(code_hash)
                code_hashes_by_split[split].add(code_hash)

                code_splits[code_hash].add(split)
                code_labels[code_hash].add(label)

    except csv.Error as error:
        raise RuntimeError(f"CSV reading failed: {error}") from error

    print("\n" + "=" * 55)
    print("1. DATASET SUMMARY")
    print("=" * 55)
    print(f"Total CSV rows: {total_rows}")
    print(f"Unique sample IDs: {len(seen_ids)}")
    print(f"Duplicate sample IDs: {duplicate_ids}")
    print(f"Empty code samples: {empty_code}")
    print(f"Invalid labels: {invalid_labels}")
    print(f"Invalid splits: {invalid_splits}")

    print("\n" + "=" * 55)
    print("2. CLASS DISTRIBUTION")
    print("=" * 55)
    for split in ["train", "validation", "test"]:
        secure = label_counts[split]["0"]
        vulnerable = label_counts[split]["1"]
        total = split_counts[split]
        secure_percentage = secure / total * 100 if total else 0
        vulnerable_percentage = vulnerable / total * 100 if total else 0
        print(f"\n{split.upper()}")
        print(f"Total: {total}")
        print(f"Secure (0): {secure} ({secure_percentage:.2f}%)")
        print(f"Vulnerable (1): {vulnerable} ({vulnerable_percentage:.2f}%)")

    print("\n" + "=" * 55)
    print("3. DUPLICATE ANALYSIS")
    print("=" * 55)
    for split in ["train", "validation", "test"]:
        print(f"{split}: {repeated_codes[split]} repeated code rows")

    print("\n" + "=" * 55)
    print("4. TRAIN-TEST DATA OVERLAP")
    print("=" * 55)
    cross_split_duplicates = {
        code_hash for code_hash, splits in code_splits.items() if len(splits) > 1
    }
    print(
        f"Unique code samples appearing in multiple splits: {len(cross_split_duplicates)}"
    )
    split_pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]
    for first, second in split_pairs:
        overlap = code_hashes_by_split[first] & code_hashes_by_split[second]
        print(f"{first} vs {second}: {len(overlap)}")

    print("\n" + "=" * 55)
    print("5. LABEL CONFLICT ANALYSIS")
    print("=" * 55)
    conflicting_labels = sum(
        1 for labels in code_labels.values() if len(labels) > 1
    )
    print(f"Same normalized code with conflicting labels: {conflicting_labels}")

    print("\n" + "=" * 55)
    print("6. MISSING VALUE REPORT")
    print("=" * 55)
    for column in sorted(REQUIRED_COLUMNS):
        print(f"{column}: {missing_counts[column]}")

    print("\n" + "=" * 55)
    print("AUDIT COMPLETED")
    print("=" * 55)
    print(f"Total samples analyzed: {total_rows}")
    print(f"Cross-split exact code duplicates: {len(cross_split_duplicates)}")
    print(f"Conflicting code labels: {conflicting_labels}")
    print("\nNo dataset rows were modified or deleted.")


if __name__ == "__main__":
    main()

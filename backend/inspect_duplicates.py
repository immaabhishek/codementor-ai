
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "data" / "code_risk_dataset.csv"

REPORT_DIR = BASE_DIR / "reports"

DUPLICATE_REPORT = REPORT_DIR / "duplicate_samples.csv"
CONFLICT_REPORT = REPORT_DIR / "conflicting_labels.csv"


def set_csv_field_limit():

    limit = sys.maxsize

    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


def normalize_code(code):

    return (
        code.replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )


def get_hash(code):

    normalized = normalize_code(code)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def main():

    set_csv_field_limit()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)

    print("Inspecting duplicate code samples...")

    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            code = row.get("code") or ""

            if not code.strip():
                continue

            code_hash = get_hash(code)

            groups[code_hash].append({
                "sample_id": row["sample_id"],
                "label": row["is_vulnerable"],
                "split": row["split"],
                "project": row["project"],
                "commit_id": row["commit_id"],
                "code_length": len(code),
                "code_preview": normalize_code(code)[:200],
            })

    duplicate_groups = {
        code_hash: rows
        for code_hash, rows in groups.items()
        if len(rows) > 1
    }

    conflicting_groups = {
        code_hash: rows
        for code_hash, rows in duplicate_groups.items()
        if len({row["label"] for row in rows}) > 1
    }

    columns = [
        "code_hash",
        "group_size",
        "label_conflict",
        "sample_id",
        "label",
        "split",
        "project",
        "commit_id",
        "code_length",
        "code_preview",
    ]

    def save_report(path, selected_groups):

        with path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()

            for code_hash, rows in selected_groups.items():

                for row in rows:

                    writer.writerow({
                        "code_hash": code_hash,
                        "group_size": len(rows),
                        "label_conflict": (
                            len({item["label"] for item in rows}) > 1
                        ),
                        **row,
                    })

    save_report(
        DUPLICATE_REPORT,
        duplicate_groups
    )

    save_report(
        CONFLICT_REPORT,
        conflicting_groups
    )

    cross_split = sum(
        len({row["split"] for row in rows}) > 1
        for rows in duplicate_groups.values()
    )

    print("\nDUPLICATE REPORT")
    print(f"Unique code groups: {len(groups)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Conflicting-label groups: {len(conflicting_groups)}")
    print(f"Cross-split duplicate groups: {cross_split}")

    print("\nFIRST 10 CONFLICTING GROUPS")

    for index, (code_hash, rows) in enumerate(
        list(conflicting_groups.items())[:10],
        start=1
    ):

        labels = sorted({
            row["label"] for row in rows
        })

        splits = sorted({
            row["split"] for row in rows
        })

        print(f"\nGroup {index}: {code_hash[:12]}")
        print(f"Labels: {labels}")
        print(f"Splits: {splits}")

        for row in rows:
            print(
                f"  {row['sample_id']} | "
                f"Label={row['label']} | "
                f"Project={row['project']}"
            )

    print("\nREPORTS SAVED")

    print(DUPLICATE_REPORT)
    print(CONFLICT_REPORT)

    print("\nOriginal dataset was not modified.")


if __name__ == "__main__":
    main()

"""Image integrity and exact-duplicate checks for the current HAR dataset.

The checks retain the CSV schemas of the former standalone scripts. All report
paths can be redirected to a temporary directory via --output-dir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("standing", "sitting", "moving")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_index(root: Path) -> dict[str, list[Path]]:
    """Index candidate and raw images by filename."""
    result: dict[str, list[Path]] = defaultdict(list)
    for folder in (root / "dataset_candidates", root / "dataset_raw"):
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    result[path.name].append(path)
    return result


def labeled_rows(root: Path) -> list[dict[str, str]]:
    """Read rows confirmed as one of the three current dataset classes."""
    with (root / "metadata" / "har_labels.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        return [
            row for row in csv.DictReader(handle)
            if row["label"].strip().lower() in CLASSES
        ]


def sha256(path: Path) -> str:
    """Stream a file through SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def split_images(root: Path) -> list[dict]:
    """Enumerate existing images in the fixed train/val/test split."""
    records = []
    for split in SPLITS:
        for label in CLASSES:
            folder = root / "dataset" / split / label
            if not folder.is_dir():
                raise RuntimeError(f"Missing folder: {folder}")
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    records.append(dict(path=path, split=split, label=label,
                                        file_name=path.name))
    return records


def integrity(root: Path) -> dict:
    """Count missing, corrupted, and ambiguous confirmed candidate images."""
    from PIL import Image

    index = image_index(root)
    result = dict(valid=0, missing=[], corrupted=[], ambiguous=[])
    for row in labeled_rows(root):
        name = row["file_name"].strip()
        paths = index.get(name, [])
        if not paths:
            result["missing"].append(name)
        elif len(paths) > 1:
            result["ambiguous"].append(name)
        else:
            try:
                with Image.open(paths[0]) as image:
                    image.verify()
                result["valid"] += 1
            except Exception:
                result["corrupted"].append(name)
    return result


def exact_candidates(root: Path) -> dict:
    """Find identical candidate contents and conflicting filename sources."""
    index = image_index(root)
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    missing, conflicts = [], []
    rows = labeled_rows(root)
    for row in rows:
        name = row["file_name"].strip()
        paths = index.get(name, [])
        if not paths:
            missing.append(name)
            continue
        hashes = {sha256(path) for path in paths}
        if len(hashes) > 1:
            conflicts.append(name)
            continue
        groups[next(iter(hashes))].append((name, row["label"]))
    return dict(labeled=len(rows), unique=len(groups), missing=missing,
                conflicts=conflicts,
                duplicates=[group for group in groups.values() if len(group) > 1])


def exact_leakage(root: Path, output: Path) -> dict:
    """Write SHA-256 duplicates that occur across dataset splits."""
    groups: dict[str, list[dict]] = defaultdict(list)
    records = split_images(root)
    for record in records:
        groups[sha256(record["path"])].append(record)
    leakage = []
    for digest, group in groups.items():
        if len({record["split"] for record in group}) > 1:
            for record in group:
                leakage.append(dict(sha256=digest, split=record["split"],
                                    label=record["label"],
                                    file_name=record["file_name"],
                                    path=str(record["path"].relative_to(root))))
    write_report(output, ["sha256", "split", "label", "file_name", "path"], leakage)
    return dict(total=len(records), unique=len(groups), leakage=leakage)


def main() -> None:
    """Run one check; --output-dir allows safe temporary reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["integrity", "exact-candidates", "exact-leakage", "final"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.root / "metadata"
    if args.check == "final":
        return final_dataset_validation()
    if args.check == "integrity":
        result = integrity(args.root)
    elif args.check == "exact-candidates":
        result = exact_candidates(args.root)
    else:
        result = exact_leakage(args.root, output_dir / "data_leakage_report.csv")
    print(result)





def final_dataset_validation():
    """Run the former final_dataset_validation.py workflow with its original inputs and outputs."""
    """Validate the existing split, manifest, duplicates, and preprocessing."""


    from pathlib import Path
    from PIL import Image

    PROJECT_DIR = Path(__file__).resolve().parents[2]
    DATASET_DIR = PROJECT_DIR / "dataset"

    CLASSES = ["standing", "sitting", "moving"]
    EXPECTED = {
        "train": 120,
        "val": 15,
        "test": 15
    }

    total_images = 0
    errors = []

    print("=== FINAL DATASET VALIDATION ===")

    for split, expected_count in EXPECTED.items():
        print(f"\n{split.upper()}")

        for label in CLASSES:
            folder = DATASET_DIR / split / label

            if not folder.is_dir():
                errors.append(f"Missing folder: {folder}")
                print(f"{label}: MISSING FOLDER")
                continue

            images = [
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower()
                in [".jpg", ".jpeg", ".png"]
            ]

            count = len(images)
            total_images += count

            print(f"{label}: {count} images")

            if count != expected_count:
                errors.append(
                    f"{split}/{label}: expected "
                    f"{expected_count}, found {count}"
                )

            for image_path in images:
                try:
                    with Image.open(image_path) as img:
                        img.verify()
                except Exception as e:
                    errors.append(
                        f"Invalid image: {image_path} - {e}"
                    )

    print("\n=== SUMMARY ===")
    print("Total images:", total_images)
    print("Expected images:", 450)

    if total_images != 450:
        errors.append(
            f"Expected 450 images, found {total_images}"
        )

    if errors:
        print(f"VALIDATION FAILED: {len(errors)} issues")
        for error in errors:
            print("-", error)
    else:
        print("VALIDATION PASSED")

    # ===== SHA-256 DUPLICATE CHECK =====

    import hashlib
    from collections import defaultdict

    print("\n=== SHA-256 DUPLICATE CHECK ===")

    hash_records = defaultdict(list)

    for split in EXPECTED:
        for label in CLASSES:
            folder = DATASET_DIR / split / label

            if not folder.is_dir():
                continue

            for image_path in folder.iterdir():
                if not image_path.is_file():
                    continue

                if image_path.suffix.lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                sha256 = hashlib.sha256()

                with open(image_path, "rb") as f:
                    for chunk in iter(
                        lambda: f.read(1024 * 1024), b""
                    ):
                        sha256.update(chunk)

                hash_records[sha256.hexdigest()].append(
                    (split, label, image_path.name)
                )

    duplicate_groups = {
        digest: records
        for digest, records in hash_records.items()
        if len(records) > 1
    }

    cross_split_duplicates = 0

    for digest, records in duplicate_groups.items():
        splits = {record[0] for record in records}

        if len(splits) > 1:
            cross_split_duplicates += 1
            print("Cross-split duplicate:", records)

    print("Unique SHA-256:", len(hash_records))
    print("Duplicate groups:", len(duplicate_groups))
    print("Cross-split duplicate groups:", cross_split_duplicates)

    if duplicate_groups:
        print("SHA-256 CHECK: REVIEW REQUIRED")
    else:
        print("SHA-256 CHECK: PASSED")

    # ===== METADATA CONSISTENCY CHECK =====

    import pandas as pd

    print("\n=== METADATA CONSISTENCY CHECK ===")

    manifest_path = PROJECT_DIR / "metadata" / "dataset_split_manifest.csv"
    manifest = pd.read_csv(manifest_path)

    required_columns = {
        "file_name", "label", "split", "output_path"
    }

    missing_columns = required_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Missing manifest columns: {missing_columns}"
        )

    metadata_errors = []

    if len(manifest) != 450:
        metadata_errors.append(
            f"Expected 450 manifest rows, found {len(manifest)}"
        )

    expected_paths = set()

    for _, row in manifest.iterrows():
        split = str(row["split"])
        label = str(row["label"])
        file_name = str(row["file_name"])

        expected_path = DATASET_DIR / split / label / file_name
        expected_paths.add(expected_path.resolve())

        if split not in EXPECTED or label not in CLASSES:
            metadata_errors.append(
                f"Invalid split/label: {split}/{label}/{file_name}"
            )
            continue

        if not expected_path.is_file():
            metadata_errors.append(
                f"Missing image: {expected_path}"
            )

        manifest_output = PROJECT_DIR / str(row["output_path"])

        if manifest_output.resolve() != expected_path.resolve():
            metadata_errors.append(
                f"Path mismatch: {file_name}"
            )

    actual_paths = {
        p.resolve()
        for split in EXPECTED
        for label in CLASSES
        for p in (DATASET_DIR / split / label).glob("*")
        if p.is_file()
        and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    }

    extra_files = actual_paths - expected_paths

    for path in extra_files:
        metadata_errors.append(f"Unlisted image: {path}")

    print("Manifest rows:", len(manifest))
    print("Actual image files:", len(actual_paths))
    print("Metadata errors:", len(metadata_errors))

    if metadata_errors:
        print("METADATA CHECK: FAILED")
        for error in metadata_errors[:20]:
            print("-", error)
    else:
        print("METADATA CHECK: PASSED")

    # ===== PREPROCESSING VALIDATION =====

    import numpy as np
    from src.data.preprocessing import preprocess_image

    print("\n=== PREPROCESSING VALIDATION ===")

    preprocessing_errors = []
    processed_count = 0

    for split in EXPECTED:
        for label in CLASSES:
            folder = DATASET_DIR / split / label

            for image_path in folder.iterdir():
                if (
                    not image_path.is_file()
                    or image_path.suffix.lower()
                    not in [".jpg", ".jpeg", ".png"]
                ):
                    continue

                try:
                    image = preprocess_image(
                        image_path,
                        normalize=True
                    )

                    if image.shape != (224, 224, 3):
                        raise ValueError(
                            f"Invalid shape: {image.shape}"
                        )

                    if image.dtype != np.float32:
                        raise ValueError(
                            f"Invalid dtype: {image.dtype}"
                        )

                    if not np.isfinite(image).all():
                        raise ValueError(
                            "Image contains NaN or Inf"
                        )

                    if image.min() < 0 or image.max() > 1:
                        raise ValueError(
                            "Pixel values outside [0,1]"
                        )

                    processed_count += 1

                except Exception as e:
                    preprocessing_errors.append(
                        f"{image_path.name}: {e}"
                    )

    print("Successfully processed:", processed_count)
    print("Preprocessing errors:", len(preprocessing_errors))

    if processed_count == 450 and not preprocessing_errors:
        print("PREPROCESSING CHECK: PASSED")
    else:
        print("PREPROCESSING CHECK: FAILED")
        for error in preprocessing_errors[:20]:
            print("-", error)


if __name__ == "__main__":
    main()

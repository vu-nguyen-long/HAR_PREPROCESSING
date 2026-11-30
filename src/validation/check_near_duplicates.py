"""Perceptual-hash checks for candidate images and cross-split leakage."""


def candidate_phash():
    """Run the former check_near_duplicates.py workflow with its original inputs and outputs."""

    from pathlib import Path
    from collections import defaultdict
    import csv

    from PIL import Image, ImageOps
    import imagehash

    ROOT = Path(__file__).resolve().parents[2]
    CSV_PATH = ROOT / "metadata" / "har_labels.csv"
    OUTPUT_PATH = ROOT / "metadata" / "near_duplicates.csv"

    SEARCH_DIRS = [
        ROOT / "dataset_candidates",
        ROOT / "dataset_raw",
    ]

    VALID_LABELS = {"standing", "sitting", "moving"}
    EXTENSIONS = {".jpg", ".jpeg", ".png"}
    THRESHOLD = 8

    # Index all images
    image_index = defaultdict(list)
    for folder in SEARCH_DIRS:
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    image_index[path.name].append(path)

    # Read confirmed labels
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        rows = [
            row for row in csv.DictReader(f)
            if row["label"].strip().lower() in VALID_LABELS
        ]

    hashes = []
    missing = []
    errors = []

    for row in rows:
        name = row["file_name"].strip()
        paths = image_index.get(name, [])

        if not paths:
            missing.append(name)
            continue

        try:
            # Previous SHA-256 check confirmed no filename conflicts
            with Image.open(paths[0]) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                phash = imagehash.phash(img)

            hashes.append((name, row["label"].strip().lower(), phash))
        except Exception as e:
            errors.append((name, str(e)))

    # Compare each pair once
    pairs = []

    for i in range(len(hashes)):
        name1, label1, hash1 = hashes[i]

        for j in range(i + 1, len(hashes)):
            name2, label2, hash2 = hashes[j]
            distance = hash1 - hash2

            if distance <= THRESHOLD:
                pairs.append({
                    "image_1": name1,
                    "label_1": label1,
                    "image_2": name2,
                    "label_2": label2,
                    "phash_distance": distance,
                })

    pairs.sort(key=lambda x: x["phash_distance"])

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_1", "label_1",
                "image_2", "label_2",
                "phash_distance"
            ]
        )
        writer.writeheader()
        writer.writerows(pairs)

    print("\n===== NEAR DUPLICATE REPORT =====")
    print("Expected images:", len(rows))
    print("Successfully hashed:", len(hashes))
    print("Missing images:", len(missing))
    print("Image errors:", len(errors))
    print("Potential duplicate pairs:", len(pairs))
    print("Report saved:", OUTPUT_PATH)

    print("\nTop 10 potential pairs:")
    for pair in pairs[:10]:
        print(pair)

    if missing:
        print("\nMissing:", missing[:10])

    if errors:
        print("\nErrors:", errors[:10])



def split_phash():
    """Run the former check_near_duplicate_leakage.py workflow with its original inputs and outputs."""

    from pathlib import Path
    from itertools import combinations
    from PIL import Image, ImageOps
    import imagehash
    import csv

    ROOT = Path(__file__).resolve().parents[2]
    DATASET = ROOT / "dataset"
    REPORT = ROOT / "metadata" / "near_duplicate_leakage.csv"

    SPLITS = ("train", "val", "test")
    CLASSES = ("standing", "sitting", "moving")
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    THRESHOLD = 8

    records = []

    for split in SPLITS:
        for label in CLASSES:
            folder = DATASET / split / label

            if not folder.is_dir():
                raise RuntimeError(f"Missing folder: {folder}")

            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in EXTENSIONS:
                    continue

                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img)
                    phash = imagehash.phash(img.convert("RGB"))

                records.append({
                    "split": split,
                    "label": label,
                    "file_name": path.name,
                    "hash": phash,
                })

    suspected_pairs = []

    for a, b in combinations(records, 2):
        # Chỉ quan tâm ảnh nằm ở hai tập khác nhau
        if a["split"] == b["split"]:
            continue

        distance = a["hash"] - b["hash"]

        if distance <= THRESHOLD:
            suspected_pairs.append({
                "file_a": a["file_name"],
                "split_a": a["split"],
                "label_a": a["label"],
                "file_b": b["file_name"],
                "split_b": b["split"],
                "label_b": b["label"],
                "phash_distance": distance,
            })

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_a", "split_a", "label_a",
                "file_b", "split_b", "label_b",
                "phash_distance",
            ],
        )
        writer.writeheader()
        writer.writerows(suspected_pairs)

    print("\n===== NEAR-DUPLICATE LEAKAGE CHECK =====")
    print("Total images:", len(records))
    print("pHash threshold:", THRESHOLD)
    print("Cross-split suspicious pairs:", len(suspected_pairs))
    print("Report:", REPORT)

    if not suspected_pairs:
        print("\nNEAR-DUPLICATE LEAKAGE: NOT DETECTED")
    else:
        print("\nWARNING: SUSPECTED NEAR-DUPLICATES")
        for pair in suspected_pairs:
            print(
                pair["file_a"], pair["split_a"],
                "<->",
                pair["file_b"], pair["split_b"],
                "distance =", pair["phash_distance"]
            )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=("candidates", "splits"), default="candidates", nargs="?")
    {"candidates": candidate_phash, "splits": split_phash}[parser.parse_args().scope]()

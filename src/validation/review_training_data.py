"""Manual, non-destructive review of HAR training images."""

import csv
import os
import hashlib
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "train"

BACKUP = (
    ROOT / "backup_dataset"
    / "train_v1_baseline_20261218_181806"
)

OUTPUT = ROOT / "results" / "training_review"
CSV_PATH = OUTPUT / "training_review.csv"

CLASSES = ("moving", "standing", "sitting")
EXTENSIONS = {".jpg", ".jpeg", ".png"}

KEY_MAP = {
    ord("1"): "standing",
    ord("2"): "sitting",
    ord("3"): "moving",
    ord("4"): "uncertain",
    ord("5"): "reject",
}

FIELDS = [
    "image_path",
    "file_name",
    "original_label",
    "reviewed_label",
    "decision",
    "sha256",
]


def inventory(folder):
    return {
        p.relative_to(folder).as_posix():
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    }


def collect_images():
    records = []

    for label in CLASSES:
        folder = DATASET / label

        paths = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        )

        assert len(paths) == 120, (
            f"Unexpected count: {label}"
        )

        for path in paths:
            records.append({
                "path": path,
                "image_path": path.relative_to(
                    ROOT
                ).as_posix(),
                "file_name": path.name,
                "original_label": label,
                "sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
            })

    assert len(records) == 360

    return records


def load_progress(records):
    if not CSV_PATH.exists():
        return {}

    expected = {
        row["image_path"]: row
        for row in records
    }

    progress = {}

    with CSV_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        for row in csv.DictReader(f):
            key = row["image_path"]

            assert key in expected
            assert key not in progress

            assert row["sha256"] == (
                expected[key]["sha256"]
            )

            assert row["original_label"] == (
                expected[key]["original_label"]
            )

            assert row["reviewed_label"] in (
                "standing",
                "sitting",
                "moving",
                "uncertain",
                "reject",
            )

            progress[key] = row

    return progress


def save_progress(progress):
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = CSV_PATH.with_suffix(".tmp")

    with temp_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(progress.values())

    os.replace(temp_path, CSV_PATH)


def create_display(record, index, total, progress):

    with Image.open(record["path"]) as img:
        image = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        image.thumbnail((1000, 560))

        image = np.array(image)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    canvas = np.full(
        (800, 1100, 3),
        30,
        dtype=np.uint8
    )

    height, width = image.shape[:2]

    x = (1100 - width) // 2
    y = 100 + (560 - height) // 2

    canvas[
        y:y + height,
        x:x + width
    ] = image

    previous = progress.get(
        record["image_path"], {}
    ).get("reviewed_label", "Not reviewed")

    lines = [
        f"Image: {index + 1}/{total}",
        f"File: {record['file_name']}",
        f"Original label: {record['original_label']}",
        f"Previous review: {previous}",
        f"Completed: {len(progress)}/{total}",
    ]

    for i, text in enumerate(lines):

        cv2.putText(
            canvas,
            text,
            (20, 22 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    controls = [
        "1: Standing | 2: Sitting | 3: Moving",
        "4: Uncertain | 5: Reject",
        "B: Previous | N: Next | Q: Save and quit",
    ]

    for i, text in enumerate(controls):

        cv2.putText(
            canvas,
            text,
            (20, 700 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (100, 255, 100),
            1,
            cv2.LINE_AA
        )

    return canvas


def get_decision(original, reviewed):

    if reviewed == "uncertain":
        return "uncertain"

    if reviewed == "reject":
        return "reject"

    if original == reviewed:
        return "keep"

    return "relabel"


def print_summary(progress):

    counts = Counter(
        row["decision"]
        for row in progress.values()
    )

    print("\n===== REVIEW SUMMARY =====")
    print("Reviewed:", len(progress), "/ 360")
    print("Keep:", counts["keep"])
    print("Relabel:", counts["relabel"])
    print("Uncertain:", counts["uncertain"])
    print("Reject:", counts["reject"])
    print("Remaining:", 360 - len(progress))
    print("Results:", CSV_PATH)


def main():

    baseline = inventory(BACKUP)
    original = inventory(DATASET)

    assert len(baseline) == 360
    assert original == baseline, (
        "Training data differs from backup"
    )

    records = collect_images()
    progress = load_progress(records)

    index = next(
        (
            i for i, record in enumerate(records)
            if record["image_path"] not in progress
        ),
        0
    )

    window = "HAR Training Data Review"

    cv2.namedWindow(
        window,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(window, 1100, 800)

    try:

        while 0 <= index < len(records):

            record = records[index]

            canvas = create_display(
                record,
                index,
                len(records),
                progress
            )

            cv2.imshow(window, canvas)

            key = cv2.waitKey(100) & 0xFF

            if cv2.getWindowProperty(
                window,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("b"), ord("B")):
                index = max(0, index - 1)
                continue

            if key in (ord("n"), ord("N")):
                index = min(
                    len(records) - 1,
                    index + 1
                )
                continue

            if key not in KEY_MAP:
                continue

            reviewed = KEY_MAP[key]

            row = {
                "image_path": record["image_path"],
                "file_name": record["file_name"],
                "original_label": record[
                    "original_label"
                ],
                "reviewed_label": reviewed,
                "decision": get_decision(
                    record["original_label"],
                    reviewed
                ),
                "sha256": record["sha256"],
            }

            progress[record["image_path"]] = row

            save_progress(progress)

            print(
                f"[{len(progress)}/360] "
                f"{record['file_name']} | "
                f"{record['original_label']} -> "
                f"{reviewed} | "
                f"{row['decision']}"
            )

            index += 1

    finally:
        cv2.destroyAllWindows()
        save_progress(progress)

    assert inventory(DATASET) == original, (
        "Original training data changed"
    )

    print_summary(progress)

    print("Original dataset unchanged: True")

    if len(progress) == 360:
        print("REVIEW STATUS: COMPLETE")
    else:
        print("REVIEW STATUS: IN PROGRESS")


if __name__ == "__main__":
    main()
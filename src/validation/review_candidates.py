"""Manual review of additional HAR training candidates."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]

REVIEW_DIR = ROOT / "results" / "training_review"

WORKSPACE = ROOT / "dataset_v1_1_workspace"

CLASSES = ("standing", "sitting", "moving")

TARGETS = {
    "standing": 68,
    "sitting": 10,
    "moving": 36,
}

KEY_MAP = {
    ord("1"): "standing",
    ord("2"): "sitting",
    ord("3"): "moving",
    ord("4"): "uncertain",
    ord("5"): "reject",
}

FIELDS = [
    "source_path",
    "file_name",
    "source_group",
    "sha256",
    "reviewed_label",
]


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def load_candidates(target):

    if target == "standing":

        path = (
            REVIEW_DIR
            / "standing_candidates_ranked.csv"
        )

    else:

        path = (
            REVIEW_DIR
            / "eligible_candidates.csv"
        )

    records = read_csv(path)

    assert len({
        row["sha256"] for row in records
    }) == len(records)

    if target == "sitting":

        records.sort(
            key=lambda row: (
                row["source_group"] not in (
                    "batch7_sitting",
                    "batch8_sitting",
                    "sitting"
                ),
                row["file_name"]
            )
        )

    elif target == "moving":

        records.sort(
            key=lambda row: (
                row["source_group"]
                != "dataset_candidates",
                row["file_name"]
            )
        )

    return records


def load_progress(path):

    if not path.exists():
        return {}

    records = read_csv(path)

    progress = {}

    for row in records:

        assert row["sha256"] not in progress

        assert row["reviewed_label"] in (
            "standing",
            "sitting",
            "moving",
            "uncertain",
            "reject"
        )

        progress[row["sha256"]] = row

    return progress


def save_progress(path, progress):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(".tmp")

    with temp.open(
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

    os.replace(temp, path)


def count_labels(progress):

    return Counter(
        row["reviewed_label"]
        for row in progress.values()
    )


def create_display(
    record,
    index,
    total,
    target,
    progress
):

    source = Path(record["source_path"])

    assert source.is_file()

    assert sha256(source) == record["sha256"], (
        f"Source changed: {source}"
    )

    with Image.open(source) as img:

        image = ImageOps.exif_transpose(
            img
        ).convert("RGB")

        image.thumbnail((1000, 530))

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

    h, w = image.shape[:2]

    x = (1100 - w) // 2
    y = 125 + (530 - h) // 2

    canvas[y:y+h, x:x+w] = image

    counts = count_labels(progress)

    previous = progress.get(
        record["sha256"], {}
    ).get("reviewed_label", "Not reviewed")

    lines = [
        f"Candidate: {index + 1}/{total}",
        f"File: {record['file_name']}",
        f"Target: {target.upper()}",
        f"Accepted {target}: "
        f"{counts[target]}/{TARGETS[target]}",
        f"Previous review: {previous}",
        f"Total reviewed: {len(progress)}",
    ]

    for i, text in enumerate(lines):

        cv2.putText(
            canvas,
            text,
            (20, 22 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        choices=CLASSES,
        required=True
    )

    args = parser.parse_args()

    target = args.target

    progress_path = (
        REVIEW_DIR / "candidate_review.csv"
    )

    assert WORKSPACE.is_dir()

    records = load_candidates(target)

    progress = load_progress(progress_path)

    print("===== CANDIDATE REVIEW =====")
    print("Target:", target)
    print("Required:", TARGETS[target])
    print("Candidate pool:", len(records))
    print("Previously reviewed:", len(progress))

    if count_labels(progress)[target] >= TARGETS[target]:

        print("TARGET STATUS: COMPLETE")
        return

    index = next(
        (
            i for i, row in enumerate(records)
            if row["sha256"] not in progress
        ),
        len(records)
    )

    window = "HAR Candidate Review"

    cv2.namedWindow(
        window,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(window, 1100, 800)

    try:

        while index < len(records):

            record = records[index]

            canvas = create_display(
                record,
                index,
                len(records),
                target,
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

                index += 1
                continue

            if key not in KEY_MAP:
                continue

            label = KEY_MAP[key]

            progress[record["sha256"]] = {
                "source_path": record["source_path"],
                "file_name": record["file_name"],
                "source_group": record["source_group"],
                "sha256": record["sha256"],
                "reviewed_label": label,
            }

            save_progress(
                progress_path,
                progress
            )

            counts = count_labels(progress)

            print(
                f"{record['file_name']} -> {label}"
                f" | {target}: "
                f"{counts[target]}/{TARGETS[target]}"
            )

            if counts[target] >= TARGETS[target]:

                print("\nTarget reached!")
                break

            index += 1

            while (
                index < len(records)
                and records[index]["sha256"] in progress
            ):
                index += 1

    finally:

        cv2.destroyAllWindows()

        save_progress(
            progress_path,
            progress
        )

    counts = count_labels(progress)

    print("\n===== REVIEW SUMMARY =====")

    for label in CLASSES:

        print(
            f"{label}: "
            f"{counts[label]}/{TARGETS[label]}"
        )

    print("Uncertain:", counts["uncertain"])
    print("Reject:", counts["reject"])
    print("Total reviewed:", len(progress))

    print(
        "Target remaining:",
        max(0, TARGETS[target] - counts[target])
    )

    print("Results:", progress_path)
    print("Source images modified: False")
    print("Dataset modified: False")

    if counts[target] >= TARGETS[target]:
        print("TARGET STATUS: COMPLETE")
    else:
        print("TARGET STATUS: IN PROGRESS")


if __name__ == "__main__":
    main()
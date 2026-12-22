"""Person cropping pipeline for HAR experiment EXP02."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import time

from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_DATASET = ROOT / "dataset_v1_1"

OUTPUT_DATASET = ROOT / "dataset_v1_1_cropped"

STAGING_DATASET = ROOT / "dataset_v1_1_cropped_staging"

WEIGHTS = ROOT / "yolov8n.pt"

RESULTS = (
    ROOT / "results"
    / "experiments"
    / "EXP02_person_cropping"
)

CLASSES = ("standing", "sitting", "moving")

SPLITS = ("train", "val")

EXTENSIONS = {".jpg", ".jpeg", ".png"}

EXPECTED_COUNTS = {
    "train": 120,
    "val": 15
}

CONFIDENCE = 0.25
IOU = 0.45
DETECTION_SIZE = 640

PADDING = 0.20
MIN_AREA_RATIO = 0.15
MIN_SHORT_SIDE = 112

DEVICE = "cpu"

EXPECTED_WEIGHTS_HASH = (
    "f59b3d833e2ff32e194b5bb8e08d211dc"
    "7c5bdf144b90d2c8412c47ccfc83b36"
)


# =========================================================
# 2. INTEGRITY UTILITIES
# =========================================================

def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def snapshot(directory):

    return {
        path.relative_to(directory).as_posix(): sha256(path)
        for path in directory.rglob("*")
        if path.is_file()
    }


def verify_snapshot(directory, expected):

    if snapshot(directory) != expected:

        raise RuntimeError(
            f"Protected directory changed: {directory}"
        )


# =========================================================
# 3. PERSON CROPPER
# =========================================================

class PersonCropper:

    def __init__(self, weights=WEIGHTS):

        weights = Path(weights)

        if not weights.is_file():

            raise FileNotFoundError(weights)

        if sha256(weights) != EXPECTED_WEIGHTS_HASH:

            raise RuntimeError(
                "YOLO weights hash mismatch"
            )

        self.model = YOLO(str(weights))

        if self.model.names[0] != "person":

            raise RuntimeError(
                "Invalid person class mapping"
            )

    def process(self, image):

        image = image.convert("RGB")

        width, height = image.size

        result = self.model.predict(
            source=image,
            classes=[0],
            conf=CONFIDENCE,
            iou=IOU,
            imgsz=DETECTION_SIZE,
            device=DEVICE,
            verbose=False
        )[0]

        boxes = result.boxes.xyxy.cpu().numpy()

        scores = result.boxes.conf.cpu().numpy()

        person_count = len(boxes)

        info = {
            "person_count": person_count,
            "confidence": "",
            "person_bbox": "",
            "proposed_crop_box": "",
            "proposed_area_ratio": "",
            "status": "",
            "reason": ""
        }

        # No person detected

        if person_count == 0:

            info["status"] = "KEEP_NO_PERSON"

            info["reason"] = "No person detected"

            return image.copy(), info

        # Multiple persons detected

        if person_count > 1:

            info["status"] = "KEEP_MULTIPLE_PERSONS"

            info["reason"] = "Ambiguous main subject"

            return image.copy(), info

        # Exactly one person

        x1, y1, x2, y2 = map(float, boxes[0])

        info["confidence"] = float(scores[0])

        info["person_bbox"] = ",".join(
            f"{value:.2f}"
            for value in (x1, y1, x2, y2)
        )

        if not all(
            math.isfinite(value)
            for value in (x1, y1, x2, y2)
        ):

            info["status"] = "KEEP_INVALID_BOX"

            info["reason"] = "Non-finite bounding box"

            return image.copy(), info

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 0 or box_height <= 0:

            info["status"] = "KEEP_INVALID_BOX"

            info["reason"] = "Invalid bounding box"

            return image.copy(), info

        # Expand bounding box

        pad_x = box_width * PADDING
        pad_y = box_height * PADDING

        left = max(
            0, math.floor(x1 - pad_x)
        )

        top = max(
            0, math.floor(y1 - pad_y)
        )

        right = min(
            width, math.ceil(x2 + pad_x)
        )

        bottom = min(
            height, math.ceil(y2 + pad_y)
        )

        crop_box = (
            left, top, right, bottom
        )

        crop_width = right - left
        crop_height = bottom - top

        if crop_width <= 0 or crop_height <= 0:

            info["status"] = "KEEP_INVALID_BOX"

            info["reason"] = "Invalid crop dimensions"

            return image.copy(), info

        area_ratio = (
            crop_width * crop_height
            / (width * height)
        )

        short_side = min(
            crop_width, crop_height
        )

        info["proposed_crop_box"] = ",".join(
            map(str, crop_box)
        )

        info["proposed_area_ratio"] = area_ratio

        # Safety conditions

        reasons = []

        if area_ratio < MIN_AREA_RATIO:

            reasons.append("Crop area below 15%")

        if short_side < MIN_SHORT_SIDE:

            reasons.append("Short side below 112 pixels")

        if reasons:

            info["status"] = "KEEP_SMALL_CROP"

            info["reason"] = "; ".join(reasons)

            return image.copy(), info

        # Valid crop

        cropped = image.crop(crop_box)

        info["status"] = "CROPPED"

        info["reason"] = "All crop conditions satisfied"

        return cropped, info


# =========================================================
# 4. DATASET INVENTORY
# =========================================================

def collect_images():

    records = []

    for split in SPLITS:

        for label in CLASSES:

            folder = SOURCE_DATASET / split / label

            if not folder.is_dir():

                raise FileNotFoundError(folder)

            images = sorted(
                path for path in folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in EXTENSIONS
            )

            if len(images) != EXPECTED_COUNTS[split]:

                raise RuntimeError(
                    f"Unexpected count: {folder}"
                )

            for path in images:

                records.append(
                    (split, label, path)
                )

    assert len(records) == 405

    return records


# =========================================================
# 5. BUILD CROPPED DATASET
# =========================================================

def build_dataset():

    print("===== EXP02 DATASET BUILD =====")

    manifest = RESULTS / "cropping_manifest.csv"

    summary_path = RESULTS / "cropping_summary.json"

    for path in (
        OUTPUT_DATASET,
        STAGING_DATASET,
        manifest,
        summary_path
    ):

        if path.exists():

            raise FileExistsError(
                f"Output already exists: {path}"
            )

    protected = [
        ROOT / "dataset",
        SOURCE_DATASET,
        ROOT / "src",
        ROOT / "checkpoints"
    ]

    before = {
        path: snapshot(path)
        for path in protected
    }

    weights_before = sha256(WEIGHTS)

    samples = collect_images()

    cropper = PersonCropper()

    records = []

    counts = Counter()

    class_counts = Counter()

    output_names = set()

    STAGING_DATASET.mkdir(parents=True)

    start = time.perf_counter()

    try:

        for index, (split, label, path) in enumerate(
            samples, start=1
        ):

            source_hash = sha256(path)

            with Image.open(path) as source:

                image = ImageOps.exif_transpose(
                    source
                ).convert("RGB")

            original_width, original_height = image.size

            output_image, info = cropper.process(image)

            status = info["status"]

            folder = STAGING_DATASET / split / label

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            if status == "CROPPED":

                destination = folder / (
                    path.stem + ".png"
                )

            else:

                destination = folder / path.name

            key = destination.relative_to(
                STAGING_DATASET
            ).as_posix().casefold()

            if key in output_names:

                raise RuntimeError(
                    f"Filename collision: {destination}"
                )

            output_names.add(key)

            if destination.exists():

                raise FileExistsError(destination)

            if status == "CROPPED":

                output_image.save(
                    destination,
                    format="PNG"
                )

            else:

                shutil.copy2(path, destination)

            output_hash = sha256(destination)

            if status != "CROPPED":

                assert output_hash == source_hash

            with Image.open(destination) as check:

                check = ImageOps.exif_transpose(
                    check
                ).convert("RGB")

                check.load()

                assert check.size == output_image.size

                if status == "CROPPED":

                    assert (
                        check.tobytes()
                        == output_image.tobytes()
                    )

            output_width, output_height = (
                output_image.size
            )

            relative_output = destination.relative_to(
                STAGING_DATASET
            )

            records.append({
                "split": split,
                "label": label,
                "source_file": path.name,
                "source_path": str(path),
                "output_file": destination.name,
                "output_path": str(
                    OUTPUT_DATASET / relative_output
                ),
                "original_width": original_width,
                "original_height": original_height,
                "output_width": output_width,
                "output_height": output_height,
                "retained_area_ratio": (
                    output_width * output_height
                    / (original_width * original_height)
                ),
                **info,
                "source_sha256": source_hash,
                "output_sha256": output_hash
            })

            counts[status] += 1

            class_counts[(split, label, status)] += 1

            if index % 10 == 0 or index == 405:

                print(
                    f"[{index:03d}/405] "
                    f"Cropped={counts['CROPPED']} | "
                    f"Kept={index - counts['CROPPED']}"
                )

        # =================================================
        # 6. QUALITY ASSURANCE
        # =================================================

        assert len(records) == 405

        assert len(output_names) == 405

        assert sum(counts.values()) == 405

        for split in SPLITS:

            for label in CLASSES:

                folder = STAGING_DATASET / split / label

                files = [
                    path for path in folder.iterdir()
                    if path.is_file()
                ]

                assert len(files) == EXPECTED_COUNTS[split]

        assert not (
            STAGING_DATASET / "test"
        ).exists()

        output_hashes = [
            row["output_sha256"]
            for row in records
        ]

        assert len(set(output_hashes)) == 405, (
            "Duplicate output hashes detected"
        )

        # Check against original test images

        test_hashes = {
            sha256(path)
            for path in (
                SOURCE_DATASET / "test"
            ).rglob("*")
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        }

        assert len(test_hashes) == 45

        assert not (
            set(output_hashes) & test_hashes
        ), "Exact duplicate with original test set"

        for directory in protected:

            verify_snapshot(
                directory,
                before[directory]
            )

        assert sha256(WEIGHTS) == weights_before

        elapsed = time.perf_counter() - start

        summary = {
            "experiment": "EXP02_person_cropping",
            "source_dataset": str(SOURCE_DATASET),
            "output_dataset": str(OUTPUT_DATASET),
            "detector": "YOLOv8n",
            "weights_sha256": weights_before,
            "confidence": CONFIDENCE,
            "iou": IOU,
            "detection_size": DETECTION_SIZE,
            "padding": PADDING,
            "minimum_area_ratio": MIN_AREA_RATIO,
            "minimum_short_side": MIN_SHORT_SIDE,
            "training_images": 360,
            "validation_images": 45,
            "total_images": 405,
            "cropped_images": counts["CROPPED"],
            "kept_images": 405 - counts["CROPPED"],
            "status_counts": dict(counts),
            "processing_seconds": elapsed,
            "source_dataset_unchanged": True,
            "baseline_unchanged": True,
            "source_code_unchanged_during_build": True,
            "checkpoints_unchanged": True,
            "test_images_cropped": 0,
            "har_test_evaluation_performed": False,
            "model_training_performed": False
        }

        # Publish dataset after successful checks

        STAGING_DATASET.rename(OUTPUT_DATASET)

        RESULTS.mkdir(
            parents=True,
            exist_ok=True
        )

        with manifest.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(records[0].keys())
            )

            writer.writeheader()

            writer.writerows(records)

        with summary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

    except Exception:

        print("\nBUILD FAILED")

        print(
            "Partial output may remain. "
            "Inspect it before retrying."
        )

        raise

    # =====================================================
    # 7. FINAL SUMMARY
    # =====================================================

    print("\n===== CROPPING BY SPLIT AND CLASS =====")

    for split in SPLITS:

        for label in CLASSES:

            cropped = class_counts[
                (split, label, "CROPPED")
            ]

            total = EXPECTED_COUNTS[split]

            print(
                f"{split}/{label}: "
                f"cropped={cropped}, "
                f"kept={total - cropped}, "
                f"total={total}"
            )

    print("\n===== FINAL SUMMARY =====")

    print("Training images: 360")
    print("Validation images: 45")
    print("Total images: 405")

    print("Cropped images:", counts["CROPPED"])

    print("Kept images:", 405 - counts["CROPPED"])

    for status, count in sorted(counts.items()):

        print(f"{status}: {count}")

    print(
        "Cropping rate:",
        f"{counts['CROPPED'] / 405:.2%}"
    )

    print(
        "Processing time:",
        f"{elapsed:.2f} seconds"
    )

    print("Class balance: PASS")
    print("Output readability: PASS")
    print("Output SHA-256 uniqueness: PASS")
    print("Exact duplicates with original test: 0")
    print("Source dataset unchanged: True")
    print("Baseline unchanged: True")
    print("Source code unchanged during build: True")
    print("HAR checkpoints unchanged: True")
    print("Test images cropped: 0")
    print("Model training performed: False")
    print("HAR test evaluation performed: False")
    print("Dataset:", OUTPUT_DATASET)
    print("Manifest:", manifest)
    print("Summary:", summary_path)
    print("FINAL STATUS: DATASET BUILD PASS")


# =========================================================
# 8. COMMAND LINE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--build",
        action="store_true",
        help="Build EXP02 train and validation dataset"
    )

    args = parser.parse_args()

    if args.build:

        build_dataset()

    else:

        parser.print_help()


if __name__ == "__main__":

    main()
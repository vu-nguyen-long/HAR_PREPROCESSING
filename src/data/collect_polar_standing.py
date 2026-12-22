"""
Collect Standing candidates from POLAR for HAR Dataset V1.1.

Original images are preserved.
Downloaded candidates require manual review.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import time
import zipfile

from pathlib import Path

import fsspec
from PIL import Image


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = (
    ROOT
    / "dataset_v1_1_workspace"
    / "external_sources"
    / "polar"
)

CANDIDATES = WORKSPACE / "standing"
METADATA = WORKSPACE / "metadata"

MANIFEST = METADATA / "standing_manifest.csv"
CACHE = METADATA / "standing_scan_cache.json"

REPO = "mathewsaji/POLAR-Posture-Level-Action-Recognition-Dataset"

URL = (
    f"https://huggingface.co/datasets/"
    f"{REPO}/resolve/main/POLAR.zip"
)

CLASS_ID = 7
ACTION = "stand"
LABEL = "standing"

MIN_HEIGHT_RATIO = 0.45
MIN_AREA_RATIO = 0.08
MIN_RESIZED_HEIGHT = 80

IMAGE_SIZE = 224
SEED = 42

FIELDS = [
    "filename",
    "label",
    "class_id",
    "original_name",
    "original_split",
    "source",
    "source_path",
    "width",
    "height",
    "bbox_height_ratio",
    "bbox_area_ratio",
    "resized_person_height",
    "sha256",
]


# =========================================================
# 2. INITIALIZATION AND PROGRESS
# =========================================================

def initialize():

    CANDIDATES.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA.mkdir(
        parents=True,
        exist_ok=True
    )


def sha256(data):

    return hashlib.sha256(data).hexdigest()


def load_progress():

    if not MANIFEST.exists():
        return []

    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        records = list(csv.DictReader(file))

    for row in records:

        path = CANDIDATES / row["filename"]

        assert path.is_file(), (
            f"Missing image: {path}"
        )

        assert sha256(
            path.read_bytes()
        ) == row["sha256"], (
            f"Image changed: {path}"
        )

    return records


def save_progress(records):

    temp = MANIFEST.with_suffix(".tmp")

    with temp.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(records)

    temp.replace(MANIFEST)


def load_cache():

    if not CACHE.exists():

        return {
            "txt": {},
            "json": {}
        }

    return json.loads(
        CACHE.read_text(encoding="utf-8")
    )


def save_cache(cache):

    temp = CACHE.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            cache,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(CACHE)


# =========================================================
# 3. TXT ANNOTATION FILTER
# =========================================================

def parse_label(content):

    lines = content.strip().splitlines()

    if len(lines) != 1:
        return None

    parts = lines[0].split()

    if len(parts) != 5:
        return None

    try:

        class_id = int(parts[0])

        x, y, w, h = map(
            float,
            parts[1:]
        )

    except ValueError:

        return None

    if class_id != CLASS_ID:
        return None

    if not all(
        0 <= value <= 1
        for value in (x, y, w, h)
    ):
        return None

    if w <= 0 or h <= 0:
        return None

    tolerance = 0.001

    if (
        x - w / 2 < -tolerance
        or x + w / 2 > 1 + tolerance
        or y - h / 2 < -tolerance
        or y + h / 2 > 1 + tolerance
    ):
        return None

    if h < MIN_HEIGHT_RATIO:
        return None

    if w * h < MIN_AREA_RATIO:
        return None

    return True


# =========================================================
# 4. JSON ANNOTATION VALIDATION
# =========================================================

def validate_annotation(annotation):

    persons = annotation.get(
        "persons", []
    )

    if len(persons) != 1:
        return None

    person = persons[0]

    actions = person.get(
        "actions", {}
    )

    if actions.get(ACTION) != 1:
        return None

    active_actions = [
        name
        for name, value in actions.items()
        if value == 1
    ]

    if len(active_actions) != 1:
        return None

    original_name = annotation.get(
        "originalname", ""
    )

    if not original_name:
        return None

    try:

        width = int(annotation["width"])
        height = int(annotation["height"])

        bbox = person["bndbox"]

        xmin = float(bbox["xmin"])
        xmax = float(bbox["xmax"])
        ymin = float(bbox["ymin"])
        ymax = float(bbox["ymax"])

    except (
        KeyError,
        ValueError,
        TypeError
    ):
        return None

    if width <= 0 or height <= 0:
        return None

    if not (
        0 <= xmin < xmax <= width
        and 0 <= ymin < ymax <= height
    ):
        return None

    person_height = ymax - ymin
    person_width = xmax - xmin

    height_ratio = person_height / height

    area_ratio = (
        person_height * person_width
    ) / (width * height)

    resized_height = (
        person_height
        * IMAGE_SIZE
        / max(width, height)
    )

    if height_ratio < MIN_HEIGHT_RATIO:
        return None

    if area_ratio < MIN_AREA_RATIO:
        return None

    if resized_height < MIN_RESIZED_HEIGHT:
        return None

    return {
        "original_name": original_name,
        "width": width,
        "height": height,
        "bbox_height_ratio": round(
            height_ratio, 4
        ),
        "bbox_area_ratio": round(
            area_ratio, 4
        ),
        "resized_person_height": round(
            resized_height, 2
        ),
    }


# =========================================================
# 5. SAMPLING
# =========================================================

def select_regions(labels, scan_limit, seed):

    labels = sorted(labels)

    total = len(labels)

    if total == 0:
        return []

    scan_limit = min(scan_limit, total)

    region_count = min(
        10,
        scan_limit,
        total
    )

    rng = random.Random(seed)

    selected = []

    base, remainder = divmod(
        scan_limit,
        region_count
    )

    for region in range(region_count):

        start = region * total // region_count

        end = (
            (region + 1)
            * total
            // region_count
        )

        region_labels = labels[start:end]

        quota = min(
            base + (region < remainder),
            len(region_labels)
        )

        offset = rng.randint(
            0,
            len(region_labels) - quota
        )

        selected.extend(
            region_labels[
                offset:offset + quota
            ]
        )

    return selected


# =========================================================
# 6. BASELINE DUPLICATE PROTECTION
# =========================================================

def load_existing_hashes():

    hashes = set()

    dataset = ROOT / "dataset"

    assert dataset.is_dir()

    for path in dataset.rglob("*"):

        if path.is_file() and (
            path.suffix.lower()
            in (".jpg", ".jpeg", ".png")
        ):

            hashes.add(
                sha256(path.read_bytes())
            )

    review_path = (
        ROOT
        / "results"
        / "training_review"
        / "candidate_review.csv"
    )

    if review_path.exists():

        with review_path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            for row in csv.DictReader(file):

                hashes.add(row["sha256"])

    return hashes


# =========================================================
# 7. COLLECTION PIPELINE
# =========================================================

def collect(target, scan_limit, seed):

    initialize()

    records = load_progress()
    cache = load_cache()

    seen_hashes = load_existing_hashes()

    seen_hashes.update(
        row["sha256"]
        for row in records
    )

    seen_sources = {
        row["original_name"].casefold()
        for row in records
    }

    seen_paths = {
        row["source_path"]
        for row in records
    }

    start_time = time.time()

    print("===== POLAR STANDING COLLECTION =====")
    print("Target:", target)
    print("Existing candidates:", len(records))
    print("Scan limit:", scan_limit)
    print("Seed:", seed)

    if len(records) >= target:

        print("Target already reached.")
        return

    print("\nConnecting to remote ZIP...")

    with fsspec.open(
        URL,
        mode="rb",
        block_size=4 * 1024 * 1024,
        cache_type="readahead"
    ) as remote_file:

        with zipfile.ZipFile(
            remote_file, "r"
        ) as z:

            entries = {
                info.filename: info
                for info in z.infolist()
            }

            labels = [
                name for name in entries
                if name.startswith("labels/train/")
                and name.endswith(".txt")
            ]

            labels = select_regions(
                labels,
                scan_limit,
                seed
            )

            labels.sort(
                key=lambda name:
                entries[name].header_offset
            )

            # -----------------------------------------
            # PHASE 1: TXT FILTER
            # -----------------------------------------

            print("\nPHASE 1: TXT screening")

            shortlisted = []

            for index, label_path in enumerate(
                labels, start=1
            ):

                if index % 100 == 0:

                    print(
                        f"Scanned: {index}/{len(labels)}"
                    )

                stem = Path(label_path).stem

                image_path = (
                    f"images/train/{stem}.jpg"
                )

                json_path = (
                    f"Annotations/train/{stem}.json"
                )

                if image_path in seen_paths:
                    continue

                if (
                    image_path not in entries
                    or json_path not in entries
                ):
                    continue

                if label_path not in cache["txt"]:

                    content = z.read(
                        label_path
                    ).decode("utf-8")

                    cache["txt"][label_path] = (
                        parse_label(content)
                    )

                if cache["txt"][label_path]:

                    shortlisted.append({
                        "stem": stem,
                        "image_path": image_path,
                        "json_path": json_path,
                    })

                if index % 100 == 0:
                    save_cache(cache)

            save_cache(cache)

            print(
                "TXT candidates:",
                len(shortlisted)
            )

            # -----------------------------------------
            # PHASE 2: JSON VALIDATION
            # -----------------------------------------

            print("\nPHASE 2: JSON validation")

            shortlisted.sort(
                key=lambda item:
                entries[
                    item["json_path"]
                ].header_offset
            )

            approved = []

            approved_sources = set(
                seen_sources
            )

            remaining = target - len(records)

            for item in shortlisted:

                if len(approved) >= remaining * 3:
                    break

                json_path = item["json_path"]

                if json_path not in cache["json"]:

                    annotation = json.loads(
                        z.read(json_path)
                    )

                    cache["json"][json_path] = (
                        validate_annotation(
                            annotation
                        )
                    )

                result = cache["json"][json_path]

                if result is None:
                    continue

                source_key = result[
                    "original_name"
                ].casefold()

                if source_key in approved_sources:
                    continue

                item.update(result)

                approved.append(item)

                approved_sources.add(source_key)

            save_cache(cache)

            print(
                "JSON candidates:",
                len(approved)
            )

            # -----------------------------------------
            # PHASE 3: IMAGE DOWNLOAD
            # -----------------------------------------

            print("\nPHASE 3: Downloading images")

            approved.sort(
                key=lambda item:
                entries[
                    item["image_path"]
                ].header_offset
            )

            for item in approved:

                if len(records) >= target:
                    break

                data = z.read(
                    item["image_path"]
                )

                digest = sha256(data)

                if digest in seen_hashes:
                    continue

                try:

                    with Image.open(
                        io.BytesIO(data)
                    ) as image:

                        if image.size != (
                            item["width"],
                            item["height"]
                        ):
                            continue

                        if image.format != "JPEG":
                            continue

                        image.verify()

                    with Image.open(
                        io.BytesIO(data)
                    ) as image:

                        image.load()

                except Exception:

                    continue

                filename = (
                    f"polar_{item['stem']}.jpg"
                )

                output = CANDIDATES / filename

                if output.exists():

                    if sha256(
                        output.read_bytes()
                    ) != digest:

                        raise RuntimeError(
                            f"File conflict: {output}"
                        )

                else:

                    temp = output.with_suffix(".tmp")

                    temp.write_bytes(data)
                    temp.replace(output)

                record = {
                    "filename": filename,
                    "label": LABEL,
                    "class_id": CLASS_ID,
                    "original_name": item[
                        "original_name"
                    ],
                    "original_split": "train",
                    "source": "POLAR",
                    "source_path": item[
                        "image_path"
                    ],
                    "width": item["width"],
                    "height": item["height"],
                    "bbox_height_ratio": item[
                        "bbox_height_ratio"
                    ],
                    "bbox_area_ratio": item[
                        "bbox_area_ratio"
                    ],
                    "resized_person_height": item[
                        "resized_person_height"
                    ],
                    "sha256": digest,
                }

                records.append(record)

                seen_hashes.add(digest)

                seen_sources.add(
                    item["original_name"].casefold()
                )

                seen_paths.add(
                    item["image_path"]
                )

                save_progress(records)

                print(
                    f"[STANDING] "
                    f"{len(records)}/{target}"
                    f" - {filename}"
                )

    print("\n===== COLLECTION SUMMARY =====")

    print(
        "Standing candidates:",
        len(records)
    )

    print("Target:", target)

    print(
        "Elapsed:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("Images:", CANDIDATES)
    print("Metadata:", MANIFEST)
    print("Manual review required: True")
    print("Baseline dataset modified: False")

    if len(records) >= target:

        print("FINAL STATUS: COLLECTION PASS")

    else:

        print(
            "FINAL STATUS: MORE CANDIDATES REQUIRED"
        )


# =========================================================
# 8. COMMAND LINE
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        default=10
    )

    parser.add_argument(
        "--scan-limit",
        type=int,
        default=500
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED
    )

    args = parser.parse_args()

    if args.target <= 0 or args.scan_limit <= 0:

        parser.error(
            "Arguments must be positive."
        )

    try:

        collect(
            target=args.target,
            scan_limit=args.scan_limit,
            seed=args.seed
        )

    except KeyboardInterrupt:

        print("\nCollection stopped by user.")
        print("Saved images and metadata retained.")
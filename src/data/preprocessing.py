"""Preprocess HAR images for model input."""


from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

IMAGE_SIZE = 224


def preprocess_image(image_path, normalize=True):
    """
    Read and preprocess an image.

    Output:
        Shape: (224, 224, 3)
        dtype: float32 if normalized
        Pixel range: [0, 1] if normalized
    """

    with Image.open(image_path) as img:
        # Correct EXIF orientation and convert to RGB
        img = ImageOps.exif_transpose(img).convert("RGB")

        # Resize while preserving aspect ratio
        img.thumbnail(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS
        )

        # Create square canvas and center the image
        canvas = Image.new(
            "RGB",
            (IMAGE_SIZE, IMAGE_SIZE),
            (0, 0, 0)
        )

        x = (IMAGE_SIZE - img.width) // 2
        y = (IMAGE_SIZE - img.height) // 2

        canvas.paste(img, (x, y))

        # Convert to NumPy array
        array = np.asarray(canvas)

    if normalize:
        array = array.astype(np.float32) / 255.0

    return array


def smoke_test():
    """Check one existing image per class."""

    ROOT = Path(__file__).resolve().parents[2]
    DATASET = ROOT / "dataset_final"

    extensions = {".jpg", ".jpeg", ".png"}
    classes = ("standing", "sitting", "moving")

    for label in classes:
        folder = DATASET / label
        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

        if not images:
            print(f"{label}: No images found")
            continue

        image = preprocess_image(images[0])

        print(f"\nClass: {label}")
        print(f"Image: {images[0].name}")
        print(f"Shape: {image.shape}")
        print(f"Data type: {image.dtype}")
        print(f"Pixel min: {image.min():.4f}")
        print(f"Pixel max: {image.max():.4f}")

        assert image.shape == (224, 224, 3)
        assert image.dtype == np.float32
        assert 0.0 <= image.min() <= image.max() <= 1.0

    print("\nPREPROCESSING TEST COMPLETED")


def validate_preprocessing():
    """Run the former validate_preprocessing.py workflow with its original inputs and outputs."""

    from pathlib import Path
    from collections import Counter
    import csv
    import numpy as np

    from src.data.preprocessing import preprocess_image

    ROOT = Path(__file__).resolve().parents[2]
    DATASET = ROOT / "dataset_final"
    OUTPUT = ROOT / "metadata" / "preprocessing_report.csv"

    CLASSES = ("standing", "sitting", "moving")
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    records = []
    counts = Counter()

    for label in CLASSES:
        folder = DATASET / label

        if not folder.is_dir():
            raise RuntimeError(f"Missing folder: {folder}")

        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        for path in images:
            status = "PASS"
            error = ""
            shape = ""
            dtype = ""
            pixel_min = ""
            pixel_max = ""

            try:
                image = preprocess_image(path)

                shape = str(image.shape)
                dtype = str(image.dtype)
                pixel_min = float(np.min(image))
                pixel_max = float(np.max(image))

                assert image.shape == (224, 224, 3)
                assert image.dtype == np.float32
                assert np.isfinite(image).all()
                assert 0.0 <= pixel_min <= pixel_max <= 1.0

            except Exception as e:
                status = "FAIL"
                error = str(e)

            records.append({
                "file_name": path.name,
                "label": label,
                "status": status,
                "shape": shape,
                "dtype": dtype,
                "pixel_min": pixel_min,
                "pixel_max": pixel_max,
                "error": error
            })

            counts[(label, status)] += 1

    # Save validation report
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_name", "label", "status",
                "shape", "dtype",
                "pixel_min", "pixel_max", "error"
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    # Print summary
    print("\n===== PREPROCESSING VALIDATION REPORT =====")

    for label in CLASSES:
        passed = counts[(label, "PASS")]
        failed = counts[(label, "FAIL")]
        print(f"{label}: PASS={passed}, FAIL={failed}")

    total_pass = sum(counts[(label, "PASS")] for label in CLASSES)
    total_fail = sum(counts[(label, "FAIL")] for label in CLASSES)

    print("\nTotal images:", len(records))
    print("Passed:", total_pass)
    print("Failed:", total_fail)
    print("Report saved:", OUTPUT)

    if len(records) == 450 and total_pass == 450 and total_fail == 0:
        print("\nSTATUS: SUCCESS")
    else:
        print("\nSTATUS: CHECK REQUIRED")

        for record in records:
            if record["status"] == "FAIL":
                print(
                    record["file_name"],
                    record["label"],
                    record["error"]
                )



def visualize_preprocessing():
    """Run the former visualize_preprocessing.py workflow with its original inputs and outputs."""

    from pathlib import Path
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps
    from src.data.preprocessing import preprocess_image

    ROOT = Path(__file__).resolve().parents[2]
    DATASET = ROOT / "dataset_final"

    CLASSES = ["standing", "sitting", "moving"]
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    fig, axes = plt.subplots(3, 2, figsize=(9, 12))

    for i, label in enumerate(CLASSES):
        folder = DATASET / label

        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        if not images:
            raise RuntimeError(f"No images in {folder}")

        path = images[0]

        with Image.open(path) as img:
            original = ImageOps.exif_transpose(img).convert("RGB")

        processed = preprocess_image(path)

        axes[i, 0].imshow(original)
        axes[i, 0].set_title(f"{label} - Original")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(processed)
        axes[i, 1].set_title(f"{label} - Preprocessed (224x224)")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "validate", "visualize"), default="smoke", nargs="?")
    action = parser.parse_args().action
    {"smoke": smoke_test, "validate": validate_preprocessing, "visualize": visualize_preprocessing}[action]()

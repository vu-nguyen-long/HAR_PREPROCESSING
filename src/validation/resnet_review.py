"""ResNet feature extraction, cross-split similarity, and visual review."""


def extract_features():
    """Run the former extract_resnet_features.py workflow with its original inputs and outputs."""

    from pathlib import Path
    import csv

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from torchvision.models import (
        resnet50,
        ResNet50_Weights,
    )

    ROOT = Path(__file__).resolve().parents[2]
    DATASET = ROOT / "dataset"
    OUTPUT = ROOT / "metadata" / "resnet_features.npz"

    SPLITS = ("train", "val", "test")
    CLASSES = ("standing", "sitting", "moving")
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    torch.set_num_threads(4)

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)

    # Bỏ lớp phân loại cuối cùng
    model.fc = torch.nn.Identity()
    model.eval()

    transform = weights.transforms()

    features = []
    file_names = []
    splits = []
    labels = []

    with torch.inference_mode():
        for split in SPLITS:
            for label in CLASSES:
                folder = DATASET / split / label

                if not folder.is_dir():
                    raise RuntimeError(f"Missing folder: {folder}")

                images = sorted(
                    p for p in folder.iterdir()
                    if p.suffix.lower() in EXTENSIONS
                )

                for index, path in enumerate(images, 1):
                    with Image.open(path) as img:
                        img = ImageOps.exif_transpose(img)
                        image = img.convert("RGB")
                        tensor = transform(image).unsqueeze(0)

                    vector = model(tensor)
                    vector = vector.squeeze(0).cpu().numpy()

                    # Chuẩn hóa vector để so sánh cosine
                    norm = np.linalg.norm(vector)
                    vector = vector / max(norm, 1e-12)

                    features.append(vector)
                    file_names.append(path.name)
                    splits.append(split)
                    labels.append(label)

                    if index % 25 == 0:
                        print(
                            f"{split}/{label}: "
                            f"{index}/{len(images)}"
                        )

    features = np.stack(features).astype(np.float32)

    assert len(features) == 450
    assert features.shape[1] == 2048

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT,
        features=features,
        file_names=np.array(file_names),
        splits=np.array(splits),
        labels=np.array(labels),
    )

    print("\n===== RESNET FEATURE EXTRACTION =====")
    print("Total images:", len(features))
    print("Feature shape:", features.shape)
    print("Saved:", OUTPUT)
    print("\nSTATUS: SUCCESS")



def check_similarity():
    """Run the former check_resnet_similarity.py workflow with its original inputs and outputs."""

    from pathlib import Path
    import numpy as np
    import csv

    ROOT = Path(__file__).resolve().parents[2]

    INPUT = ROOT / "metadata" / "resnet_features.npz"
    OUTPUT = ROOT / "metadata" / "resnet_similarity_report.csv"

    THRESHOLD = 0.90
    TOP_K = 30

    data = np.load(INPUT)

    features = data["features"]
    file_names = data["file_names"]
    splits = data["splits"]
    labels = data["labels"]

    # Các vector đã được chuẩn hóa L2
    # Tích vô hướng chính là cosine similarity
    similarity = features @ features.T

    pairs = []

    for i in range(len(features)):
        for j in range(i + 1, len(features)):

            # Chỉ so sánh giữa các tập khác nhau
            if splits[i] == splits[j]:
                continue

            pairs.append({
                "file_a": str(file_names[i]),
                "split_a": str(splits[i]),
                "label_a": str(labels[i]),
                "file_b": str(file_names[j]),
                "split_b": str(splits[j]),
                "label_b": str(labels[j]),
                "similarity": float(similarity[i, j]),
            })

    pairs.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    suspected = [
        p for p in pairs
        if p["similarity"] >= THRESHOLD
    ]

    # Lưu cả các cặp vượt ngưỡng và tối thiểu
    # 30 cặp đứng đầu để kiểm tra thủ công
    selected = pairs[:max(TOP_K, len(suspected))]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_a", "split_a", "label_a",
                "file_b", "split_b", "label_b",
                "similarity",
            ],
        )
        writer.writeheader()
        writer.writerows(selected)

    print("\n===== RESNET SIMILARITY CHECK =====")
    print("Total images:", len(features))
    print("Cross-split pairs checked:", len(pairs))
    print("Similarity threshold:", THRESHOLD)
    print("Pairs above threshold:", len(suspected))
    print("Highest similarity:", round(pairs[0]["similarity"], 4))
    print("Pairs saved:", len(selected))
    print("Report:", OUTPUT)

    print("\nTOP 10 MOST SIMILAR PAIRS")

    for index, pair in enumerate(pairs[:10], 1):
        print(
            f"{index}. "
            f"{pair['file_a']} ({pair['split_a']}) "
            f"<-> "
            f"{pair['file_b']} ({pair['split_b']}) "
            f"Similarity: {pair['similarity']:.4f}"
        )

    print("\nSTATUS: COMPLETED")



def visualize_pairs():
    """Run the former visualize_leakage_candidates.py workflow with its original inputs and outputs."""

    from pathlib import Path
    from PIL import Image, ImageOps, ImageDraw
    import csv
    import math

    ROOT = Path(__file__).resolve().parents[2]

    DATASET = ROOT / "dataset"
    REPORT = ROOT / "metadata" / "resnet_similarity_report.csv"
    OUTPUT_DIR = ROOT / "metadata" / "leakage_review"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    CELL_W = 300
    IMAGE_H = 220
    ROW_H = 270
    PAIRS_PER_PAGE = 10

    with open(REPORT, newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    def make_thumbnail(path):
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((CELL_W - 20, IMAGE_H))
            return img.copy()

    for page_start in range(0, len(pairs), PAIRS_PER_PAGE):
        page_pairs = pairs[
            page_start:page_start + PAIRS_PER_PAGE
        ]

        sheet = Image.new(
            "RGB",
            (CELL_W * 2, ROW_H * len(page_pairs)),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for row_index, pair in enumerate(page_pairs):
            pair_index = page_start + row_index + 1
            y = row_index * ROW_H

            path_a = (
                DATASET
                / pair["split_a"]
                / pair["label_a"]
                / pair["file_a"]
            )

            path_b = (
                DATASET
                / pair["split_b"]
                / pair["label_b"]
                / pair["file_b"]
            )

            for col, path in enumerate((path_a, path_b)):
                image = make_thumbnail(path)

                x = col * CELL_W + (CELL_W - image.width) // 2
                py = y + 5

                sheet.paste(image, (x, py))

            draw.text(
                (10, y + 225),
                f"#{pair_index} | {pair['file_a']} "
                f"({pair['split_a']})",
                fill="black"
            )

            draw.text(
                (CELL_W + 10, y + 225),
                f"{pair['file_b']} ({pair['split_b']})",
                fill="black"
            )

            draw.text(
                (10, y + 245),
                f"Cosine similarity: "
                f"{float(pair['similarity']):.4f}",
                fill="black"
            )

        page_number = page_start // PAIRS_PER_PAGE + 1

        output = OUTPUT_DIR / f"leakage_review_{page_number}.jpg"
        sheet.save(output, quality=95)

        print("Saved:", output)

    print("\nTotal pairs:", len(pairs))
    print("STATUS: COMPLETED")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("features", "similarity", "visualize"))
    {"features": extract_features, "similarity": check_similarity, "visualize": visualize_pairs}[parser.parse_args().stage]()

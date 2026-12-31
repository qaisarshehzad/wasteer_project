
import os
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(ROOT, "dataset")
CLASS_ID = 0
errors = []
total_images = 0
total_boxes = 0
empty_labels = 0

for split in ["train", "val"]:
    image_dir = os.path.join(DATASET, "images", split)
    label_dir = os.path.join(DATASET, "labels", split)

    images = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    labels = [f for f in os.listdir(label_dir) if f.endswith(".txt")]

    image_stems = {os.path.splitext(f)[0] for f in images}
    label_stems = {os.path.splitext(f)[0] for f in labels}

    for missing in image_stems - label_stems:
        errors.append(f"{split}: missing label for {missing}")

    for extra in label_stems - image_stems:
        errors.append(f"{split}: extra label {extra}")

    for image in images:
        total_images += 1
        stem = os.path.splitext(image)[0]
        label_path = os.path.join(label_dir, stem + ".txt")

        try:
            with Image.open(os.path.join(image_dir, image)) as im:
                im.verify()
        except Exception as e:
            errors.append(f"Corrupt image {image}: {e}")

        if not os.path.exists(label_path):
            continue

        with open(label_path) as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            empty_labels += 1
            continue

        for line_no, line in enumerate(lines, 1):
            try:
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError("Expected 5 values")

                cls, x, y, w, h = map(float, parts)

                if cls != CLASS_ID:
                    raise ValueError("Incorrect class ID")

                if not (0 <= x <= 1 and 0 <= y <= 1
                        and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError("Invalid YOLO coordinates")

                if x - w/2 < 0 or x + w/2 > 1:
                    raise ValueError("Box exceeds image horizontally")

                if y - h/2 < 0 or y + h/2 > 1:
                    raise ValueError("Box exceeds image vertically")

                total_boxes += 1

            except Exception as e:
                errors.append(f"{stem}, line {line_no}: {e}")

print("TOTAL IMAGES:", total_images)
print("TOTAL BOUNDING BOXES:", total_boxes)
print("EMPTY LABEL FILES:", empty_labels)
print("ERRORS:", errors)

if errors:
    print("RESULT: FAILED")
else:
    print("RESULT: PASSED")

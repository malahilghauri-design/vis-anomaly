"""Dataset loading for MVTec AD.

The dataset layout (one folder per category) is the original MVTec AD
structure:

    <category>/
        train/good/*.png
        test/<defect_type>/*.png
        ground_truth/<defect_type>/*.png   (binary masks, one per test image)

Test images in test/good have no mask. Labels come from the folder name:
"good" means normal, anything else means anomalous.
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
              "leather", "metal_nut", "pill", "screw", "tile",
              "toothbrush", "transistor", "wood", "zipper"]


def list_images(path):
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted(p for p in Path(path).glob("*") if p.suffix.lower() in exts)


def load_image(path, size):
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img)


def load_mask(path, size):
    mask = Image.open(path).convert("L")
    if size is not None:
        mask = mask.resize((size, size), Image.BILINEAR)
    arr = np.asarray(mask).astype(np.float32) / 255.0
    return (arr > 0.5).astype(np.float32)


class MVTecCategory:
    """One MVTec AD category with its train and test splits."""

    def __init__(self, root, category, size=256):
        self.root = Path(root) / category
        self.category = category
        self.size = size
        if not self.root.is_dir():
            raise FileNotFoundError(f"Category folder not found: {self.root}")

    def train_images(self):
        return list_images(self.root / "train" / "good")

    def test_items(self):
        """Return a list of dicts: path, label (0 normal, 1 anomalous),
        mask path or None."""
        items = []
        test_dir = self.root / "test"
        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            label = 0 if defect_dir.name == "good" else 1
            for img_path in list_images(defect_dir):
                mask_path = None
                if label == 1:
                    mask_path = (
                        self.root / "ground_truth" / defect_dir.name
                        / (img_path.stem + "_mask.png")
                    )
                    if not mask_path.exists():
                        mask_path = None
                items.append({"path": img_path, "label": label,
                              "mask_path": mask_path})
        return items

    def test_defect_names(self):
        """Defect folder name per test image, in load_test() order."""
        return [item["path"].parent.name for item in self.test_items()]

    def load_test(self):
        """Load all test images, labels and masks into memory."""
        items = self.test_items()
        images, labels, masks = [], [], []
        for item in items:
            images.append(load_image(item["path"], self.size))
            labels.append(item["label"])
            if item["mask_path"] is not None:
                masks.append(load_mask(item["mask_path"], self.size))
            else:
                masks.append(np.zeros((self.size, self.size), dtype=np.float32))
        return (np.stack(images), np.array(labels, dtype=int),
                np.stack(masks))


def check_dataset(root, categories=CATEGORIES):
    """Check the dataset is present and report image counts per category."""
    report = {}
    for category in categories:
        cat = MVTecCategory(root, category)
        train = cat.train_images()
        test = cat.test_items()
        n_test_normal = sum(1 for t in test if t["label"] == 0)
        n_test_bad = sum(1 for t in test if t["label"] == 1)
        n_masked = sum(1 for t in test if t["mask_path"] is not None)
        report[category] = {
            "train_normal": len(train),
            "test_normal": n_test_normal,
            "test_anomalous": n_test_bad,
            "test_with_mask": n_masked,
        }
    return report

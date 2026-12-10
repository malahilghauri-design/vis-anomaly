"""Tests for the MVTec AD dataset loader, using a tiny fake dataset."""

import numpy as np
from PIL import Image

from src.data import MVTecCategory, check_dataset


def _make_image(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16, 3), value, dtype=np.uint8)).save(path)


def _make_mask(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:8, 4:8] = 255
    Image.fromarray(mask).save(path)


def _build_fake(root):
    base = root / "bottle"
    for i in range(3):
        _make_image(base / "train" / "good" / f"{i:03d}.png", 100)
    for i in range(2):
        _make_image(base / "test" / "good" / f"{i:03d}.png", 100)
    for i in range(2):
        _make_image(base / "test" / "broken" / f"{i:03d}.png", 150)
        _make_mask(base / "ground_truth" / "broken" / f"{i:03d}_mask.png")


def test_loader_counts(tmp_path):
    _build_fake(tmp_path)
    cat = MVTecCategory(tmp_path, "bottle", size=16)
    assert len(cat.train_images()) == 3
    items = cat.test_items()
    assert len(items) == 4
    assert sum(t["label"] for t in items) == 2
    assert sum(t["mask_path"] is not None for t in items) == 2


def test_load_test_shapes(tmp_path):
    _build_fake(tmp_path)
    cat = MVTecCategory(tmp_path, "bottle", size=16)
    images, labels, masks = cat.load_test()
    assert images.shape == (4, 16, 16, 3)
    # Directories sort alphabetically: "broken" before "good".
    assert labels.tolist() == [1, 1, 0, 0]
    assert masks.shape == (4, 16, 16)
    assert masks[0].sum() == 16  # the 4x4 defect region
    assert masks[2].sum() == 0  # a normal image has an empty mask


def test_defect_names_match_load_order(tmp_path):
    _build_fake(tmp_path)
    cat = MVTecCategory(tmp_path, "bottle", size=16)
    _, labels, _ = cat.load_test()
    names = cat.test_defect_names()
    assert len(names) == len(labels)
    # Directories sort alphabetically: "broken" before "good".
    assert names == ["broken", "broken", "good", "good"]


def test_check_dataset(tmp_path):
    _build_fake(tmp_path)
    report = check_dataset(tmp_path, ["bottle"])
    assert report["bottle"]["train_normal"] == 3
    assert report["bottle"]["test_anomalous"] == 2
    assert report["bottle"]["test_with_mask"] == 2

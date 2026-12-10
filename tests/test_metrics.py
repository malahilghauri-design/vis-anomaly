"""Tests for the evaluation metrics, using synthetic data with known answers."""

import numpy as np

from src.metrics import (aupro, compute_pro_curve, image_auroc, pixel_auroc,
                         threshold_metrics)


def test_threshold_metrics_perfect():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    out = threshold_metrics(scores, labels, 0.5)
    assert out["precision"] == 1.0
    assert out["recall"] == 1.0
    assert out["f1"] == 1.0
    assert out["false_positive_rate"] == 0.0
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (2, 0, 0, 2)


def test_threshold_metrics_partial():
    # Threshold 0.5 flags one normal and one anomalous image.
    scores = np.array([0.1, 0.6, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    out = threshold_metrics(scores, labels, 0.5)
    assert out["tp"] == 2
    assert out["fp"] == 1
    assert out["fn"] == 0
    assert out["tn"] == 1
    assert out["precision"] == 2 / 3
    assert out["recall"] == 1.0
    assert out["false_positive_rate"] == 0.5
    assert abs(out["f1"] - 0.8) < 1e-9


def test_image_auroc_perfect():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(scores, labels) == 1.0


def test_image_auroc_chance():
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(scores, labels) == 0.5


def test_pixel_auroc_perfect():
    maps = np.array([[[0.0, 0.0], [1.0, 1.0]]])
    masks = np.array([[[0.0, 0.0], [1.0, 1.0]]])
    assert pixel_auroc(maps, masks) == 1.0


def test_aupro_perfect():
    # Anomaly map matches the mask exactly: PRO is 1 at every threshold.
    maps = np.zeros((2, 8, 8), dtype=np.float32)
    masks = np.zeros((2, 8, 8), dtype=np.float32)
    maps[0, 2:5, 2:5] = 1.0
    masks[0, 2:5, 2:5] = 1.0
    maps[1, 5:7, 5:7] = 1.0
    masks[1, 5:7, 5:7] = 1.0
    assert aupro(maps, masks) == 1.0


def test_aupro_random_is_low():
    rng = np.random.default_rng(0)
    maps = rng.random((4, 16, 16)).astype(np.float32)
    masks = np.zeros((4, 16, 16), dtype=np.float32)
    masks[:, 4:8, 4:8] = 1.0
    value = aupro(maps, masks)
    assert 0.0 <= value < 0.6


def test_pro_curve_monotone_fpr():
    rng = np.random.default_rng(1)
    maps = rng.random((3, 16, 16)).astype(np.float32)
    masks = np.zeros((3, 16, 16), dtype=np.float32)
    masks[:, 4:8, 4:8] = 1.0
    fpr, pro = compute_pro_curve(maps, masks)
    assert np.all(np.diff(fpr) >= 0)
    assert np.all((pro >= 0) & (pro <= 1))
    assert fpr.max() <= 0.3 + 1e-9

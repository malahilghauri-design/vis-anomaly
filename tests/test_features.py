"""Tests for the feature extractor helpers (no weights needed)."""

import numpy as np
import torch

from src.features import FeatureExtractor


def test_neighbourhood_pooling_shape():
    feat = torch.randn(2, 8, 6, 6)
    out = FeatureExtractor._neighbourhood(feat, patch=3)
    assert out.shape == (2, 8, 6, 6)


def test_neighbourhood_pooling_values():
    # A single hot pixel spreads to its 3x3 neighbourhood with value 1/9.
    feat = torch.zeros(1, 1, 5, 5)
    feat[0, 0, 2, 2] = 9.0
    out = FeatureExtractor._neighbourhood(feat, patch=3)
    assert out[0, 0, 2, 2].item() == 1.0
    assert out[0, 0, 1, 1].item() == 1.0
    assert out[0, 0, 0, 0].item() == 0.0


def test_feature_dim():
    assert FeatureExtractor.feature_dim == 384

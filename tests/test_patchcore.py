"""Tests for the PatchCore-lite memory bank and scoring."""

import numpy as np

from src.patchcore import PatchCore, greedy_coreset


def _random_patches(n=8, h=4, w=4, d=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, h, w, d)).astype(np.float32)


def test_greedy_coreset_size():
    feats = np.random.default_rng(0).normal(size=(100, 8)).astype(np.float32)
    keep = greedy_coreset(feats, fraction=0.10, seed=0)
    assert len(keep) == 10
    assert len(set(keep.tolist())) == 10


def test_fit_bank_size():
    model = PatchCore(coreset_fraction=0.10).fit(_random_patches())
    # 8 images x 16 patches = 128 patches, 10 percent kept.
    assert model.bank.shape == (12, 16)


def test_score_shapes_and_range():
    model = PatchCore(coreset_fraction=0.10).fit(_random_patches())
    feats = _random_patches(seed=1)
    maps = model.score_patches(feats)
    assert maps.shape == (8, 4, 4)
    assert np.all(maps >= 0)
    scores, upsampled = model.score_images(feats, image_size=32)
    assert scores.shape == (8,)
    assert upsampled.shape == (8, 32, 32)
    assert np.allclose(scores, maps.reshape(8, -1).max(axis=1), rtol=1e-3)


def test_known_patch_scores_zero():
    # Patches identical to the training patches score (near) zero.
    train = _random_patches(n=4, seed=2)
    model = PatchCore(coreset_fraction=1.0).fit(train)
    maps = model.score_patches(train)
    assert np.allclose(maps, 0.0, atol=1e-5)


def test_far_patch_scores_high():
    train = _random_patches(n=4, seed=3)
    model = PatchCore(coreset_fraction=1.0).fit(train)
    far = np.full((2, 4, 4, 16), 100.0, dtype=np.float32)
    maps = model.score_patches(far)
    assert maps.min() > 10.0


def test_same_seed_same_bank():
    train = _random_patches(n=32, seed=4)
    bank_a = PatchCore(coreset_fraction=0.10, seed=0).fit(train).bank
    bank_b = PatchCore(coreset_fraction=0.10, seed=0).fit(train).bank
    assert np.array_equal(bank_a, bank_b)


def test_different_seed_different_bank():
    # With 32 images x 16 patches = 512 patches, the 30,000 pool cap does
    # not apply, so only the coreset start differs; banks must still
    # differ because the greedy start patch is seed-dependent.
    train = _random_patches(n=32, seed=4)
    bank_a = PatchCore(coreset_fraction=0.10, seed=0).fit(train).bank
    bank_b = PatchCore(coreset_fraction=0.10, seed=1).fit(train).bank
    assert not np.array_equal(bank_a, bank_b)

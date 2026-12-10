"""PatchCore-lite: memory bank, coreset subsampling and scoring.

Method (Roth et al., "Towards Total Recall in Industrial Anomaly
Detection", CVPR 2022), with a ResNet18 backbone instead of WideResNet50:

1. Patch embeddings from all normal training images form a memory bank.
2. A fixed-size random candidate pool (30,000 patches) is drawn first,
   then the bank is reduced with greedy k-center coreset subsampling.
   The pool step keeps the coreset fast on CPU; the paper selects from
   the full patch set.
3. A test patch is scored by its distance to the nearest bank entry,
   reweighted by that entry's own nearest neighbour distance (the
   paper's Eq. 7). The image score is the maximum patch score.
4. The per-patch scores form an anomaly map, upsampled to the image
   size and Gaussian smoothed.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import NearestNeighbors


def greedy_coreset(features, fraction=0.10, seed=0):
    """Greedy k-center coreset selection (Sener and Savarese, 2018).

    features: (N, D) array. Returns the indices of the selected subset.
    Uses the squared distance identity so each iteration is a single
    matrix-vector product instead of a full distance matrix.
    """
    rng = np.random.default_rng(seed)
    n = len(features)
    target = max(1, int(n * fraction))
    norms_sq = np.einsum("ij,ij->i", features, features)
    start = int(rng.integers(0, n))
    selected = [start]
    min_dist_sq = norms_sq + norms_sq[start] - 2.0 * (features @ features[start])
    for _ in range(1, target):
        idx = int(np.argmax(min_dist_sq))
        selected.append(idx)
        dist_sq = norms_sq + norms_sq[idx] - 2.0 * (features @ features[idx])
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
    return np.array(selected, dtype=int)


class PatchCore:
    def __init__(self, coreset_fraction=0.10, n_neighbours=1, seed=0):
        self.coreset_fraction = coreset_fraction
        self.n_neighbours = n_neighbours
        self.seed = seed
        self.bank = None
        self.bank_nn_dist = None
        self.nn = None

    def fit(self, patch_features):
        """patch_features: (N, H, W, D). Build the subsampled memory bank.

        The full patch pool is large (hundreds of thousands of patches),
        so a fixed-size random candidate pool is drawn first and the
        greedy coreset is selected from that pool. Both random draws use
        self.seed, so the same seed reproduces the same bank.
        """
        flat = patch_features.reshape(-1, patch_features.shape[-1])
        rng = np.random.default_rng(self.seed)
        if len(flat) > 30000:
            pool_idx = rng.choice(len(flat), size=30000, replace=False)
            pool = flat[pool_idx]
        else:
            pool = flat
        keep = greedy_coreset(pool, fraction=self.coreset_fraction,
                              seed=self.seed)
        self.bank = pool[keep]
        # Each bank entry's distance to its nearest other bank entry,
        # used for the reweighting.
        nn = NearestNeighbors(n_neighbors=2, algorithm="auto").fit(self.bank)
        dists, _ = nn.kneighbors(self.bank)
        self.bank_nn_dist = dists[:, 1]
        self.nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(self.bank)
        return self

    def score_patches(self, patch_features):
        """Score every patch. Returns (N, H, W) anomaly maps."""
        n, h, w, _ = patch_features.shape
        flat = patch_features.reshape(-1, patch_features.shape[-1])
        dists, idx = self.nn.kneighbors(flat, n_neighbors=1)
        dists = dists[:, 0]
        nearest_nn = self.bank_nn_dist[idx[:, 0]]
        # PatchCore reweighting: w = 1 - exp(-d / d_nn), score = w * d.
        weight = 1.0 - np.exp(-dists / np.maximum(nearest_nn, 1e-8))
        scores = weight * dists
        return scores.reshape(n, h, w)

    def score_images(self, patch_features, image_size=256):
        """Return image scores and upsampled, smoothed anomaly maps."""
        patch_scores = self.score_patches(patch_features)
        image_scores = patch_scores.reshape(len(patch_scores), -1).max(axis=1)
        maps = []
        for score_map in patch_scores:
            up = np.array(Image.fromarray(score_map.astype(np.float32)).resize(
                (image_size, image_size), Image.BILINEAR))
            maps.append(gaussian_filter(up, sigma=4))
        return image_scores, np.stack(maps)

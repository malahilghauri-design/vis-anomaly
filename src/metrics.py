"""Evaluation metrics: image-level AUROC, pixel-level AUROC and AUPRO.

AUPRO (area under the per-region overlap curve) is the standard
localisation metric of the MVTec AD benchmark (Bergmann et al., 2021):
for each false positive rate threshold up to 0.3, the per-region overlap
(PRO) is the mean, over all ground truth connected components, of the
fraction of each component covered by the predicted mask. AUPRO is the
area under the PRO curve over FPR in [0, 0.3], divided by 0.3.
"""

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import auc, roc_auc_score, roc_curve


def threshold_metrics(scores, labels, threshold):
    """Precision, recall, F1 and false positive rate at one threshold.

    scores: image-level anomaly scores. labels: 0 normal, 1 anomalous.
    Returns a dict of plain floats. An image is flagged anomalous when
    its score is at least the threshold.
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    pred = scores >= threshold
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    fpr = fp / max(fp + tn, 1)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fpr),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def image_auroc(scores, labels):
    return float(roc_auc_score(labels, scores))


def pixel_auroc(maps, masks):
    return float(roc_auc_score(masks.ravel(), maps.ravel()))


def _components(mask):
    """Connected components of a binary mask (8-connectivity)."""
    structure = np.ones((3, 3), dtype=int)
    labelled, count = label(mask, structure=structure)
    return [labelled == i for i in range(1, count + 1)]


def compute_pro_curve(maps, masks, n_thresholds=200):
    """Return (fpr, pro) arrays for the per-region overlap curve.

    Thresholds are chosen from the anomaly map values so that the FPR
    grid covers [0, 0.3].
    """
    flat_maps = maps.ravel()
    flat_masks = masks.ravel()
    fpr, _, thresholds = roc_curve(flat_masks, flat_maps)
    # Keep thresholds whose FPR is at most 0.3, plus the endpoints.
    keep = fpr <= 0.3
    fpr = fpr[keep]
    thresholds = thresholds[keep]
    if len(thresholds) == 0:
        return np.array([0.0, 0.3]), np.array([0.0, 0.0])
    # roc_curve returns one threshold per distinct score, which can be
    # hundreds of thousands. Subsample to at most n_thresholds evenly
    # spaced thresholds so the per-region overlap loop stays fast.
    if len(thresholds) > n_thresholds:
        idx = np.unique(
            np.linspace(0, len(thresholds) - 1, n_thresholds).astype(int))
        fpr = fpr[idx]
        thresholds = thresholds[idx]
    # All ground truth components, grouped per image.
    comp_per_image = []
    for mask in masks:
        comp_per_image.append(_components(mask > 0.5))
    if all(len(c) == 0 for c in comp_per_image):
        return np.array([0.0, 0.3]), np.array([0.0, 0.0])
    pro = []
    for threshold in thresholds:
        pred = maps >= threshold
        total = 0.0
        count = 0
        for img_idx, comps in enumerate(comp_per_image):
            for comp in comps:
                total += float((pred[img_idx] & comp).sum()) / max(
                    float(comp.sum()), 1.0)
                count += 1
        pro.append(total / max(count, 1))
    return np.array(fpr), np.array(pro)


def aupro(maps, masks, n_thresholds=200):
    """AUPRO integrated over FPR in [0, 0.3], normalised by 0.3."""
    fpr, pro = compute_pro_curve(maps, masks, n_thresholds)
    if len(fpr) < 2:
        return 0.0
    order = np.argsort(fpr)
    fpr, pro = fpr[order], pro[order]
    # Interpolate onto a uniform grid up to 0.3 and integrate.
    grid = np.linspace(0.0, 0.3, 300)
    pro_grid = np.interp(grid, fpr, pro, left=pro[0], right=pro[-1])
    return float(np.trapezoid(pro_grid, grid) / 0.3)

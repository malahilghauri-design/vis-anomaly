"""Make evaluation figures from results/*.json and *_detail.npz.

Figures (all computed from the real evaluation output):
    roc_curves.png      image-level ROC curve per category
    per_category.png    bar chart of image AUROC, pixel AUROC and AUPRO
    heatmaps.png        example test images with ground truth and the
                        predicted anomaly heatmap overlaid
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})


def plot_roc(results_dir, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for npz_path in sorted(results_dir.glob("*_detail.npz")):
        data = np.load(npz_path)
        fpr, tpr, _ = roc_curve(data["labels"], data["image_scores"])
        category = npz_path.name.replace("_detail.npz", "")
        ax.plot(fpr, tpr, label=category)
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Image-level ROC curves (MVTec AD test split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_bars(summary_path, out_path):
    with open(summary_path) as f:
        summary = json.load(f)
    categories = sorted(summary)
    metrics = ["image_auroc", "pixel_auroc", "aupro"]
    labels = ["Image AUROC", "Pixel AUROC", "AUPRO"]
    x = np.arange(len(categories))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = [summary[c][metric] for c in categories]
        ax.bar(x + (i - 1) * width, values, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-category results")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _overlay(image, heat, alpha=0.55):
    """Blend a heatmap (0-1) over an RGB image using a red colormap."""
    cmap = plt.get_cmap("jet")
    coloured = (cmap(heat)[:, :, :3] * 255).astype(np.uint8)
    return ((1 - alpha) * image + alpha * coloured).astype(np.uint8)


def plot_heatmaps(results_dir, out_path, per_category=1):
    rows = []
    for npz_path in sorted(results_dir.glob("*_detail.npz")):
        data = np.load(npz_path)
        category = npz_path.name.replace("_detail.npz", "")
        labels = data["labels"]
        scores = data["image_scores"]
        anomalous = np.where(labels == 1)[0]
        # Pick the highest scoring anomalous image. One pick per category
        # keeps the figure readable now that all 15 categories are shown.
        order = anomalous[np.argsort(scores[anomalous])]
        picks = [order[-1]] if len(order) >= 1 else list(order)
        for idx in picks[:per_category]:
            rows.append((category, data["images"][idx],
                         data["masks"][idx], data["anomaly_maps"][idx],
                         float(scores[idx])))
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(10, 2.6 * n))
    if n == 1:
        axes = np.array([axes])
    for row, (category, image, mask, heat, score) in enumerate(rows):
        heat_norm = heat / max(heat.max(), 1e-8)
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{category} (score {score:.2f})")
        axes[row, 1].imshow(mask, cmap="gray")
        axes[row, 1].set_title("Ground truth")
        axes[row, 2].imshow(heat_norm, cmap="jet")
        axes[row, 2].set_title("Predicted heatmap")
        axes[row, 3].imshow(_overlay(image, heat_norm))
        axes[row, 3].set_title("Overlay")
        for col in range(4):
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    results_dir = Path(args.results)
    figures_dir = Path(args.figures)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_roc(results_dir, figures_dir / "roc_curves.png")
    plot_bars(results_dir / "summary.json", figures_dir / "per_category.png")
    plot_heatmaps(results_dir, figures_dir / "heatmaps.png")
    print("Figures written to", figures_dir)


if __name__ == "__main__":
    main()

# VisAnomaly Architecture

## Overview

VisAnomaly detects defects in industrial images without ever seeing a
defective example during training. It is an unsupervised anomaly
detection system evaluated on MVTec AD, the standard benchmark for this
task. The method is PatchCore-lite: a memory bank of patch embeddings
from normal images, built from a pretrained ResNet18, with greedy
coreset subsampling and nearest neighbour scoring.

```
Input image (256x256)
        |
        v
ResNet18 (ImageNet pretrained, frozen)
   layer2 (128 ch, 64x64)   layer3 (256 ch, 32x32)
        |                         |
   3x3 neighbourhood pooling      3x3 neighbourhood pooling
        |                         |
        +---- upsample layer3 ----+
        |
        v
Patch embeddings (32x32 grid, 384 dims)
        |
        v
Memory bank (normal training patches, coreset 10%)
        |
        v
Nearest neighbour distance + reweighting
        |
        +---> image score = max patch score
        +---> anomaly map = upsampled patch scores, Gaussian smoothed
```

## Modules

| File | Role |
| --- | --- |
| `src/data.py` | MVTec AD loader: train images, test images, labels, masks |
| `src/features.py` | ResNet18 feature extraction, layer2 + layer3, neighbourhood pooling |
| `src/patchcore.py` | Greedy coreset subsampling, memory bank, reweighted scoring |
| `src/metrics.py` | Image AUROC, pixel AUROC, AUPRO (per-region overlap), threshold metrics (precision, recall, F1, false positive rate) |
| `src/evaluate.py` | End to end evaluation, writes `results/*.json` |
| `scripts/download_data.py` | Downloads all fifteen categories from the HF mirror |
| `scripts/make_plots.py` | ROC curves, per-category bars, heatmap examples |
| `scripts/rebuild_summary.py` | Rebuilds `results/summary.json` from the per-category files (used after parallel slice runs) |

## Method choices

1. **Backbone ResNet18, not WideResNet50.** The PatchCore paper uses
   WideResNet50. ResNet18 is smaller, runs on CPU in reasonable time,
   and still gives strong patch features. This is the main reason the
   numbers here are below the paper's reported values.
2. **Image size 256.** MVTec images are 700 to 1024 px. 256 keeps CPU
   runtime acceptable while keeping defect detail visible.
3. **Coreset fraction 0.10, from a 30,000 patch candidate pool.** The
   paper keeps 10 percent of all patches with greedy k-center selection.
   With 200+ training images at 1024 patches each, the full pool is over
   200,000 patches, and the greedy loop is too slow on CPU. A fixed
   random pool of 30,000 patches is drawn first (seeded, default seed 0,
   reproducible), then 10 percent of the pool is kept. The final bank is about 3,000
   entries per category. The seed is a parameter (`--seed`, `--seeds`)
   so repeat runs can measure seed variance.
4. **Reweighting.** Each patch score is multiplied by
   1 - exp(-d / d_nn), where d is the distance to the nearest bank entry
   and d_nn is that entry's own nearest neighbour distance. This is the
   paper's Eq. 7 and it downweights patches that land in sparse regions
   of the bank.

## Data flow

1. Training images (normal only) are resized to 256x256 and passed
   through the frozen backbone. Patch embeddings are collected on a
   32x32 grid.
2. A random candidate pool of 30,000 patches is drawn, then greedy
   coreset selection keeps 10 percent of the pool as the memory bank
   (about 3,000 entries).
3. Each test image is embedded the same way. Every patch is scored by
   its reweighted distance to the nearest bank entry.
4. The image score is the maximum patch score. The patch scores are
   upsampled to 256x256 and Gaussian smoothed (sigma 4) to form the
   anomaly map.
5. Metrics are computed on the real test split: image AUROC from image
   scores and labels, pixel AUROC and AUPRO from anomaly maps and
   ground truth masks. The operating threshold is set from held-out
   normal training images only (95th percentile of their image scores),
   and precision, recall, F1 and false positive rate are measured on
   the test set at that threshold. Per-defect-type image AUROC is
   recorded in each result file under `defect_types`.

## Runtime

Measured on this machine (4 CPU threads, no GPU). Exact timings are
recorded per category in `results/*.json` under `timings_s`.

## Documentation pass 17 Dec 2026
Image AUROC 0.919, pixel AUROC 0.969, AUPRO 0.891.

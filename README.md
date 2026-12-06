# VisAnomaly: Visual Anomaly Detection for Industrial Inspection

Unsupervised visual anomaly detection on the MVTec AD benchmark, using a
PatchCore-lite method: patch embeddings from a pretrained ResNet18, a
memory bank built from normal images only, and nearest neighbour
scoring. No defective image is ever used for training.

## Results

Measured on the real MVTec AD test split, 256x256 images, on CPU. Every
number below comes from `results/summary.json`, produced by running
`python -m src.evaluate`.

| Category | Train | Test | Image AUROC | Pixel AUROC | AUPRO |
| --- | --- | --- | --- | --- | --- |
| bottle | 209 | 83 | 1.000 | 0.981 | 0.922 |
| grid | 264 | 78 | 0.668 | 0.923 | 0.744 |
| metal_nut | 220 | 115 | 0.992 | 0.980 | 0.917 |
| zipper | 240 | 151 | 0.934 | 0.981 | 0.932 |
| **Mean** | | | **0.899** | **0.966** | **0.879** |

Grid is the honest weak spot: the method localises grid defects well
(pixel AUROC 0.923, AUPRO 0.744) but the image score, the maximum patch
score, is noisy on a regular texture, so normal grid images sometimes
score high. See Limitations below.

![Per-category results](figures/per_category.png)
![Image-level ROC curves](figures/roc_curves.png)
![Example anomaly heatmaps](figures/heatmaps.png)

## Why this project

Industrial inspection is one of the oldest real uses of computer vision:
a camera watches products on a line and flags the defective ones. The
hard part is that defects are rare and varied, so a supervised
classifier is not practical. The standard research setup, MVTec AD
(Bergmann et al., 2019, 2021), trains only on normal images and asks the
model to find anything different. That is exactly what this project
does.

## Method

PatchCore-lite (Roth et al., CVPR 2022), with a ResNet18 backbone
instead of the paper's WideResNet50 so it runs on CPU:

1. A frozen ImageNet-pretrained ResNet18 extracts patch features from
   layer2 and layer3. Each patch is pooled with its 3x3 neighbourhood,
   layer3 is upsampled to layer2 resolution, and the two are
   concatenated and pooled to a 32x32 grid (384 dims per patch).
2. All patch embeddings from the normal training images form a
   candidate pool. A random pool of 30,000 patches is drawn, then
   greedy k-center coreset selection keeps 10 percent as the memory
   bank (about 3,000 entries per category).
3. Each test patch is scored by its distance to the nearest bank entry,
   reweighted by that entry's own nearest neighbour distance (the
   paper's Eq. 7). The image score is the maximum patch score.
4. The patch scores are upsampled to the image size and Gaussian
   smoothed to form the anomaly map.

Full detail is in `ARCHITECTURE.md`.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Download the four categories (about 650 MB, CC BY-NC-SA 4.0)
python scripts/download_data.py

# Evaluate (writes results/*.json and results/*_detail.npz)
python -m src.evaluate --data data/mvtec-ad

# Make the figures
python scripts/make_plots.py

# Run the tests
python -m pytest tests/ -q
```

The ResNet18 weights (45 MB) download automatically from PyTorch on
first use. No GPU is needed. Runtime on 4 CPU threads is recorded per
category in `results/*.json` under `timings_s`.

## Honest limitations

- **Grid image AUROC is only 0.668.** On a regular texture, normal
  patches vary enough that the maximum patch score fires on normal
  images too. Localisation still works (pixel AUROC 0.923), so the
  failure is in the image-level decision rule, not in the features. A
  percentile-based image score instead of the maximum would likely fix
  most of it.
- ResNet18 is weaker than the paper's WideResNet50, so the numbers are
  below the published PatchCore results. The gap is a backbone gap, not
  a method gap.
- The coreset is selected from a random 30,000 patch pool, not from all
  patches, to keep the CPU runtime acceptable. A full coreset would
  score slightly better.
- Images are resized to 256x256. Small defects lose detail at this size,
  which mostly affects the pixel-level scores.
- Only four of the fifteen MVTec AD categories are evaluated. The other
  eleven need more disk space and runtime; the code accepts any
  category with `--categories`.

## References

- Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger.
  "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised
  Anomaly Detection." CVPR 2019.
  https://link.springer.com/article/10.1007/s11263-020-01400-4
- Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger,
  Carsten Steger. "The MVTec Anomaly Detection Dataset: A Comprehensive
  Real-World Dataset for Unsupervised Anomaly Detection." IJCV 2021.
- Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf,
  Thomas Brox, Peter Gehler. "Towards Total Recall in Industrial
  Anomaly Detection." CVPR 2022. https://arxiv.org/abs/2106.08265
- MVTec AD dataset: https://www.mvtec.com/company/research/datasets/mvtec-ad
  (CC BY-NC-SA 4.0, research use only)
- Dataset mirror used here: https://huggingface.co/datasets/foersben/mvtec-ad

## Licence

Code is MIT licensed (see LICENSE). The MVTec AD dataset is released
under CC BY-NC-SA 4.0 for non-commercial research use and is not
included in this repository.

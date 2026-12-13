# VisAnomaly: Visual Anomaly Detection for Industrial Inspection

Unsupervised visual anomaly detection on the MVTec AD benchmark, using a
PatchCore-lite method: patch embeddings from a pretrained ResNet18, a
memory bank built from normal images only, and nearest neighbour
scoring. No defective image is ever used for training.

Repository: https://github.com/malahilghauri-design/vis-anomaly
Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia
University of Bahawalpur, https://www.linkedin.com/in/malahil-ghauri-4b5812357. Status: measured research project, seed 0
headline run on all 15 categories, with seed repeats for bottle and
grid.

## Headline result

Best measured headline first: the mean over 15 categories is image
AUROC 0.919 (category bootstrap CI 0.873 to 0.957), pixel AUROC
0.969 and AUPRO 0.891. The exploratory P3 scoring rule (99th
percentile of the anomaly map, measured on the test split) reached
0.947 and is labelled exploratory, not confirmatory. The weakness
stays up top: grid detection fails while grid localisation works,
with grid image AUROC 0.668 (bootstrap 95 percent CI 0.536 to
0.790), recall at the operating threshold 0.140 (8 of 57 defective
images), and grid pixel AUROC 0.923. The published PatchCore-10
result with a WideResNet50
backbone is higher on detection: image AUROC 0.990, pixel AUROC
0.981, AUPRO 0.935. This project used ResNet18 on CPU, so the
comparison measures a smaller backbone setup against the paper setup.

Question: how well does a CPU sized PatchCore-lite detect and
localise defects across every MVTec AD category, where does it fail,
what does scoring cost, and does the image scoring rule explain the
weak categories?

## Conditions

| Condition | Image score rule | Scope |
| --- | --- | --- |
| B0 | Maximum patch score, original rule | Seed 0, 15 categories, headline |
| P1 | Mean of top 0.1 percent of anomaly map pixels | Stored seed 0 maps, 15 categories |
| P2 | Mean of top 1 percent of anomaly map pixels | Stored seed 0 maps, 15 categories |
| P3 | 99th percentile of anomaly map pixels | Stored seed 0 maps, 15 categories |
| P4 | Mean of all anomaly map pixels | Stored seed 0 maps, 15 categories |
| Paper PatchCore-10 | Published WideResNet50, 10 percent coreset | External published values |
| Paper PatchCore-25 | Published WideResNet50, 25 percent coreset | External published values |

P1 to P4 were measured by `scripts/run_stats.py` from the stored
anomaly maps. That ablation reads the test split, so it is
exploratory evidence about the scoring rule, not a confirmatory
replacement for B0.

| Rule | Mean image AUROC | Category bootstrap 95 percent CI | Difference vs B0 | Categories better |
| --- | --- | --- | --- | --- |
| B0 max patch | 0.919 | 0.874 to 0.957 | 0.000 | reference |
| P1 top 0.1 percent mean | 0.913 | 0.858 to 0.954 | -0.006 (CI -0.019 to 0.004) | 5 of 15 |
| P2 top 1 percent mean | 0.935 | 0.890 to 0.968 | +0.015 (CI 0.006 to 0.025) | 10 of 15 |
| P3 map 99th percentile | 0.947 | 0.909 to 0.976 | +0.028 (CI 0.013 to 0.043) | 13 of 15 |
| P4 map mean | 0.897 | 0.831 to 0.953 | -0.023 (CI -0.063 to 0.014) | 5 of 15 |

The maximum patch rule is the weak part on regular textures. A
percentile rule scored higher on this test split, and the map mean
scored lower, which shows that smoothing the score helps only up to a
point. Full per category values are in `results/scoring_ablation.csv`
and `results/stats.json`.

![Scoring rule ablation](figures/scoring_ablation.png)
![Headline comparison and scoring cost](figures/headline_comparison.png)

Cost: recorded CPU score time averaged 0.101 seconds per test image
across categories, median 0.095 seconds. Total recorded time across
categories was 5,843.8 seconds including loading, feature extraction,
fitting and scoring. Per category timings are in
`results/summary.json`.

Failure analysis: the worst defect types by image AUROC against
normal test images were grid broken 0.563 (n 12), tile gray_stroke
0.653 (n 16), grid glue 0.671 (n 11), grid bent 0.679 (n 12) and
screw thread_side 0.730 (n 23). The pooled operating point across
category thresholds was precision 0.951, recall 0.779, F1 0.856 and
false positive rate 0.109, from TP 980, FP 51, FN 278 and TN 416.
That pooled row is descriptive because category prevalences differ.

Evidence map: `docs/CLAIMS_LEDGER.md` lists every claim with its
evidence file. `REPRODUCIBILITY.md` gives exact scope, entry points,
statistics protocol and licences. `CITATION.cff` gives citation
metadata. Headline tables rebuild from `results/headline.csv`,
`results/scoring_ablation.csv` and `results/stats.json`.

## Results

Measured on the real MVTec AD test split, 256x256 images, on CPU. Every
number below comes from `results/summary.json`, produced by running
`python -m src.evaluate`. All fifteen categories are evaluated, seed 0.
The previous four-category mean was 0.899 image AUROC; the fifteen
category mean is 0.919.

| Category | Train | Test | Image AUROC | Pixel AUROC | AUPRO | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| bottle | 209 | 83 | 1.000 | 0.981 | 0.922 | 0.969 |
| cable | 224 | 150 | 0.970 | 0.980 | 0.911 | 0.871 |
| capsule | 219 | 132 | 0.952 | 0.986 | 0.918 | 0.838 |
| carpet | 280 | 117 | 0.881 | 0.982 | 0.900 | 0.894 |
| grid | 264 | 78 | 0.668 | 0.923 | 0.744 | 0.246 |
| hazelnut | 391 | 110 | 1.000 | 0.986 | 0.946 | 0.986 |
| leather | 245 | 124 | 0.987 | 0.991 | 0.963 | 0.957 |
| metal_nut | 220 | 115 | 0.992 | 0.980 | 0.917 | 0.973 |
| pill | 267 | 167 | 0.952 | 0.976 | 0.926 | 0.854 |
| screw | 320 | 160 | 0.820 | 0.982 | 0.919 | 0.674 |
| tile | 230 | 117 | 0.873 | 0.925 | 0.757 | 0.692 |
| toothbrush | 60 | 42 | 0.897 | 0.988 | 0.886 | 0.952 |
| transistor | 213 | 100 | 0.914 | 0.957 | 0.899 | 0.647 |
| wood | 247 | 79 | 0.952 | 0.913 | 0.823 | 0.924 |
| zipper | 240 | 151 | 0.934 | 0.981 | 0.932 | 0.930 |
| **Mean** | | | **0.919** | **0.969** | **0.891** | **0.827** |

Grid is the honest weak spot: the method localises grid defects well
(pixel AUROC 0.923, AUPRO 0.744) but the image score, the maximum patch
score, is noisy on a regular texture, so normal grid images sometimes
score high. Screw (0.820) and tile (0.873) are the next weakest. See
Limitations below.

## Seed variance

Two categories were run with three seeds (0, 1, 2) to check how much
the numbers move. Bottle is perfectly stable: image AUROC 1.000 on all
three seeds (std 0.000), pixel AUROC 0.981 (std 0.000), AUPRO 0.925
(std 0.003), F1 0.977 (std 0.011). Grid moves a lot: image AUROC 0.668,
0.565, 0.664, mean 0.632, standard deviation 0.048, range 0.565 to
0.668. Pixel AUROC and AUPRO barely move on grid: pixel AUROC mean
0.923 (std 0.005), AUPRO mean 0.748 (std 0.008). F1 at the operating
threshold is 0.246, 0.356, 0.242 (mean 0.282). So the grid image AUROC
of 0.668 in the table above is a single-seed number and could easily be
0.57 or 0.66 on another seed, while the localisation numbers are
stable. This is more evidence that the image-level decision rule, not
the features, is the problem on grid. Full per-seed numbers are in
`results/summary_seeds.json` and `results/seeds/`. No other category
has repeat runs yet, so their numbers also carry no uncertainty
estimate.

![Per-category results](figures/per_category.png)
![Image-level ROC curves](figures/roc_curves.png)
![Example anomaly heatmaps](figures/heatmaps.png)

## Operating point

AUROC and AUPRO are ranking metrics; a factory needs a threshold. The
operating threshold is set from normal training images only, never from
the test set: 20 percent of the training images are held out, a second
memory bank is fit on the other 80 percent, and the threshold is the
95th percentile of the held-out image scores. Precision, recall, F1 and
false positive rate are then measured on the test set at that threshold.
The F1 column above is that measurement. Mean precision is 0.944, mean
recall 0.778, mean false positive rate 0.122.

The threshold exposes the grid problem clearly: at the operating point
grid recall is only 0.140 (8 of 57 defective images flagged) with
precision 1.000, because normal grid images score almost as high as
defective ones, so the threshold sits high. Transistor (recall 0.55)
and screw (recall 0.53) are the next weakest at the operating point.
Per-defect-type image AUROC (each defect type against the normal test
images) is recorded in every `results/<category>.json` under
`defect_types`. The worst defect types are grid broken (0.563), tile
gray_stroke (0.653), screw thread_side (0.730) and screw
manipulated_front (0.734).

## Comparison with the published PatchCore numbers

PatchCore-10 in the table below is the paper's result with a 10 percent
coreset, the same fraction this project uses (Roth et al., CVPR 2022,
supplementary Tables S1, S2 and S3; the numbers are in
`results/patchcore_paper.json`). The paper uses a WideResNet50 backbone
and 224x224 images; this project uses ResNet18 and 256x256 images on
CPU, so the gap is a backbone and setup gap, not a method gap. Image
AUROC is shown per category; pixel AUROC and AUPRO means are below the
table.

| Category | This project, image AUROC | PatchCore-10, image AUROC |
| --- | --- | --- |
| bottle | 1.000 | 1.000 |
| cable | 0.970 | 0.994 |
| capsule | 0.952 | 0.978 |
| carpet | 0.881 | 0.987 |
| grid | 0.668 | 0.979 |
| hazelnut | 1.000 | 1.000 |
| leather | 0.987 | 1.000 |
| metal_nut | 0.992 | 1.000 |
| pill | 0.952 | 0.960 |
| screw | 0.820 | 0.970 |
| tile | 0.873 | 0.989 |
| toothbrush | 0.897 | 0.997 |
| transistor | 0.914 | 1.000 |
| wood | 0.952 | 0.990 |
| zipper | 0.934 | 0.995 |
| **Mean** | **0.919** | **0.990** |

Mean pixel AUROC: this project 0.969, PatchCore-10 0.981. Mean AUPRO
(PRO): this project 0.891, PatchCore-10 0.935. The localisation gap is
much smaller than the detection gap, which matches the diagnosis that
the image-level scoring rule is the bottleneck, not the features. On
AUPRO this project matches or beats the paper on three categories:
metal_nut 0.917 vs 0.913, hazelnut 0.946 vs 0.939, transistor 0.899 vs
0.835. Those edges are small and this project's AUPRO is an
approximation (at most 200 thresholds, interpolated), so they should be
read as "about equal", not as a win.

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
   bank (about 3,000 entries per category). The pool draw and the
   coreset start are seeded (default 0); pass `--seed` or `--seeds`
   to repeat with a different seed.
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

# Download all fifteen categories (about 5.0 GB, CC BY-NC-SA 4.0)
python scripts/download_data.py

# Evaluate (writes results/*.json and results/*_detail.npz)
python -m src.evaluate --data data/mvtec-ad

# Repeat with more seeds (seed 0 files stay the same; other seeds go
# to results/seeds/ and results/summary_seeds.json holds mean and spread)
python -m src.evaluate --data data/mvtec-ad --categories grid --seeds 0 1 2

# If the evaluation was run in parallel slices, rebuild the combined
# summary from the per-category files
python scripts/rebuild_summary.py

# Headline statistics, scoring ablation and headline figures
python scripts/run_stats.py

# Make the figures
python scripts/make_plots.py

# Run the tests
python -m pytest tests/ -q
```

The ResNet18 weights (45 MB) download automatically from PyTorch on
first use. No GPU is needed. Runtime on 4 CPU threads is recorded per
category in `results/*.json` under `timings_s`.

## Honest limitations

1. **Grid image AUROC is only 0.668.** On a regular texture, normal
   patches vary enough that the maximum patch score fires on normal
   images too. Localisation still works (pixel AUROC 0.923), so the
   failure is in the image-level decision rule, not in the features. A
   percentile-based image score instead of the maximum would likely fix
   most of it. The operating point makes this concrete: grid recall at
   the threshold is only 0.140.
2. ResNet18 is weaker than the paper's WideResNet50, so the numbers are
   below the published PatchCore results (mean image AUROC 0.919 vs
   0.990 for PatchCore-10). The gap is a backbone gap, not a method
   gap, but the WideResNet50 comparison has not been run here, so that
   claim is still untested. It needs a GPU machine or a long CPU run.
3. Seed variance is measured for two categories only. Bottle is
   perfectly stable across seeds 0, 1, 2 (image AUROC 1.000, std 0.000;
   AUPRO 0.925, std 0.003). Grid image AUROC across seeds 0, 1, 2 is
   0.668, 0.565, 0.664 (mean 0.632, std 0.048), so a single-seed image
   AUROC can move by about 10 points on a re-run. Pixel AUROC and AUPRO
   are stable across seeds (std 0.005 and 0.008). No other category has
   repeat runs yet, so their numbers also carry no uncertainty estimate.
   The pipeline accepts `--seeds 0 1 2` and writes mean, standard
   deviation and range per category to `results/summary_seeds.json`;
   The measured seed scope is bottle and grid at seeds 0, 1 and 2,
   reported exactly at that scope.
4. The coreset is selected from a random 30,000 patch pool, not from all
   patches, to keep the CPU runtime acceptable. A full coreset would
   score slightly better.
5. Images are resized to 256x256. Small defects lose detail at this size,
   which mostly affects the pixel-level scores.
6. AUPRO is an approximation: the threshold list is subsampled to at
   most 200 thresholds and the PRO curve is interpolated onto a uniform
   grid. It was not checked against a reference implementation.
7. Masks are resized with bilinear interpolation and then thresholded at
   0.5, which blurs mask edges and shifts the ground truth for small
   defects. Nearest neighbour resizing would preserve the mask exactly.
8. There is no validation split separate from the test set. The threshold
   is set from held-out training images, not from test images, so no
   test-set fitting happens, but any future tuning of the scoring rule
   still needs a proper validation split.

## References

1. Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger.
   "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised
   Anomaly Detection." CVPR 2019.
   https://link.springer.com/article/10.1007/s11263-020-01400-4
2. Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger,
   Carsten Steger. "The MVTec Anomaly Detection Dataset: A Comprehensive
   Real-World Dataset for Unsupervised Anomaly Detection." IJCV 2021.
3. Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf,
   Thomas Brox, Peter Gehler. "Towards Total Recall in Industrial
   Anomaly Detection." CVPR 2022. https://arxiv.org/abs/2106.08265
4. MVTec AD dataset: https://www.mvtec.com/company/research/datasets/mvtec-ad
   (CC BY-NC-SA 4.0, research use only)
5. Dataset mirror used here: https://huggingface.co/datasets/foersben/mvtec-ad

## Citation

Cite this project with `CITATION.cff`. Cite MVTec AD and PatchCore
from the references above when using their data or method.

## Licence

Code is MIT licensed (see LICENSE). The MVTec AD dataset is released
under CC BY-NC-SA 4.0 for non-commercial research use and is not
included in this repository.

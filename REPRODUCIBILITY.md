# Reproducibility: VisAnomaly

Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia
University of Bahawalpur.

## Exact measured scope

- Dataset: MVTec AD, all 15 categories, real test split, 256 by 256
  images. Train counts, test counts and anomalous counts per category
  are in `results/headline.csv`. Total test images 1,725, with 1,258
  anomalous and 467 normal, summed from `results/summary.json`.
- Method: PatchCore-lite, frozen ImageNet pretrained ResNet18, layer2
  plus layer3 patch features, 32 by 32 patch grid, 384 dimensions,
  random candidate pool of 30,000 patches, greedy k-center coreset at
  10 percent, memory bank about 3,000 entries per category.
- Headline run: seed 0 for every category. Seed repeats at seeds 0, 1
  and 2 were measured for bottle and grid and are reported at that
  exact scope in `results/summary_seeds.json`.
- Operating threshold: 95th percentile of held-out normal training
  image scores, 20 percent holdout, fit on the other 80 percent. The
  test set never sets the threshold.
- Scoring ablation: B0 to P4 image scores derived from stored seed 0
  anomaly maps in `results/<category>_detail.npz` for all 15
  categories by `scripts/run_stats.py`. No model was rerun for the
  ablation, and the ablation is exploratory because it reads the test
  split.

## Entry points

| Step | Command | Output |
| --- | --- | --- |
| Install | `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` | environment |
| Download data | `python scripts/download_data.py` | `data/mvtec-ad`, about 5.0 GB, CC BY-NC-SA 4.0 |
| Evaluate | `python -m src.evaluate --data data/mvtec-ad` | `results/<category>.json`, detail files, `results/summary.json` |
| Seed repeats | `python -m src.evaluate --data data/mvtec-ad --categories bottle grid --seeds 0 1 2` | `results/seeds/`, `results/summary_seeds.json` |
| Headline statistics | `python scripts/run_stats.py` | `results/stats.json`, `results/headline.csv`, `results/scoring_ablation.csv`, headline figures |
| Figures | `python scripts/make_plots.py` | `figures/per_category.png`, `figures/roc_curves.png`, `figures/heatmaps.png` |
| Tests | `python -m pytest tests/ -q` | test report |

## Statistics protocol

- Per category image AUROC interval: stratified bootstrap over test
  images, 2,000 reps per category, seed 0.
- Mean metric intervals and ablation differences: bootstrap over the
  15 categories, 10,000 reps, seed 0. This interval describes spread
  across categories, not sampling error inside one category.
- Precision, recall and false positive rate intervals: Wilson 95
  percent intervals from the recorded counts.
- Published PatchCore-10 and PatchCore-25 values are external numbers
  from Roth et al., CVPR 2022, supplementary tables, stored in
  `results/patchcore_paper.json` with source and setup notes. The
  paper used WideResNet50 at 224 by 224. This project used ResNet18
  at 256 by 256 on CPU.

## Pins and hardware record

- `requirements.txt` pins torch, torchvision, scikit-learn, scipy,
  numpy, pillow, matplotlib and huggingface_hub.
- Recorded timings per category are in `results/summary.json` under
  `timings_s`. Total recorded time across categories was 5,843.8
  seconds on the run machine, including loading, feature extraction,
  fitting and scoring. Mean recorded score time was 0.101 seconds per
  test image.
- Detail files with anomaly maps are large and are excluded by
  `.gitignore` through `results/*.npz`. The committed JSON and CSV
  results rebuild every headline table and statistic except the
  scoring ablation, which needs the detail maps from an evaluation
  run.

## Licences

Code is MIT licensed, see `LICENSE`. MVTec AD is CC BY-NC-SA 4.0 for
non-commercial research use and is not included in this repository.

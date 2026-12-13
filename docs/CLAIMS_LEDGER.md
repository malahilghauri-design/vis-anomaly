# Claims Ledger: VisAnomaly

Author: Malahil Ghauri. Every claim below names its evidence file and its
status. Numbers were measured on the real MVTec AD test split. The
scoring rule ablation was measured from stored seed 0 anomaly maps on
the test split, so it is exploratory: it shows which rule would have
scored higher on this test split, and a validation split is required
before any rule replaces the original in a confirmatory run.

| Claim | Evidence | Status |
| --- | --- | --- |
| Mean image AUROC 0.919, pixel AUROC 0.969, AUPRO 0.891 over 15 categories, seed 0 | `results/summary.json`, `results/stats.json`, `results/headline.csv` | Supported |
| Category bootstrap 95 percent CI for mean image AUROC is 0.873 to 0.957 | `results/stats.json` from `scripts/run_stats.py`, 10,000 reps, seed 0 | Supported |
| Grid is the weakest category: image AUROC 0.668, bootstrap CI 0.536 to 0.790, recall 0.140 (8 of 57) at the operating threshold | `results/grid.json`, `results/stats.json` | Supported |
| Localisation stays strong where detection fails: grid pixel AUROC 0.923, AUPRO 0.744 | `results/grid.json` | Supported |
| Published PatchCore-10 (WideResNet50) mean image AUROC 0.990, pixel AUROC 0.981, AUPRO 0.935, above this ResNet18 project on detection | `results/patchcore_paper.json`, Roth et al. CVPR 2022 supplementary tables | Supported as external published comparison, different backbone and image size |
| Scoring ablation on stored maps: B0 max patch 0.919, P1 top 0.1 percent mean 0.913, P2 top 1 percent mean 0.935, P3 map 99th percentile 0.947, P4 map mean 0.897 | `results/scoring_ablation.csv`, `results/stats.json` | Supported as exploratory test split ablation |
| P3 beats B0 by 0.028 mean image AUROC, category bootstrap CI 0.013 to 0.043, better on 13 of 15 categories | `results/stats.json` | Supported as exploratory result, not a confirmatory claim |
| P1 and P4 score below B0 on mean image AUROC | `results/scoring_ablation.csv` | Supported, negative result reported |
| Seed variance measured for bottle and grid, seeds 0, 1, 2: bottle image AUROC 1.000 std 0.000, grid mean 0.632 std 0.048 | `results/summary_seeds.json` | Supported for those two categories at that exact scope |
| Pooled operating point: precision 0.951, recall 0.779, F1 0.856, false positive rate 0.109, counts TP 980, FP 51, FN 278, TN 416 | `results/stats.json` | Supported as descriptive pooled counts across category thresholds |
| Recorded CPU score time averages 0.101 seconds per test image across categories, median 0.095 | `results/summary.json` timings, `results/stats.json` | Supported for the recorded run machine |
| Worst defect types: grid broken 0.563 (n 12), tile gray_stroke 0.653 (n 16), grid glue 0.671 (n 11) | `results/stats.json`, per category `defect_types` | Supported |
| AUPRO here is an approximation with at most 200 thresholds | `src/metrics.py` | Supported limitation, stated in README |

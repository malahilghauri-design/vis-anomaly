"""Headline statistics and image scoring rule ablation for VisAnomaly.

Reads only committed result files: results/summary.json,
results/patchcore_paper.json and results/<category>_detail.npz.
The scoring ablation derives alternative image scores from the stored
anomaly maps for all 15 categories, so no model is rerun and the exact
scope is the stored seed 0 maps. Writes results/stats.json,
results/headline.csv, results/scoring_ablation.csv and two figures.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RNG_SEED = 0
N_BOOT = 10000
N_BOOT_IMAGE = 2000


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def bootstrap_mean_ci(values, rng, n_boot=N_BOOT):
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_auroc_ci(scores, labels, rng, n_boot=N_BOOT_IMAGE):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    vals = []
    for _ in range(n_boot):
        s = np.concatenate([rng.choice(pos, len(pos), replace=True),
                            rng.choice(neg, len(neg), replace=True)])
        y = np.concatenate([np.ones(len(pos), dtype=int),
                            np.zeros(len(neg), dtype=int)])
        vals.append(roc_auc_score(y, s))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def top_fraction_mean(maps, fraction):
    flat = maps.reshape(len(maps), -1)
    k = max(1, int(round(flat.shape[1] * fraction)))
    part = np.partition(flat, flat.shape[1] - k, axis=1)[:, -k:]
    return part.mean(axis=1)


def main():
    rng = np.random.default_rng(RNG_SEED)
    summary = json.loads((ROOT / "results/summary.json").read_text())
    paper = json.loads((ROOT / "results/patchcore_paper.json").read_text())
    categories = sorted(summary)

    rules = {
        "B0_max_patch": "Original image score: maximum patch score",
        "P1_top_0.1pct_map_mean": "Mean of top 0.1 percent of anomaly map pixels",
        "P2_top_1pct_map_mean": "Mean of top 1 percent of anomaly map pixels",
        "P3_map_p99": "99th percentile of anomaly map pixels",
        "P4_map_mean": "Mean of all anomaly map pixels",
    }
    per_rule = {rule: {} for rule in rules}
    per_category = {}
    defect_rows = []
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for cat in categories:
        row = summary[cat]
        detail = np.load(ROOT / "results" / f"{cat}_detail.npz")
        scores = detail["image_scores"]
        labels = detail["labels"]
        maps = detail["anomaly_maps"]
        alt = {
            "B0_max_patch": scores,
            "P1_top_0.1pct_map_mean": top_fraction_mean(maps, 0.001),
            "P2_top_1pct_map_mean": top_fraction_mean(maps, 0.01),
            "P3_map_p99": np.percentile(maps.reshape(len(maps), -1), 99, axis=1),
            "P4_map_mean": maps.reshape(len(maps), -1).mean(axis=1),
        }
        for rule, values in alt.items():
            per_rule[rule][cat] = float(roc_auc_score(labels, values))
        lo, hi = bootstrap_auroc_ci(scores, labels, rng)
        tm = row["threshold_metrics"]
        for key in pooled:
            pooled[key] += int(tm[key])
        timings = row["timings_s"]
        total_s = float(sum(timings.values()))
        score_s = float(timings.get("score_seed0_s", 0.0))
        per_category[cat] = {
            "n_train": row["n_train"], "n_test": row["n_test"],
            "n_test_anomalous": row["n_test_anomalous"],
            "n_test_normal": row["n_test"] - row["n_test_anomalous"],
            "image_auroc": row["image_auroc"],
            "image_auroc_ci95": [lo, hi],
            "pixel_auroc": row["pixel_auroc"], "aupro": row["aupro"],
            "precision": tm["precision"],
            "precision_ci95": list(wilson(tm["tp"], tm["tp"] + tm["fp"])),
            "recall": tm["recall"],
            "recall_ci95": list(wilson(tm["tp"], tm["tp"] + tm["fn"])),
            "f1": tm["f1"], "false_positive_rate": tm["false_positive_rate"],
            "fpr_ci95": list(wilson(tm["fp"], tm["fp"] + tm["tn"])),
            "tp": tm["tp"], "fp": tm["fp"], "fn": tm["fn"], "tn": tm["tn"],
            "memory_bank_size": row["memory_bank_size"],
            "timings_s": timings, "total_recorded_s": total_s,
            "score_s_per_test_image": score_s / row["n_test"],
            "paper_patchcore10_image_auroc":
                paper["image_auroc"]["PatchCore-10"][cat],
            "paper_patchcore25_image_auroc":
                paper["image_auroc"]["PatchCore-25"][cat],
        }
        for defect, vals in row["defect_types"].items():
            defect_rows.append({"category": cat, "defect_type": defect,
                                "n": vals["n"],
                                "image_auroc_vs_normal":
                                    vals["image_auroc_vs_normal"]})
        print(cat, "B0 %.3f" % per_rule["B0_max_patch"][cat],
              "P1 %.3f" % per_rule["P1_top_0.1pct_map_mean"][cat],
              "P2 %.3f" % per_rule["P2_top_1pct_map_mean"][cat])

    ablation = {}
    base = np.array([per_rule["B0_max_patch"][c] for c in categories])
    for rule, desc in rules.items():
        vals = np.array([per_rule[rule][c] for c in categories])
        diff = vals - base
        ablation[rule] = {
            "description": desc,
            "mean_image_auroc": float(vals.mean()),
            "mean_ci95_category_bootstrap":
                list(bootstrap_mean_ci(vals, rng)),
            "mean_difference_vs_B0": float(diff.mean()),
            "difference_ci95_category_bootstrap":
                list(bootstrap_mean_ci(diff, rng)),
            "categories_better_than_B0": int((diff > 1e-12).sum()),
            "categories_worse_than_B0": int((diff < -1e-12).sum()),
            "per_category": per_rule[rule],
        }

    headline = {}
    for metric in ["image_auroc", "pixel_auroc", "aupro", "f1"]:
        vals = np.array([per_category[c][metric] for c in categories])
        headline[metric] = {
            "mean": float(vals.mean()), "std_across_categories":
                float(vals.std(ddof=1)),
            "ci95_category_bootstrap": list(bootstrap_mean_ci(vals, rng)),
            "min_category": categories[int(vals.argmin())],
            "min": float(vals.min()),
            "max_category": categories[int(vals.argmax())],
            "max": float(vals.max()),
        }
    headline["paper_patchcore10"] = {
        "image_auroc_mean": paper["image_auroc"]["PatchCore-10"]["mean"],
        "pixel_auroc_mean": paper["pixel_auroc"]["PatchCore-10"]["mean"],
        "aupro_mean": paper["aupro"]["PatchCore-10"]["mean"]
        if "aupro" in paper else paper["pro"]["PatchCore-10"]["mean"],
    }
    headline["paper_patchcore25"] = {
        "image_auroc_mean": paper["image_auroc"]["PatchCore-25"]["mean"],
        "pixel_auroc_mean": paper["pixel_auroc"]["PatchCore-25"]["mean"],
        "aupro_mean": paper["aupro"]["PatchCore-25"]["mean"]
        if "aupro" in paper else paper["pro"]["PatchCore-25"]["mean"],
    }
    prec = pooled["tp"] / (pooled["tp"] + pooled["fp"])
    rec = pooled["tp"] / (pooled["tp"] + pooled["fn"])
    fpr = pooled["fp"] / (pooled["fp"] + pooled["tn"])
    headline["operating_point_pooled_descriptive"] = {
        **pooled, "precision": prec,
        "precision_ci95": list(wilson(pooled["tp"],
                                       pooled["tp"] + pooled["fp"])),
        "recall": rec,
        "recall_ci95": list(wilson(pooled["tp"], pooled["tp"] + pooled["fn"])),
        "f1": 2 * prec * rec / (prec + rec), "false_positive_rate": fpr,
        "fpr_ci95": list(wilson(pooled["fp"], pooled["fp"] + pooled["tn"])),
        "note": "Pooled across 15 categories at each category threshold. "
                "Descriptive only, categories have different prevalences.",
    }
    headline["cost_latency"] = {
        "total_recorded_s_all_categories":
            float(sum(per_category[c]["total_recorded_s"] for c in categories)),
        "mean_score_s_per_test_image":
            float(np.mean([per_category[c]["score_s_per_test_image"]
                           for c in categories])),
        "median_score_s_per_test_image":
            float(np.median([per_category[c]["score_s_per_test_image"]
                             for c in categories])),
        "note": "Recorded CPU timings from results/summary.json. Score time "
                "covers nearest neighbour scoring and map building for the "
                "test split. Feature extraction time is in timings_s.",
    }
    defect_rows.sort(key=lambda r: r["image_auroc_vs_normal"])

    stats = {
        "scope": "Seed 0, all 15 MVTec AD categories, stored result files. "
                 "Scoring ablation uses stored anomaly maps, no model rerun.",
        "bootstrap": {"seed": RNG_SEED, "category_reps": N_BOOT,
                      "image_reps_per_category": N_BOOT_IMAGE},
        "headline": headline, "per_category": per_category,
        "scoring_ablation": ablation,
        "worst_defect_types": defect_rows[:15],
        "best_defect_types": defect_rows[-10:],
    }
    (ROOT / "results/stats.json").write_text(json.dumps(stats, indent=2))

    with open(ROOT / "results/headline.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["category", "n_train", "n_test", "n_anomalous",
                         "image_auroc", "image_auroc_lo", "image_auroc_hi",
                         "pixel_auroc", "aupro", "precision", "recall", "f1",
                         "false_positive_rate", "score_s_per_test_image",
                         "paper_patchcore10_image_auroc"])
        for cat in categories:
            r = per_category[cat]
            writer.writerow([cat, r["n_train"], r["n_test"],
                             r["n_test_anomalous"], r["image_auroc"],
                             r["image_auroc_ci95"][0], r["image_auroc_ci95"][1],
                             r["pixel_auroc"], r["aupro"], r["precision"],
                             r["recall"], r["f1"], r["false_positive_rate"],
                             r["score_s_per_test_image"],
                             r["paper_patchcore10_image_auroc"]])
    with open(ROOT / "results/scoring_ablation.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rule", "description", "mean_image_auroc",
                         "mean_lo", "mean_hi", "diff_vs_B0", "diff_lo",
                         "diff_hi", "categories_better", "categories_worse"])
        for rule, vals in ablation.items():
            writer.writerow([rule, vals["description"],
                             vals["mean_image_auroc"],
                             vals["mean_ci95_category_bootstrap"][0],
                             vals["mean_ci95_category_bootstrap"][1],
                             vals["mean_difference_vs_B0"],
                             vals["difference_ci95_category_bootstrap"][0],
                             vals["difference_ci95_category_bootstrap"][1],
                             vals["categories_better_than_B0"],
                             vals["categories_worse_than_B0"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(rules)
    means = [ablation[n]["mean_image_auroc"] for n in names]
    los = [means[i] - ablation[n]["mean_ci95_category_bootstrap"][0]
           for i, n in enumerate(names)]
    his = [ablation[n]["mean_ci95_category_bootstrap"][1] - means[i]
           for i, n in enumerate(names)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(names, means, yerr=[los, his], capsize=4, color="#7a1f2b")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("mean image AUROC, 15 categories")
    ax.set_title("Image scoring rule ablation, stored seed 0 maps")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/scoring_ablation.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cats_sorted = sorted(categories,
                         key=lambda c: per_category[c]["image_auroc"])
    axes[0].barh(cats_sorted,
                 [per_category[c]["image_auroc"] for c in cats_sorted],
                 color="#7a1f2b", label="this project, ResNet18")
    axes[0].plot([per_category[c]["paper_patchcore10_image_auroc"]
                  for c in cats_sorted], cats_sorted, "ko",
                 label="PatchCore-10 paper, WideResNet50")
    axes[0].set_xlim(0.5, 1.02)
    axes[0].set_xlabel("image AUROC")
    axes[0].legend(fontsize=8)
    axes[1].barh(cats_sorted,
                 [per_category[c]["score_s_per_test_image"]
                  for c in cats_sorted], color="#44546a")
    axes[1].set_xlabel("recorded score seconds per test image, CPU")
    fig.suptitle("VisAnomaly headline comparison and scoring cost")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/headline_comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"headline": headline,
                      "ablation_means": {k: v["mean_image_auroc"]
                                         for k, v in ablation.items()}},
                     indent=2))


if __name__ == "__main__":
    main()

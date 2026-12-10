"""Run PatchCore-lite on one or more MVTec AD categories.

Usage:
    python -m src.evaluate --data data/mvtec-ad --categories bottle grid
    python -m src.evaluate --data data/mvtec-ad --categories bottle --size 256
    python -m src.evaluate --data data/mvtec-ad --seeds 0 1 2

Features are extracted once per category and reused for every seed,
so repeat runs only repeat the coreset fit and the scoring, which are
the seed-dependent parts. Seed 0 results go to results/<category>.json
and results/<category>_detail.npz, as before. Other seeds go to
results/seeds/<category>_seed<N>.json and the matching detail file.
results/summary.json always holds the seed 0 results, and with more
than one seed, results/summary_seeds.json holds the mean, standard
deviation and range of each metric across seeds.

Threshold: the operating threshold is set from normal training images
only, never from the test set. Twenty percent of the training images
are held out, a second memory bank is fit on the other eighty percent,
and the threshold is the 95th percentile of the held-out image scores.
Precision, recall, F1 and false positive rate are then measured on the
test set at that threshold.

Outputs per category in results/:
    <category>.json   image scores, labels, AUROC, pixel AUROC, AUPRO,
                      threshold metrics, per-defect breakdown, and the
                      runtime of each stage.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import CATEGORIES, MVTecCategory, check_dataset
from src.features import FeatureExtractor
from src.metrics import aupro, image_auroc, pixel_auroc, threshold_metrics
from src.patchcore import PatchCore

HOLDOUT_FRACTION = 0.20
THRESHOLD_PERCENTILE = 95


def _threshold_from_holdout(train_feats, seed, coreset):
    """Operating threshold from held-out normal training images only.

    Fits a second bank on 80 percent of the training images and scores
    the held-out 20 percent. The threshold is the 95th percentile of
    those held-out image scores, so about 5 percent of normal images
    are expected to be flagged. Returns (threshold, n_holdout).
    """
    rng = np.random.default_rng(seed)
    n = len(train_feats)
    perm = rng.permutation(n)
    n_holdout = max(1, int(round(n * HOLDOUT_FRACTION)))
    holdout_idx = perm[:n_holdout]
    fit_idx = perm[n_holdout:]
    model = PatchCore(coreset_fraction=coreset, seed=seed).fit(
        train_feats[fit_idx])
    holdout_scores = model.score_patches(
        train_feats[holdout_idx]).reshape(len(holdout_idx), -1).max(axis=1)
    threshold = float(np.percentile(holdout_scores, THRESHOLD_PERCENTILE))
    return threshold, n_holdout


def _defect_breakdown(image_scores, labels, defect_names):
    """Per-defect-type image AUROC (each type vs the normal test images).

    Returns {defect_type: {n, mean_score, image_auroc_vs_normal}}.
    """
    normal_scores = image_scores[labels == 0]
    breakdown = {}
    for name in sorted(set(defect_names)):
        if name == "good":
            continue
        idx = np.array([d == name for d in defect_names])
        defect_scores = image_scores[idx]
        auroc = None
        if len(normal_scores) > 0 and len(defect_scores) > 0:
            combined_scores = np.concatenate([normal_scores, defect_scores])
            combined_labels = np.concatenate([
                np.zeros(len(normal_scores), dtype=int),
                np.ones(len(defect_scores), dtype=int)])
            auroc = image_auroc(combined_scores, combined_labels)
        breakdown[name] = {
            "n": int(len(defect_scores)),
            "mean_score": float(defect_scores.mean()),
            "image_auroc_vs_normal": auroc,
        }
    return breakdown


def evaluate_category(root, category, extractor, size=256, coreset=0.10,
                      seeds=(0,)):
    timings = {}
    t0 = time.time()
    cat = MVTecCategory(root, category, size=size)
    train_paths = cat.train_images()
    train_images = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((size, size)))
         for p in train_paths])
    timings["load_train_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    train_feats = extractor.extract(train_images)
    timings["extract_train_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    test_images, labels, masks = cat.load_test()
    defect_names = cat.test_defect_names()
    timings["load_test_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    test_feats = extractor.extract(test_images)
    timings["extract_test_s"] = round(time.time() - t0, 1)

    results = {}
    outputs = {}
    for seed in seeds:
        t0 = time.time()
        model = PatchCore(coreset_fraction=coreset, seed=seed).fit(train_feats)
        timings[f"fit_seed{seed}_s"] = round(time.time() - t0, 1)

        t0 = time.time()
        image_scores, anomaly_maps = model.score_images(
            test_feats, image_size=size)
        timings[f"score_seed{seed}_s"] = round(time.time() - t0, 1)

        threshold, n_holdout = _threshold_from_holdout(
            train_feats, seed, coreset)
        result = {
            "category": category,
            "seed": seed,
            "n_train": len(train_paths),
            "n_test": len(labels),
            "n_test_anomalous": int(labels.sum()),
            "memory_bank_size": int(model.bank.shape[0]),
            "image_auroc": image_auroc(image_scores, labels),
            "pixel_auroc": pixel_auroc(anomaly_maps, masks),
            "aupro": aupro(anomaly_maps, masks),
            "threshold": threshold,
            "threshold_n_holdout": n_holdout,
            "threshold_metrics": threshold_metrics(
                image_scores, labels, threshold),
            "defect_types": _defect_breakdown(
                image_scores, labels, defect_names),
            "timings_s": dict(timings),
        }
        results[seed] = result
        outputs[seed] = (image_scores, labels, anomaly_maps, test_images,
                         masks, defect_names)
    return results, outputs


def _load_seed_result(out_dir, category, seed):
    """Load a previously written per-seed result file, or None."""
    if seed == 0:
        path = Path(out_dir) / f"{category}.json"
    else:
        path = Path(out_dir) / "seeds" / f"{category}_seed{seed}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _seed_summary(all_results, seeds, out_dir):
    """Mean, std, min and max of each metric across seeds, per category.

    Combines the just-computed results with any per-seed result files
    already on disk, so a run with seeds 1 and 2 still summarises
    together with the earlier seed 0 run. Only categories with at least
    two seeds available are included.
    """
    summary = {}
    for category, per_seed in all_results.items():
        combined = dict(per_seed)
        for seed in seeds:
            if seed not in combined:
                loaded = _load_seed_result(out_dir, category, seed)
                if loaded is not None:
                    combined[seed] = loaded
        # Also pick up seed 0 from disk when this run did not include it.
        if 0 not in combined:
            loaded = _load_seed_result(out_dir, category, 0)
            if loaded is not None:
                combined[0] = loaded
        available = sorted(combined)
        if len(available) < 2:
            continue
        entry = {"seeds": available}
        for metric in ["image_auroc", "pixel_auroc", "aupro"]:
            values = np.array([combined[s][metric] for s in available])
            entry[metric] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        if all("threshold_metrics" in combined[s] for s in available):
            f1_values = np.array(
                [combined[s]["threshold_metrics"]["f1"] for s in available])
            entry["f1"] = {
                "mean": float(f1_values.mean()),
                "std": float(f1_values.std()),
                "min": float(f1_values.min()),
                "max": float(f1_values.max()),
            }
        summary[category] = entry
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/mvtec-ad")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--coreset", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else [args.seed]

    print("Dataset check:")
    for cat, info in check_dataset(args.data, args.categories).items():
        print(f"  {cat}: {info}")

    extractor = FeatureExtractor(image_size=args.size)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = out_dir / "seeds"
    if len(seeds) > 1:
        seed_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for category in args.categories:
        print(f"\nEvaluating {category} (seeds {seeds}) ...")
        results, outputs = evaluate_category(
            args.data, category, extractor, size=args.size,
            coreset=args.coreset, seeds=seeds)
        all_results[category] = results
        for seed, result in results.items():
            if seed == 0:
                json_path = out_dir / f"{category}.json"
                npz_path = out_dir / f"{category}_detail.npz"
            else:
                json_path = seed_dir / f"{category}_seed{seed}.json"
                npz_path = seed_dir / f"{category}_seed{seed}_detail.npz"
            with open(json_path, "w") as f:
                json.dump(result, f, indent=2)
            scores, labels, maps, images, masks, names = outputs[seed]
            np.savez(npz_path, image_scores=scores, labels=labels,
                     anomaly_maps=maps, images=images, masks=masks,
                     defect_names=np.array(names))
            print(f"  seed {seed}: image AUROC {result['image_auroc']:.3f} | "
                  f"pixel AUROC {result['pixel_auroc']:.3f} | "
                  f"AUPRO {result['aupro']:.3f} | "
                  f"F1 {result['threshold_metrics']['f1']:.3f}")
    if 0 in seeds:
        seed0 = {c: r[0] for c, r in all_results.items()}
        with open(out_dir / "summary.json", "w") as f:
            json.dump(seed0, f, indent=2)
        print("\nMean image AUROC (seed 0):",
              round(float(np.mean(
                  [r['image_auroc'] for r in seed0.values()])), 3))
        print("Mean AUPRO (seed 0):",
              round(float(np.mean([r['aupro'] for r in seed0.values()])), 3))
    if len(seeds) > 1 or (out_dir / "summary_seeds.json").exists():
        seed_summary = _seed_summary(all_results, seeds, out_dir)
        if seed_summary:
            # Keep entries for categories this run did not cover, so a
            # later slice run does not wipe earlier seed summaries.
            existing_path = out_dir / "summary_seeds.json"
            if existing_path.exists():
                with open(existing_path) as f:
                    existing = json.load(f)
                for category, entry in existing.items():
                    seed_summary.setdefault(category, entry)
            with open(existing_path, "w") as f:
                json.dump(seed_summary, f, indent=2)
            print("Mean image AUROC (across seeds):",
                  round(float(np.mean(
                      [v['image_auroc']['mean']
                       for v in seed_summary.values()])), 3))
            print("Mean AUPRO (across seeds):",
                  round(float(np.mean(
                      [v['aupro']['mean'] for v in seed_summary.values()])), 3))


if __name__ == "__main__":
    main()

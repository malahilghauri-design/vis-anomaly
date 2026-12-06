"""Run PatchCore-lite on one or more MVTec AD categories.

Usage:
    python -m src.evaluate --data data/mvtec-ad --categories bottle grid
    python -m src.evaluate --data data/mvtec-ad --categories bottle --size 256

Outputs per category in results/:
    <category>.json   image scores, labels, AUROC, pixel AUROC, AUPRO,
                      and the runtime of each stage.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import CATEGORIES, MVTecCategory, check_dataset
from src.features import FeatureExtractor
from src.metrics import aupro, image_auroc, pixel_auroc
from src.patchcore import PatchCore


def evaluate_category(root, category, extractor, size=256, coreset=0.10):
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
    model = PatchCore(coreset_fraction=coreset).fit(train_feats)
    timings["fit_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    test_images, labels, masks = cat.load_test()
    timings["load_test_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    test_feats = extractor.extract(test_images)
    image_scores, anomaly_maps = model.score_images(test_feats, image_size=size)
    timings["extract_and_score_test_s"] = round(time.time() - t0, 1)

    result = {
        "category": category,
        "n_train": len(train_paths),
        "n_test": len(labels),
        "n_test_anomalous": int(labels.sum()),
        "memory_bank_size": int(model.bank.shape[0]),
        "image_auroc": image_auroc(image_scores, labels),
        "pixel_auroc": pixel_auroc(anomaly_maps, masks),
        "aupro": aupro(anomaly_maps, masks),
        "timings_s": timings,
    }
    return result, image_scores, labels, anomaly_maps, test_images, masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/mvtec-ad")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--coreset", type=float, default=0.10)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    print("Dataset check:")
    for cat, info in check_dataset(args.data, args.categories).items():
        print(f"  {cat}: {info}")

    extractor = FeatureExtractor(image_size=args.size)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for category in args.categories:
        print(f"\nEvaluating {category} ...")
        result, scores, labels, maps, images, masks = evaluate_category(
            args.data, category, extractor, size=args.size,
            coreset=args.coreset)
        all_results[category] = result
        with open(out_dir / f"{category}.json", "w") as f:
            json.dump(result, f, indent=2)
        np.savez(out_dir / f"{category}_detail.npz",
                 image_scores=scores, labels=labels,
                 anomaly_maps=maps, images=images, masks=masks)
        print(f"  image AUROC {result['image_auroc']:.3f} | "
              f"pixel AUROC {result['pixel_auroc']:.3f} | "
              f"AUPRO {result['aupro']:.3f}")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nMean image AUROC:",
          round(float(np.mean([r['image_auroc'] for r in all_results.values()])), 3))
    print("Mean AUPRO:",
          round(float(np.mean([r['aupro'] for r in all_results.values()])), 3))


if __name__ == "__main__":
    main()

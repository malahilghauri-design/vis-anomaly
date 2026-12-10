"""Rebuild results/summary.json from the per-category result files.

The evaluation can be run in parallel slices (for example one process
per group of categories) and each slice writes its own summary.json
with only its categories. This script merges every
results/<category>.json (seed 0) into one summary.json and prints the
means. Run it after all slices finish.

Usage:
    python scripts/rebuild_summary.py
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    summary = {}
    for path in sorted(RESULTS.glob("*.json")):
        if path.name in ("summary.json", "summary_seeds.json",
                         "patchcore_paper.json"):
            continue
        with open(path) as f:
            result = json.load(f)
        if result.get("seed", 0) != 0:
            continue
        summary[result["category"]] = result
    with open(RESULTS / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{len(summary)} categories in summary.json")
    for metric in ["image_auroc", "pixel_auroc", "aupro"]:
        mean = float(np.mean([r[metric] for r in summary.values()]))
        print(f"Mean {metric}: {mean:.3f}")
    f1s = [r["threshold_metrics"]["f1"] for r in summary.values()
           if "threshold_metrics" in r]
    if f1s:
        print(f"Mean F1: {float(np.mean(f1s)):.3f}")


if __name__ == "__main__":
    main()

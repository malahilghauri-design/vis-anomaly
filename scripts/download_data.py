"""Download the MVTec AD categories used by this project.

The official MVTec download page now requires a form, so this script
fetches the same files from the public Hugging Face mirror
(foersben/mvtec-ad), which hosts the original per-category folders under
the same CC BY-NC-SA 4.0 licence. All fifteen categories are
downloaded by default (about 1.9 GB); pass --categories to fetch a
subset.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --categories bottle grid
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download

from src.data import CATEGORIES  # all fifteen MVTec AD categories

REPO_ID = "foersben/mvtec-ad"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/mvtec-ad")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    args = parser.parse_args()
    patterns = []
    for category in args.categories:
        patterns.append(f"{category}/*")
    path = snapshot_download(
        repo_id=REPO_ID, repo_type="dataset",
        local_dir=args.out, allow_patterns=patterns, max_workers=8)
    print("Downloaded to:", path)
    for category in args.categories:
        files = list(Path(path, category).rglob("*.png"))
        print(f"  {category}: {len(files)} images")


if __name__ == "__main__":
    main()

"""Download the MVTec AD categories used by this project.

The official MVTec download page now requires a form, so this script
fetches the same files from the public Hugging Face mirror
(foersben/mvtec-ad), which hosts the original per-category folders under
the same CC BY-NC-SA 4.0 licence. Only the four categories used here are
downloaded.

Usage:
    python scripts/download_data.py
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

CATEGORIES = ["bottle", "grid", "metal_nut", "zipper"]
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

"""
Reconstruct the local probe-data layout expected by run_inference.py /
run_evaluation.py from the VisualSwap dataset on the HuggingFace Hub.

For every subset it writes:
    modified_data_<SUBSET>/
        modified_dataset.jsonl
        images/<pid>.png

Usage:
    python download_data.py                       # all subsets
    python download_data.py --only MathVista_MINI
    python download_data.py --repo <org>/VisualSwap
"""

import argparse
import json
import os

from datasets import load_dataset

# HuggingFace dataset repo holding the four VisualSwap subsets.
DEFAULT_REPO = "ChufanSHI/VisualSwap"

# subset -> column holding the per-sample id (used as the image filename)
SUBSETS = {
    "MathVista_MINI": "pid",
    "MathVerse_MINI": "sample_index",
    "MathVision": "id",
    "MMMU_Pro_10c_COT": "index",
}

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--only", nargs="+", choices=list(SUBSETS))
    args = ap.parse_args()

    for subset, id_key in SUBSETS.items():
        if args.only and subset not in args.only:
            continue
        print(f"\n=== {subset} ===")
        ds = load_dataset(args.repo, subset, split="test")

        out_dir = os.path.join(BASE, f"modified_data_{subset}")
        img_dir = os.path.join(out_dir, "images")
        os.makedirs(img_dir, exist_ok=True)

        jsonl_path = os.path.join(out_dir, "modified_dataset.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for row in ds:
                row = dict(row)
                pid = row[id_key]
                img = row.pop("image")  # PIL Image
                rel_path = f"modified_data_{subset}/images/{pid}.png"
                img.save(os.path.join(BASE, rel_path))
                row["image"] = rel_path
                # restore JSON-stringified dict fields (metadata, options, ...)
                for k, v in list(row.items()):
                    if isinstance(v, str) and v[:1] in "{[":
                        try:
                            row[k] = json.loads(v)
                        except (ValueError, TypeError):
                            pass
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"  {len(ds)} samples -> {jsonl_path}")


if __name__ == "__main__":
    main()

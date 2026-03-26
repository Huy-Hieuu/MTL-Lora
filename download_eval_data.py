"""Download evaluation datasets for 8 commonsense reasoning benchmarks from DoRA repo."""

import json
import os
import urllib.request

DATASETS = [
    "boolq", "piqa", "social_i_qa", "hellaswag",
    "winogrande", "ARC-Challenge", "ARC-Easy", "openbookqa",
]

BASE_URL = "https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/main/dataset"


def download_dataset(name, output_dir="dataset"):
    dest_dir = os.path.join(output_dir, name)
    dest_file = os.path.join(dest_dir, "test.json")

    if os.path.exists(dest_file):
        print(f"  [skip] {name}/test.json already exists")
        return True

    os.makedirs(dest_dir, exist_ok=True)
    url = f"{BASE_URL}/{name}/test.json"
    print(f"  Downloading {name} from {url} ...")

    try:
        urllib.request.urlretrieve(url, dest_file)
        data = json.load(open(dest_file))
        print(f"  [ok] {name}: {len(data)} samples")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def main():
    print("Downloading eval datasets...")
    success = 0
    for name in DATASETS:
        if download_dataset(name):
            success += 1

    print(f"\nDone: {success}/{len(DATASETS)} datasets downloaded.")
    if success < len(DATASETS):
        print("WARNING: Some datasets failed to download. Check errors above.")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())

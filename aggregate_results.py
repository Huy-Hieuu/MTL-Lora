"""Aggregate evaluation results into a markdown comparison table."""

import json
import os

ADAPTERS = {
    "mlora": "MTL-LoRA",
    "LoRA": "LoRA",
}

DATASETS = [
    ("boolq", "BoolQ"),
    ("piqa", "PIQA"),
    ("social_i_qa", "SIQA"),
    ("hellaswag", "HellaSwag"),
    ("winogrande", "WinoGrande"),
    ("ARC-Challenge", "ARC-C"),
    ("ARC-Easy", "ARC-E"),
    ("openbookqa", "OBQA"),
]

EXPERIMENT_DIR = "experiment"
OUTPUT_FILE = "results/comparison.md"


def compute_accuracy(json_path):
    """Compute accuracy from experiment output JSON."""
    if not os.path.exists(json_path):
        return None
    with open(json_path) as f:
        data = json.load(f)
    if not data:
        return None
    correct = sum(1 for item in data if item.get("flag", False))
    return round(100.0 * correct / len(data), 1)


def main():
    os.makedirs("results", exist_ok=True)

    results = {}
    for adapter_key, adapter_name in ADAPTERS.items():
        results[adapter_key] = {}
        for ds_key, ds_label in DATASETS:
            json_path = os.path.join(EXPERIMENT_DIR, f"TinyLlama-1.1B-{adapter_key}-{ds_key}.json")
            acc = compute_accuracy(json_path)
            results[adapter_key][ds_key] = acc

    # Build markdown
    header_cols = [ds_label for _, ds_label in DATASETS]
    header = "| Adapter  | " + " | ".join(header_cols) + " | Avg  |"
    separator = "|----------|" + "|".join(["------" for _ in DATASETS]) + "|------|"

    rows = []
    for adapter_key, adapter_name in ADAPTERS.items():
        accs = []
        cells = []
        for ds_key, _ in DATASETS:
            acc = results[adapter_key][ds_key]
            if acc is not None:
                cells.append(f"{acc:5.1f}")
                accs.append(acc)
            else:
                cells.append("  N/A")
        avg = round(sum(accs) / len(accs), 1) if accs else 0.0
        row = f"| {adapter_name:<8} | " + " | ".join(cells) + f" | {avg:4.1f} |"
        rows.append(row)

    md = f"""# MTL-LoRA vs LoRA — Commonsense Reasoning Results

{header}
{separator}
{chr(10).join(rows)}

## Setup
- **Model**: TinyLlama-1.1B
- **Rank**: 8, **Alpha**: 16
- **Target modules**: Q, K, V, O projections
- **Training**: 3 epochs, batch_size=8, DeepSpeed ZeRO-2
- **MTL-LoRA params**: lambda_num=8, num_B=3, temperature=0.1
"""

    with open(OUTPUT_FILE, "w") as f:
        f.write(md)

    print(md)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

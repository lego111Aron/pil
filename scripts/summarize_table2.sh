#!/usr/bin/env bash
set -e

# Conda környezet aktiválása
source /shared/anaconda/anaconda/bin/activate
conda activate pil_env

# Lépés a script könyvtárába
cd "$(dirname "$0")"

python3 - << 'EOF'
import re
import numpy as np

paper = {
    "none": (83.93, 14.70),
    "basic": (91.45, 12.87),
    "rotation": (92.05, 18.15),
    "perspective": (93.38, 19.30),
    "grayscale": (88.84, 17.01),
    "channelshuffle": (91.99, 10.88),
    "cutout": (92.71, 14.62),
    "cutmix": (93.49, 10.79),
    "mixup": (93.87, 11.05),
}

def last_acc(path):
    with open(path, "r") as f:
        txt = f.read()
    m = re.findall(r"Test Accuracy\s+([0-9.]+)", txt)
    return float(m[-1]) if m else None

lines = [
    "| Augmentation | Paper Clean | Ours Clean | Paper PIL | Ours PIL (mean ± std) | Gap |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |"
]

for aug, (p_clean, p_pil) in paper.items():
    c_acc = last_acc(f"results/clean_{aug}_seed0.txt")
    p_accs = [last_acc(f"results/eval_{aug}_seed{s}.txt") for s in (0, 1, 2)]
    mean, std = np.mean(p_accs), np.std(p_accs)
    lines.append(
        f"| {aug} | {p_clean:.2f}% | {c_acc:.2f}% | {p_pil:.2f}% | {mean:.2f}% ± {std:.2f}% | {mean - p_pil:+.2f}% |"
    )

out = "\n".join(lines)
print("\n" + out + "\n")

with open("results/table2_summary.md", "w") as f:
    f.write(out + "\n")

print("Mentve ide: results/table2_summary.md")
EOF

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
import numpy as np

# Reference values from Table 2 of the paper (CIFAR-10, ResNet-18):
# augmentation -> (Clean %, PIL (ours) %)
PAPER_TABLE2 = {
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

AUGMENTATION_DISPLAY_NAMES = {
    "none": "None",
    "basic": "Basic",
    "rotation": "Rotation",
    "perspective": "Persp",
    "grayscale": "GrayScale",
    "channelshuffle": "ChShuf",
    "cutout": "Cutout",
    "cutmix": "CutMix",
    "mixup": "MixUp",
}


def run_command(cmd, log_file):
    """Runs a command, streams stdout to the console, and writes it to a log file."""
    print(f"\n[RUNNING] {' '.join(cmd)}")
    start_time = time.perf_counter()
    output_lines = []

    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as f:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        for line in process.stdout:
            sys.stdout.write(line)
            f.write(line)
            output_lines.append(line)
        process.wait()

    elapsed = time.perf_counter() - start_time
    if process.returncode != 0:
        raise RuntimeError(f"Command failed (exit code {process.returncode}). Log: {log_file}")

    return "".join(output_lines), elapsed


def generate_pil_dataset(dataset, seed, save_dir, eps=0.0314, alpha=0.00314, lmd=0.9):
    """Step 1: Generate a PIL-protected dataset using the bias-free linear surrogate."""
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"unlearnable_{dataset}_seed{seed}.pt")

    if os.path.exists(out_path):
        print(f"\n[SKIP] Existing PIL dataset found: {out_path}")
        return out_path, 0.0

    cmd = [
        sys.executable, "main.py",
        "--dataset", dataset,
        "--pretrain_iter", "30",
        "--lr_train", "0.003",
        "--attack_iter", "30",
        "--eps", str(eps),
        "--alpha", str(alpha),
        "--lmd", str(lmd),
        "--test_iter", "0",
        "--save_path", save_dir,
        "--seed", str(seed),
    ]
    log_file = os.path.join("logs", f"gen_{dataset}_seed{seed}.log")
    _, gen_time = run_command(cmd, log_file)

    default_saved = os.path.join(save_dir, f"unlearnable_{dataset}.pt")
    if os.path.exists(default_saved):
        os.replace(default_saved, out_path)

    return out_path, gen_time


def evaluate_model(dataset, model, augmentation, epochs, seed, unlearnable_path=None):
    """Step 2: Train a model on clean or PIL data under a given augmentation and read its accuracy."""
    mode = "pil" if unlearnable_path else "clean"
    log_file = os.path.join("logs", f"eval_{dataset}_{model}_{augmentation}_{mode}_seed{seed}.log")
    result_file = os.path.join("logs", f"eval_{dataset}_{model}_{augmentation}_{mode}_seed{seed}.json")

    cmd = [
        sys.executable, "evaluate.py",
        "--dataset", dataset,
        "--model", model,
        "--augmentation", augmentation,
        "--lr", "0.1",
        "--iter", str(epochs),
        "--seed", str(seed),
        "--result_file", result_file,
    ]
    cmd.extend(["--unlearnable_path", unlearnable_path] if unlearnable_path else ["--clean"])

    _, train_time = run_command(cmd, log_file)

    with open(result_file, "r", encoding="utf-8") as f:
        acc = json.load(f)["acc"] * 100.0

    return acc, train_time


def save_reports(results, gen_times, dataset, model, tolerance, csv_path, md_path):
    """Step 3: Compute PIL mean ± std across augmentations, compare against Table 2, and save reports."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Augmentation", "Paper_Label",
            "Paper_Clean", "Ours_Clean", "Clean_Gap",
            "Paper_PIL", "Ours_PIL_Mean", "Ours_PIL_Std",
            "PIL_Gap", "Criterion_Met", "Avg_Train_Sec"
        ])

        md_lines = [
            f"### Table 2 Reproduction Results — {dataset.upper()} / {model} (Tolerance: ±{tolerance:.1f}%)\n",
            "| Augmentation | Paper Clean | Ours Clean | Paper PIL | Ours PIL | PIL Gap | Criterion Met? |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for aug, data in results.items():
            label = AUGMENTATION_DISPLAY_NAMES.get(aug, aug)
            clean_acc = data["clean"]
            pil_mean = float(np.mean(data["pil"]))
            pil_std = float(np.std(data["pil"]))
            avg_time = float(np.mean(data["time"]))

            paper_clean, paper_pil = PAPER_TABLE2.get(aug, (None, None))
            clean_gap = (clean_acc - paper_clean) if (paper_clean is not None and clean_acc is not None) else 0.0
            pil_gap = (pil_mean - paper_pil) if paper_pil is not None else 0.0
            met = "YES" if (paper_pil is not None and abs(pil_gap) <= tolerance) else "NO"

            writer.writerow([
                aug, label,
                paper_clean, f"{clean_acc:.2f}" if clean_acc is not None else "N/A", f"{clean_gap:+.2f}",
                paper_pil, f"{pil_mean:.2f}", f"{pil_std:.2f}",
                f"{pil_gap:+.2f}", met, f"{avg_time:.1f}"
            ])

            clean_str = f"{clean_acc:.2f}%" if clean_acc is not None else "N/A"
            paper_clean_str = f"{paper_clean:.2f}%" if paper_clean is not None else "N/A"
            paper_pil_str = f"{paper_pil:.2f}%" if paper_pil is not None else "N/A"

            md_lines.append(
                f"| {label} (`{aug}`) | {paper_clean_str} | {clean_str} | "
                f"{paper_pil_str} | **{pil_mean:.2f} ± {pil_std:.2f}%** | {pil_gap:+.2f}% | {met} |"
            )

        # Horizontal Table 2 layout matching the paper's presentation
        md_lines.append("\n#### Paper-Style Horizontal Comparison (Clean Test Accuracy %)\n")
        augs_list = list(results.keys())
        header = "| Method | " + " | ".join(AUGMENTATION_DISPLAY_NAMES.get(a, a) for a in augs_list) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in augs_list) + " |"
        row_paper_clean = "| Clean (Paper) | " + " | ".join(f"{PAPER_TABLE2[a][0]:.2f}" for a in augs_list) + " |"
        row_ours_clean = "| Clean (Ours) | " + " | ".join(
            f"{results[a]['clean']:.2f}" if results[a]["clean"] is not None else "N/A" for a in augs_list
        ) + " |"
        row_paper_pil = "| PIL (Paper) | " + " | ".join(f"{PAPER_TABLE2[a][1]:.2f}" for a in augs_list) + " |"
        row_ours_pil = "| PIL (Ours) | " + " | ".join(f"**{np.mean(results[a]['pil']):.2f}**" for a in augs_list) + " |"
        md_lines.extend([header, sep, row_paper_clean, row_ours_clean, row_paper_pil, row_ours_pil])

        valid_gen_times = [t for t in gen_times if t > 0]
        if valid_gen_times:
            md_lines.append(f"\n#### PIL Perturbation Generation Time (Average)\n- **{dataset.upper()}**: {np.mean(valid_gen_times):.2f} s")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[DONE] Results saved to:\n  - CSV: {csv_path}\n  - Markdown: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="PIL Paper Table 2 (Data Augmentations) Reproduction Runner")
    parser.add_argument("--dataset", type=str, default="cifar10",
                        help="Dataset used in Table 2 (default: cifar10)")
    parser.add_argument("--model", type=str, default="resnet18",
                        help="Victim architecture used in Table 2 (default: resnet18)")
    parser.add_argument(
        "--augmentations", nargs="+",
        default=[
            "none", "basic", "rotation", "perspective",
            "grayscale", "channelshuffle", "cutout", "cutmix", "mixup"
        ],
        help="List of augmentations from Table 2 to evaluate"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=3.0,
                        help="Accepted tolerance in percentage points")
    parser.add_argument("--save_dir", type=str, default="./data/ue")
    parser.add_argument("--skip_clean", action="store_true",
                        help="Skip training clean baselines (only run PIL evaluation)")
    args = parser.parse_args()

    results = {aug: {"clean": None, "pil": [], "time": []} for aug in args.augmentations}
    gen_times = []
    clean_seed = args.seeds[0]

    # 1. Train clean baseline once (1 seed) per augmentation strategy
    if not args.skip_clean:
        for aug in args.augmentations:
            clean_acc, t_clean = evaluate_model(
                args.dataset, args.model, aug, args.epochs, clean_seed, unlearnable_path=None
            )
            results[aug]["clean"] = clean_acc
            results[aug]["time"].append(t_clean)

    # 2. Generate PIL datasets (or reuse existing ones from table1.py) and evaluate across all seeds
    for seed in args.seeds:
        ue_path, g_time = generate_pil_dataset(args.dataset, seed, args.save_dir)
        gen_times.append(g_time)

        for aug in args.augmentations:
            pil_acc, t_pil = evaluate_model(
                args.dataset, args.model, aug, args.epochs, seed, unlearnable_path=ue_path
            )
            results[aug]["pil"].append(pil_acc)
            results[aug]["time"].append(t_pil)

    save_reports(
        results,
        gen_times,
        dataset=args.dataset,
        model=args.model,
        tolerance=args.tolerance,
        csv_path="results/table2_results.csv",
        md_path="results/table2_summary.md",
    )


if __name__ == "__main__":
    main()
import argparse
import csv
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
import numpy as np
import json

# Reference values from Table 1 of the paper: (Clean Dc %, PIL Du %)
PAPER_TABLE1 = {
    "svhn": {
        "resnet18": (95.64, 15.94),
        "resnet50": (95.30, 18.19),
        "vgg19": (95.22, 9.12),
        "densenet121": (95.88, 11.57),
        "mobilenetv2": (95.95, 28.48),
    },
    "cifar10": {
        "resnet18": (92.11, 12.77),
        "resnet50": (89.54, 20.32),
        "vgg19": (90.61, 15.22),
        "densenet121": (93.51, 17.70),
        "mobilenetv2": (91.94, 14.05),
    },
    "cifar100": {
        "resnet18": (72.70, 2.11),
        "resnet50": (65.90, 1.18),
        "vgg19": (64.57, 1.40),
        "densenet121": (75.22, 1.23),
        "mobilenetv2": (70.66, 0.99),
    },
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
    """Step 2: Train a model on clean (Dc) or PIL (Du) data and read its JSON accuracy."""
    mode = "pil" if unlearnable_path else "clean"
    log_file = os.path.join("logs", f"eval_{dataset}_{model}_{mode}_seed{seed}.log")
    result_file = os.path.join("logs", f"eval_{dataset}_{model}_{mode}_seed{seed}.json")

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
        acc = json.load(f)["acc"]

    return acc, train_time


def save_reports(results, gen_times, tolerance, csv_path, md_path):
    """Step 3: Compute PIL mean ± std, compare against paper values, and save CSV & Markdown."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset", "Model",
            "Paper_Clean", "Ours_Clean",
            "Paper_PIL", "Ours_PIL_Mean", "Ours_PIL_Std",
            "PIL_Gap", "Criterion_Met", "Avg_Train_Sec"
        ])

        md_lines = [
            f"### Table 1 Reproduction Results (Tolerance: ±{tolerance:.1f}%)\n",
            "| Dataset | Model | Paper Clean ($D_c$) | Ours Clean ($D_c$) | Paper PIL ($D_u$) | Ours PIL ($D_u$) | PIL Gap | Criterion Met? |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for (dataset, model), data in results.items():
            clean_acc = data["clean"]
            pil_mean = np.mean(data["pil"])
            pil_std = np.std(data["pil"])
            avg_time = np.mean(data["time"])

            paper_clean, paper_pil = PAPER_TABLE1.get(dataset, {}).get(model, (None, None))
            gap = (pil_mean - paper_pil) if paper_pil is not None else 0.0
            met = "YES" if (paper_pil is not None and abs(gap) <= tolerance) else "NO"

            writer.writerow([
                dataset, model,
                paper_clean, f"{clean_acc:.2f}",
                paper_pil, f"{pil_mean:.2f}", f"{pil_std:.2f}",
                f"{gap:+.2f}", met, f"{avg_time:.1f}"
            ])

            md_lines.append(
                f"| {dataset.upper()} | {model} | {paper_clean:.2f}% | {clean_acc:.2f}% | "
                f"{paper_pil:.2f}% | **{pil_mean:.2f} ± {pil_std:.2f}%** | {gap:+.2f}% | {met} |"
            )

        md_lines.append("\n#### PIL Perturbation Generation Times (Average)")
        for ds, times in gen_times.items():
            md_lines.append(f"- **{ds.upper()}**: {np.mean(times):.2f} s")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[DONE] Results saved to:\n  - CSV: {csv_path}\n  - Markdown: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="PIL Paper Table 1 Reproduction Runner")
    parser.add_argument("--datasets", nargs="+", default=["svhn", "cifar10", "cifar100"])
    parser.add_argument(
        "--models", nargs="+",
        default=["resnet18", "resnet50", "vgg19", "densenet121", "mobilenetv2"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--augmentation", type=str, default="basic", choices=["none", "basic"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=3.0,
                        help="Accepted tolerance in percentage points")
    parser.add_argument("--save_dir", type=str, default="./data/ue")
    args = parser.parse_args()

    results = defaultdict(lambda: {"clean": None, "pil": [], "time": []})
    gen_times = defaultdict(list)
    clean_seed = args.seeds[0]

    for dataset in args.datasets:
        # 1. Train clean baseline once (1 seed) per model
        for model in args.models:
            clean_acc, t_clean = evaluate_model(
                dataset, model, args.augmentation, args.epochs, clean_seed, unlearnable_path=None
            )
            results[(dataset, model)]["clean"] = clean_acc
            results[(dataset, model)]["time"].append(t_clean)

        # 2. Generate PIL datasets and train across all 3 seeds
        for seed in args.seeds:
            ue_path, g_time = generate_pil_dataset(dataset, seed, args.save_dir)
            gen_times[dataset].append(g_time)

            for model in args.models:
                pil_acc, t_pil = evaluate_model(
                    dataset, model, args.augmentation, args.epochs, seed, unlearnable_path=ue_path
                )
                results[(dataset, model)]["pil"].append(pil_acc)
                results[(dataset, model)]["time"].append(t_pil)

    save_reports(
        results,
        gen_times,
        tolerance=args.tolerance,
        csv_path="results/table1_results.csv",
        md_path="results/table1_summary.md",
    )


if __name__ == "__main__":
    main()
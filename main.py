import argparse
import json
import math
import random
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from attacks import PILAdversary
from dataset_loader import load_dataset_pair
from experiment_reporting import (
    tee_output,
    write_dataset_report,
    write_json,
    write_run_report,
)
from models import (
    ConvNeXtTiny,
    DenseNet121,
    LinearModel,
    MobileNetV2,
    ResNet18,
    ResNet50,
    VGG19,
)
from tools import TransformedDataset, get_free_gpu, load_set
from trainer import train_model


MODEL_MAP = {
    "resnet18": ResNet18,
    "resnet50": ResNet50,
    "vgg19": VGG19,
    "densenet121": DenseNet121,
    "mobilenetv2": MobileNetV2,
    "convnext_tiny": ConvNeXtTiny,
}


def _set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dataset_slug(name):
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-").lower()
    if not slug:
        raise ValueError(f"Dataset name {name!r} cannot be used as an output directory.")
    return slug


def _resolve_dataset_kwargs(dataset_names, raw_options):
    if not raw_options:
        return {name.lower(): {} for name in dataset_names}

    selected_names = {name.lower() for name in dataset_names}
    is_dataset_mapping = all(
        isinstance(options, dict) for options in raw_options.values()
    )
    matching_keys = {
        name.lower() for name in raw_options if name.lower() in selected_names
    }

    if is_dataset_mapping and matching_keys:
        unknown_names = {
            name for name in raw_options if name.lower() not in selected_names
        }
        if unknown_names:
            raise ValueError(
                "Dataset options were supplied for datasets not selected: "
                + ", ".join(sorted(unknown_names))
            )
        normalized_options = {
            name.lower(): options for name, options in raw_options.items()
        }
        return {
            name.lower(): normalized_options.get(name.lower(), {})
            for name in dataset_names
        }

    if len(dataset_names) == 1:
        return {dataset_names[0].lower(): raw_options}

    raise ValueError(
        "With multiple datasets, --dataset_kwargs must map dataset names to "
        "their constructor options, for example "
        '\'{"EMNIST":{"split":"balanced"}}\'.'
    )


def _phase_callback(metrics, phase):
    def record(epoch_metrics):
        metrics.append({"phase": phase, **epoch_metrics})

    return record


def _resolve_linear_pretraining_grad_clip(image_shape, configured_clip):
    if configured_clip is not None:
        return configured_clip
    if math.prod(image_shape) > LinearModel.reference_input_dim:
        return 1.0
    return None


def _run_dataset(args, dataset_name, dataset_kwargs, output_dir, metrics, config):
    started = time.perf_counter()
    device = get_free_gpu()
    print(f"Dataset: {dataset_name}")
    print(f"Device: {device}")

    data_started = time.perf_counter()
    transform_train = transforms.Compose(
        [transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    )
    transform_test = transforms.ToTensor()
    train_set, test_set, num_classes = load_dataset_pair(
        name=dataset_name,
        data_root=args.data_root,
        train_transform=transform_test,
        test_transform=transform_test,
        download=args.download,
        dataset_kwargs=dataset_kwargs,
        image_size=args.image_size,
        test_ratio=args.test_ratio,
        split_seed=args.split_seed,
        num_classes=args.num_classes,
    )
    clean_train_set = TransformedDataset(
        train_set, transforms.RandomHorizontalFlip()
    )
    image_shape = list(train_set[0][0].shape)
    data_load_seconds = time.perf_counter() - data_started
    print(
        f"Loaded {len(train_set)} train / {len(test_set)} test samples, "
        f"{num_classes} classes, image shape {image_shape}."
    )
    linear_pretraining_grad_clip = _resolve_linear_pretraining_grad_clip(
        image_shape, args.gc_train
    )
    config["linear_pretraining_grad_clip"] = linear_pretraining_grad_clip
    if linear_pretraining_grad_clip is not None:
        print(
            "Linear pretraining gradient clipping: "
            f"max norm {linear_pretraining_grad_clip}."
        )

    linear_train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    attack_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    clean_train_loader = DataLoader(
        clean_train_set,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=args.num_workers,
    )

    _set_seed(args.seed)
    linear_model = LinearModel(num_classes=num_classes)
    print("Pretraining the linear classifier...")
    pretraining_accuracy = train_model(
        model=linear_model,
        train_loader=linear_train_loader,
        test_loader=test_loader,
        num_epochs=args.pretrain_iter,
        learning_rate=args.lr_train,
        grad_clip=linear_pretraining_grad_clip,
        weight_decay=0,
        device=device,
        epoch_callback=_phase_callback(metrics, "linear_pretraining"),
    )

    artifact_dir = Path(args.save_path) if args.save_path else Path(output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"unlearnable_{_dataset_slug(dataset_name)}.pt"
    print("Generating the PIL attack...")
    attack_started = time.perf_counter()
    adversary = PILAdversary(
        model=linear_model,
        epsilon=args.eps,
        alpha=args.alpha,
        steps=args.attack_iter,
        lmd=args.lmd,
        num_classes=num_classes,
        device=device,
    )
    adversary.generate(attack_loader, save_path=str(artifact_path))
    attack_generation_seconds = time.perf_counter() - attack_started

    unlearnable_set = load_set(
        path=str(artifact_path),
        transform=transform_train,
    )
    unlearnable_loader = DataLoader(
        unlearnable_set,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=args.num_workers,
    )

    clean_accuracy = None
    if args.show_clean_test:
        _set_seed(args.seed + 1)
        clean_model = MODEL_MAP[args.attacked_model](num_classes=num_classes)
        print(f"Training {args.attacked_model} on clean data...")
        clean_accuracy = train_model(
            model=clean_model,
            train_loader=clean_train_loader,
            test_loader=test_loader,
            num_epochs=args.test_iter,
            learning_rate=args.lr_test,
            grad_clip=args.gc_test,
            device=device,
            epoch_callback=_phase_callback(metrics, "clean_training"),
        )

    _set_seed(args.seed + 1)
    target_model = MODEL_MAP[args.attacked_model](num_classes=num_classes)
    print(f"Training {args.attacked_model} on unlearnable data...")
    unlearnable_accuracy = train_model(
        model=target_model,
        train_loader=unlearnable_loader,
        test_loader=test_loader,
        num_epochs=args.test_iter,
        learning_rate=args.lr_test,
        grad_clip=args.gc_test,
        device=device,
        epoch_callback=_phase_callback(metrics, "unlearnable_training"),
    )

    accuracy_drop = (
        100 * (clean_accuracy - unlearnable_accuracy)
        if clean_accuracy is not None
        else None
    )
    if accuracy_drop is not None:
        print(f"Accuracy drop: {accuracy_drop:.2f} percentage points")
    total_seconds = time.perf_counter() - started
    print(f"Completed {dataset_name} in {total_seconds:.1f} seconds.")

    return {
        "dataset": dataset_name,
        "status": "completed",
        "model": args.attacked_model,
        "linear_pretraining_grad_clip": linear_pretraining_grad_clip,
        "num_classes": num_classes,
        "train_samples": len(train_set),
        "test_samples": len(test_set),
        "image_shape": image_shape,
        "pretraining_test_accuracy_pct": 100 * pretraining_accuracy,
        "clean_test_accuracy_pct": (
            100 * clean_accuracy if clean_accuracy is not None else None
        ),
        "unlearnable_test_accuracy_pct": 100 * unlearnable_accuracy,
        "accuracy_drop_percentage_points": accuracy_drop,
        "data_load_seconds": data_load_seconds,
        "attack_generation_seconds": attack_generation_seconds,
        "total_seconds": total_seconds,
        "artifact_path": str(artifact_path),
        "error": "",
    }


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Generate and evaluate PIL datasets for one or more datasets."
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["cifar10"],
        help="One or more torchvision dataset names or ImageFolder.",
    )
    parser.add_argument(
        "--data_root",
        default="./data/clean",
        type=str,
        help="Dataset root; ImageFolder expects train/test class folders or class folders directly.",
    )
    parser.add_argument(
        "--dataset_kwargs",
        default="{}",
        type=str,
        help=(
            "JSON dataset-to-options map for multi-dataset runs, e.g. "
            '\'{"EMNIST":{"split":"balanced"}}\'. '
            "For a single dataset, constructor options can also be supplied directly."
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow torchvision to download a missing dataset during the run.",
    )
    parser.add_argument(
        "--image_size",
        nargs=2,
        type=int,
        default=None,
        metavar=("HEIGHT", "WIDTH"),
        help="Resize images; by default the first training image size is inferred.",
    )
    parser.add_argument("--test_ratio", default=0.2, type=float)
    parser.add_argument("--split_seed", default=0, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num_classes", default=None, type=int)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--num_workers", default=8, type=int)

    parser.add_argument("--lr_train", default=0.003, type=float)
    parser.add_argument("--pretrain_iter", default=30, type=int)
    parser.add_argument(
        "--gc_train",
        default=None,
        type=float,
        help=(
            "Override linear-pretraining gradient clipping. Defaults to a max "
            "norm of 1.0 when the input has more features than a 32x32 RGB image."
        ),
    )
    parser.add_argument("--alpha", default=8 / 2550, type=float)
    parser.add_argument("--eps", default=8 / 255, type=float)
    parser.add_argument("--lmd", default=0.9, type=float)
    parser.add_argument("--attack_iter", default=30, type=int)
    parser.add_argument(
        "--save_path",
        default=None,
        type=str,
        help="Optional directory for unlearnable tensors; defaults to each dataset's result folder.",
    )
    parser.add_argument(
        "--output_dir",
        default="./results",
        type=str,
        help="Root directory for logs, metrics, summaries, plots, and generated data.",
    )
    parser.add_argument(
        "--show_clean_test",
        action="store_true",
        help="Also train the victim model on clean data and report the accuracy drop.",
    )
    parser.add_argument(
        "--attacked_model",
        default="resnet18",
        choices=tuple(MODEL_MAP),
        help="Victim model architecture.",
    )
    parser.add_argument("--lr_test", default=0.1, type=float)
    parser.add_argument("--test_iter", default=30, type=int)
    parser.add_argument("--gc_test", default=None, type=int)
    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.attacked_model not in MODEL_MAP:
        parser.error(f"Unsupported model: {args.attacked_model}")
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("--batch_size must be positive and --num_workers cannot be negative.")
    if args.pretrain_iter <= 0 or args.test_iter <= 0 or args.attack_iter <= 0:
        parser.error("Training and attack iteration counts must be positive.")
    if args.gc_train is not None and (
        not math.isfinite(args.gc_train) or args.gc_train <= 0
    ):
        parser.error("--gc_train must be a positive finite number.")
    if len({name.lower() for name in args.dataset}) != len(args.dataset):
        parser.error("--dataset cannot contain duplicate names.")

    try:
        raw_options = json.loads(args.dataset_kwargs)
        if not isinstance(raw_options, dict):
            raise ValueError("--dataset_kwargs must be a JSON object.")
        options_by_dataset = _resolve_dataset_kwargs(args.dataset, raw_options)
        dataset_slugs = [_dataset_slug(name) for name in args.dataset]
        if len(set(dataset_slugs)) != len(dataset_slugs):
            raise ValueError("Selected dataset names map to duplicate output folders.")
    except (json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = Path(args.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    run_config = vars(args).copy()
    run_config["run_id"] = run_id
    run_config["dataset_kwargs_by_name"] = options_by_dataset
    write_json(run_dir / "run_config.json", run_config)
    print(f"Results will be written to: {run_dir}")

    summaries = []
    failures = []
    for dataset_name, dataset_slug in zip(args.dataset, dataset_slugs):
        dataset_dir = run_dir / dataset_slug
        dataset_dir.mkdir(parents=True, exist_ok=False)
        dataset_kwargs = options_by_dataset[dataset_name.lower()]
        config = vars(args).copy()
        config.update(
            {
                "dataset": dataset_name,
                "dataset_kwargs": dataset_kwargs,
                "run_id": run_id,
                "output_directory": str(dataset_dir),
            }
        )
        metrics = []
        with tee_output(dataset_dir / "run.log"):
            print(f"Starting dataset run: {dataset_name}")
            try:
                summary = _run_dataset(
                    args,
                    dataset_name,
                    dataset_kwargs,
                    dataset_dir,
                    metrics,
                    config,
                )
            except Exception as error:
                traceback.print_exc()
                summary = {
                    "dataset": dataset_name,
                    "status": "failed",
                    "model": args.attacked_model,
                    "linear_pretraining_grad_clip": config.get(
                        "linear_pretraining_grad_clip"
                    ),
                    "num_classes": None,
                    "train_samples": None,
                    "test_samples": None,
                    "image_shape": None,
                    "pretraining_test_accuracy_pct": None,
                    "clean_test_accuracy_pct": None,
                    "unlearnable_test_accuracy_pct": None,
                    "accuracy_drop_percentage_points": None,
                    "data_load_seconds": None,
                    "attack_generation_seconds": None,
                    "total_seconds": None,
                    "error": f"{type(error).__name__}:  {error}",
                }
                failures.append(dataset_name)
                print(f"Dataset run failed: {summary['error']}")

            try:
                write_dataset_report(dataset_dir, config, metrics, summary)
            except Exception as error:
                traceback.print_exc()
                summary["status"] = (
                    "report_failed"
                    if summary["status"] == "completed"
                    else summary["status"]
                )
                report_error = f"{type(error).__name__}: {error}"
                summary["error"] = "; ".join(
                    part for part in (summary.get("error"), report_error) if part
                )
                if dataset_name not in failures:
                    failures.append(dataset_name)
                print(f"Dataset report failed: {report_error}")
                try:
                    write_json(dataset_dir / "summary.json", summary)
                except Exception:
                    traceback.print_exc()

        summaries.append(summary)

    write_run_report(run_dir, summaries)
    print(f"Run summary: {run_dir / 'summary.csv'}")
    print(f"Cross-dataset chart: {run_dir / 'comparison.html'}")
    if failures:
        print("Failed datasets: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
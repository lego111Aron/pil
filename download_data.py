import argparse
import json

from dataset_loader import load_dataset_pair


def download_datasets(
    names,
    data_root="./data/clean",
    dataset_options=None,
    test_ratio=0.2,
    split_seed=0,
):
    """Download torchvision datasets by their class names."""
    names = list(names)
    if not names:
        raise ValueError("Select at least one torchvision dataset to download.")

    options_by_name = {
        name.lower(): options
        for name, options in (dataset_options or {}).items()
    }
    for name in names:
        print(f"Downloading {name} into {data_root}...")
        load_dataset_pair(
            name=name,
            data_root=data_root,
            download=True,
            dataset_kwargs=options_by_name.get(name.lower(), {}),
            test_ratio=test_ratio,
            split_seed=split_seed,
        )
        print(f"Finished {name}.")

    print(f"All selected datasets are available under {data_root}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download torchvision image datasets.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        help="Case-insensitive torchvision dataset class names.",
    )
    parser.add_argument("--data_root", default="./data/clean", type=str)
    parser.add_argument(
        "--dataset_options",
        default="{}",
        type=str,
        help='JSON map of dataset names to constructor options, e.g. \'{"EMNIST":{"split":"balanced"}}\'.',
    )
    parser.add_argument("--test_ratio", default=0.2, type=float)
    parser.add_argument("--split_seed", default=0, type=int)
    args = parser.parse_args()

    dataset_options = json.loads(args.dataset_options)
    if not isinstance(dataset_options, dict) or any(
        not isinstance(options, dict) for options in dataset_options.values()
    ):
        parser.error("--dataset_options must map dataset names to JSON objects.")
    download_datasets(
        names=args.dataset,
        data_root=args.data_root,
        dataset_options=dataset_options,
        test_ratio=args.test_ratio,
        split_seed=args.split_seed,
    )

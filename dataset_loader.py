import inspect
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets as torchvision_datasets
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image


class DatasetView(Dataset):
    def __init__(self, dataset, transform, image_size, label_to_index, num_classes, indices=None):
        self.dataset = dataset
        self.transform = transform or transforms.ToTensor()
        self.resize = transforms.Resize(image_size) if image_size else None
        self.label_to_index = label_to_index
        self.num_classes = num_classes
        self.indices = indices

    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.dataset)

    def __getitem__(self, index):
        source_index = self.indices[index] if self.indices is not None else index
        sample = self.dataset[source_index]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise TypeError("Image classification datasets must return an (image, label) pair.")

        image, label = sample[0], sample[1]
        if not isinstance(image, Image.Image):
            image = to_pil_image(image)
        image = image.convert("RGB")
        if self.resize is not None:
            image = self.resize(image)
        image = self.transform(image)

        if isinstance(label, torch.Tensor):
            if label.numel() != 1:
                raise TypeError("Only single-label image classification datasets are supported.")
            label = label.item()
        elif hasattr(label, "item"):
            label = label.item()
        try:
            label = self.label_to_index[int(label)]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Dataset returned an unknown class label: {label!r}.") from error
        return image, label


def _resolve_torchvision_dataset(name):
    if name.lower() in {"imagefolder", "folder"}:
        return torchvision_datasets.ImageFolder

    for candidate_name, candidate in vars(torchvision_datasets).items():
        if (
            candidate_name.lower() == name.lower()
            and inspect.isclass(candidate)
            and issubclass(candidate, Dataset)
        ):
            return candidate
    available = sorted(
        candidate_name
        for candidate_name, candidate in vars(torchvision_datasets).items()
        if inspect.isclass(candidate)
        and issubclass(candidate, Dataset)
        and candidate_name[0].isupper()
    )
    raise ValueError(
        f"Unknown torchvision dataset {name!r}. Use a torchvision dataset name "
        f"or 'ImageFolder'. Available dataset classes include: {', '.join(available)}."
    )


def _make_torchvision_dataset(dataset_class, root, train, download, dataset_kwargs):
    parameters = inspect.signature(dataset_class.__init__).parameters
    kwargs = dict(dataset_kwargs or {})
    accepts_extra_options = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    reserved = {"root", "transform", "target_transform", "download", "train"}
    conflicting = reserved.intersection(kwargs)
    if conflicting:
        raise ValueError(
            "Dataset options cannot override pipeline arguments: "
            + ", ".join(sorted(conflicting))
        )

    if "root" in parameters:
        kwargs["root"] = str(root)
    if "transform" in parameters:
        kwargs["transform"] = None
    if "target_transform" in parameters:
        kwargs["target_transform"] = None
    if "download" in parameters or ("split" in kwargs and accepts_extra_options):
        kwargs["download"] = download

    if "train" in parameters:
        kwargs["train"] = train
    elif "split" in parameters:
        if "split" in kwargs:
            if not accepts_extra_options:
                raise ValueError(
                    f"{dataset_class.__name__} uses 'split' for its train/test "
                    "partition and does not accept a separate dataset split option."
                )
            kwargs["train"] = train
        else:
            kwargs["split"] = "train" if train else "test"

    unknown_options = set(kwargs) - set(parameters)
    if unknown_options and not accepts_extra_options:
        raise ValueError(
            f"Unsupported options for {dataset_class.__name__}: "
            + ", ".join(sorted(unknown_options))
        )

    missing = [
        name
        for name, parameter in parameters.items()
        if name != "self"
        and parameter.default is inspect.Parameter.empty
        and parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and name not in kwargs
    ]
    if missing:
        raise ValueError(
            f"{dataset_class.__name__} requires dataset-specific option(s): "
            f"{', '.join(missing)}. Supply them with dataset_kwargs."
        )
    return dataset_class(**kwargs)


def _source_label_sequence(dataset):
    for attribute in ("targets", "labels"):
        values = getattr(dataset, attribute, None)
        if values is not None:
            if isinstance(values, torch.Tensor):
                if values.ndim > 1:
                    raise TypeError("Only single-label image classification datasets are supported.")
                values = values.reshape(-1).tolist()
            labels = [_label_value(value) for value in values]
            if labels:
                return labels

    samples = getattr(dataset, "samples", None)
    if samples is not None:
        labels = [_label_value(sample[1]) for sample in samples]
        if labels:
            return labels
    return None


def _source_labels(dataset, num_classes=None):
    labels = _source_label_sequence(dataset)
    if labels:
        return set(labels)

    classes = getattr(dataset, "classes", None)
    if classes:
        return set(range(len(classes)))

    if num_classes is not None:
        return set(range(num_classes))

    raise ValueError(
        f"Cannot infer class labels from {type(dataset).__name__}. "
        "The dataset must expose targets, labels, samples, or classes."
    )


def _label_value(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError("Only single-label image classification datasets are supported.")
        value = value.item()
    elif hasattr(value, "item"):
        value = value.item()
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"Class labels must be integer-like, got {value!r}.") from error


def _image_size(image):
    if not isinstance(image, Image.Image):
        image = to_pil_image(image)
    return image.height, image.width


def _random_split_indices(dataset, test_ratio, seed):
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be greater than 0 and less than 1.")
    length = len(dataset)
    if length < 2:
        raise ValueError("At least two samples are required to create train and test splits.")
    generator = torch.Generator().manual_seed(seed)
    labels = _source_label_sequence(dataset)
    if labels is None or len(labels) != length:
        permutation = torch.randperm(length, generator=generator).tolist()
        test_count = max(1, int(round(length * test_ratio)))
        test_count = min(test_count, length - 1)
        return permutation[test_count:], permutation[:test_count]

    train_indices = []
    test_indices = []
    grouped_indices = {}
    for index, label in enumerate(labels):
        grouped_indices.setdefault(label, []).append(index)
    for label in sorted(grouped_indices):
        class_indices = grouped_indices[label]
        permutation = torch.randperm(len(class_indices), generator=generator).tolist()
        class_indices = [class_indices[index] for index in permutation]
        test_count = int(round(len(class_indices) * test_ratio))
        if len(class_indices) > 1:
            test_count = max(1, min(test_count, len(class_indices) - 1))
        else:
            test_count = int(test_ratio >= 0.5)
        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])

    if not test_indices:
        test_indices.append(train_indices.pop())
    if not train_indices:
        train_indices.append(test_indices.pop())
    return train_indices, test_indices


def _folder_splits(root, download, test_ratio, split_seed):
    if download:
        raise ValueError("ImageFolder data must be placed on disk manually; it cannot be downloaded.")
    root = Path(root)
    train_root = root / "train"
    test_root = root / "test"
    if not test_root.is_dir():
        test_root = root / "val"
    if train_root.is_dir() and test_root.is_dir():
        train_dataset = torchvision_datasets.ImageFolder(str(train_root))
        test_dataset = torchvision_datasets.ImageFolder(str(test_root))
        classes = sorted(set(train_dataset.classes) | set(test_dataset.classes))
        class_to_idx = {name: index for index, name in enumerate(classes)}
        for dataset in (train_dataset, test_dataset):
            dataset.samples = [
                (path, class_to_idx[dataset.classes[label]])
                for path, label in dataset.samples
            ]
            dataset.imgs = dataset.samples
            dataset.targets = [label for _, label in dataset.samples]
            dataset.classes = classes
            dataset.class_to_idx = class_to_idx
        return train_dataset, test_dataset, None, None
    if train_root.is_dir() or test_root.is_dir():
        raise ValueError(
            f"ImageFolder found a train or test/val directory under {root}, "
            "but both splits are required."
        )
    full_dataset = torchvision_datasets.ImageFolder(str(root))
    train_indices, test_indices = _random_split_indices(
        full_dataset, test_ratio, split_seed
    )
    return full_dataset, full_dataset, train_indices, test_indices


def load_dataset_pair(
    name,
    data_root="./data/clean",
    train_transform=None,
    test_transform=None,
    download=False,
    dataset_kwargs=None,
    image_size=None,
    test_ratio=0.2,
    split_seed=0,
    num_classes=None,
):
    """Load a torchvision image dataset or ImageFolder without fixed image dimensions."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    if name.lower() in {"imagefolder", "folder"}:
        train_source, test_source, train_indices, test_indices = _folder_splits(
            root, download, test_ratio, split_seed
        )
    else:
        dataset_class = _resolve_torchvision_dataset(name)
        parameters = inspect.signature(dataset_class.__init__).parameters
        if "train" in parameters:
            train_source = _make_torchvision_dataset(
                dataset_class, root, True, download, dataset_kwargs
            )
            test_source = _make_torchvision_dataset(
                dataset_class, root, False, download, dataset_kwargs
            )
            train_indices = test_indices = None
        elif "split" in parameters:
            train_source = _make_torchvision_dataset(
                dataset_class, root, True, download, dataset_kwargs
            )
            test_source = _make_torchvision_dataset(
                dataset_class, root, False, download, dataset_kwargs
            )
            train_indices = test_indices = None
        else:
            full_dataset = _make_torchvision_dataset(
                dataset_class, root, True, download, dataset_kwargs
            )
            train_source = test_source = full_dataset
            train_indices, test_indices = _random_split_indices(
                full_dataset, test_ratio, split_seed
            )

    label_values = _source_labels(train_source, num_classes) | _source_labels(
        test_source, num_classes
    )
    label_to_index = {label: index for index, label in enumerate(sorted(label_values))}
    inferred_num_classes = len(label_to_index)
    if num_classes is not None:
        if num_classes < inferred_num_classes:
            raise ValueError(
                f"num_classes={num_classes} is smaller than the "
                f"{inferred_num_classes} classes found in the dataset."
            )
        inferred_num_classes = num_classes

    if image_size is None:
        image_size = _image_size(train_source[0][0])
    elif isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError("image_size must be positive.")
        image_size = (image_size, image_size)
    else:
        image_size = tuple(image_size)
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("image_size must be a positive integer or a (height, width) pair.")

    train_dataset = DatasetView(
        train_source,
        train_transform,
        image_size,
        label_to_index,
        inferred_num_classes,
        train_indices,
    )
    test_dataset = DatasetView(
        test_source,
        test_transform,
        image_size,
        label_to_index,
        inferred_num_classes,
        test_indices,
    )
    return train_dataset, test_dataset, inferred_num_classes


def get_dataset(
    name="cifar10",
    data_root="./data/clean",
    train=True,
    transform=None,
    download=False,
    dataset_kwargs=None,
    image_size=None,
    test_ratio=0.2,
    split_seed=0,
    num_classes=None,
):
    """Compatibility helper for callers that only need one dataset split."""
    train_dataset, test_dataset, _ = load_dataset_pair(
        name=name,
        data_root=data_root,
        train_transform=transform,
        test_transform=transform,
        download=download,
        dataset_kwargs=dataset_kwargs,
        image_size=image_size,
        test_ratio=test_ratio,
        split_seed=split_seed,
        num_classes=num_classes,
    )
    return train_dataset if train else test_dataset

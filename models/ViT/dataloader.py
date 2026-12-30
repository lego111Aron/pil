import collections

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.transforms.v2 import CutMix, MixUp

from common.types import DatasetName
from models.ViT.tinydeit import DatasetParameters
from tools import SplitMergeDataset, get_dataset, load_set

# for cutmix, mixup
if not hasattr(collections.abc, "Sequence"):
  collections.abc.Sequence = collections.Sequence


class DataHandler:
  def __init__(self, image_information, batch_size, seed, dataset_parameters: DatasetParameters):
    self.img_info = image_information
    self.batch_size = batch_size
    self.seed = seed
    self.dataset_parameters = dataset_parameters

  def _train_transform(self):
    steps = [
      transforms.RandomResizedCrop((self.img_info.width, self.img_info.height), scale=(0.8, 1.0)),
      # num_ops = number of augmentations to apply
      # magnitude = strength of augmentations
      transforms.RandAugment(
        num_ops=2, magnitude=9
      ),  # can be tweaked after checking how similar the images are
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]

    if self.dataset_parameters.name.lower() != DatasetName.SVHN:
      steps.insert(0, transforms.RandomHorizontalFlip(p=0.5))
    return transforms.Compose(steps)

  def _val_test_transform(self):
    return transforms.Compose(
      [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
      ]
    )

  def get_dataloaders(self):
    dataset_name = self.dataset_parameters.name.lower()
    dataset_path = self.dataset_parameters.path
    train_size = self.dataset_parameters.train_size
    perturb_ratio = self.dataset_parameters.perturb_ratio
    
    num_classes = 100 if dataset_name == DatasetName.CIFAR100 else 10

    # If a path is given, that means we want to use the perturbed dataset.
    # If no path is given, that means we want to use the original clean dataset.
    transform = self._train_transform()
    if dataset_path is None:
      train_dataset = get_dataset(name=dataset_name, train=True, transform=transform)
    else:
      train_dataset = load_set(path=dataset_path, transform=transform)
      if perturb_ratio is not None:
        clean_set = get_dataset(name=dataset_name, train=True, transform=transform)
        train_dataset = SplitMergeDataset(train_dataset, clean_set, perturb_ratio, self.seed)
          

    val_dataset = get_dataset(name=dataset_name, train=True, transform=self._val_test_transform())

    # carve validation from train
    num_train = len(train_dataset)
    indices = list(range(num_train))

    torch.utils.data.sampler.SubsetRandomSampler(indices)
    split = int(train_size * num_train)
    train_indices, val_indices = indices[:split], indices[split:]

    # Create subsets based on the indices
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    test_dataset = get_dataset(name=dataset_name, train=False, transform=self._val_test_transform())

    # cutmix and mixup need to be used directly on batch, not working with transforms (ofc)
    mixup_cutmix = [
      MixUp(alpha=1.0, num_classes=num_classes),
      CutMix(alpha=1.0, num_classes=num_classes),
    ]
    combine_fn = lambda batch: mixup_cutmix[torch.randint(0, 2, (1,)).item()](
      *torch.utils.data.default_collate(batch)
    )

    # dataloaders
    train_loader = DataLoader(
      train_subset, batch_size=self.batch_size, shuffle=True, num_workers=2, collate_fn=combine_fn
    )

    val_loader = None
    if len(val_subset) > 0:
      val_loader = DataLoader(val_subset, batch_size=self.batch_size, shuffle=False, num_workers=2)

    test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2)

    print("DataLoaders created successfully.")
    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}")
    print(f"Test samples: {len(test_dataset)}")

    return train_loader, val_loader, test_loader

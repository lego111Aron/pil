from models import ResNet18, ResNet50, VGG19, DenseNet121, MobileNetV2
from models.ViT.tinydeit import Hyperparameters, ImageParams, ModelParameters
from models.ViT.main import evaluate_vit
from tools import get_dataset, load_set, SplitMergeDataset
from trainer import train_model, train_adv_model
from augmentations import cross_entropy, Cutout, CutMix, MixUp
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
    description="Evaluate the DeiT model on the clean and perturbed datasets"
  )

  parser.add_argument(
    "--dataset",
    default="cifar10",
    type=str,
    help="dataset, choose `svhn`, `cifar10` or `cifar100`. "
    "For other datasets, please modify the code directly. This argument is used to load clean train set and test set.",
  )
  parser.add_argument(
    "--unlearnable_path",
    default="./data/ue/unlearnable_cifar10.pt",
    type=str,
    help="path to unlearnable datasets.",
  )

  parser.add_argument(
    "--partial_perturb", action="store_true", help="only perturb a proportion of the dataset."
  )
  parser.add_argument(
    "--perturb_ratio", default=1.0, type=float, help="percentage ([0,1]) of perturbed data."
  )
  parser.add_argument(
    "--train_size",
    default=0.9,
    type=float,
    help="percentage ([0,1]) of training data to be kept as training data. 1 - train_size becomes the validation set size",
  )

  parser.add_argument(
    "--show_clean_test",
    action="store_true",
    help="train the attacked model on a clean dataset for comparison.",
  )

  parser.add_argument("--AT", action="store_true", help="PGD-7 Adversarial training.")
  parser.add_argument("--AT_eps", default=8 / 255, type=float, help="Adversarial training radius.")

  args = parser.parse_args()

  num_classes = 10 if args.dataset != "cifar100" else 100

  if args.show_clean_test:
    print("Starting the training on the clean dataset...\n")
    evaluate_vit(
      num_runs=1,
      master_seed=200,
      test_name=f"deit_trial_clean",
      dataset_path=None,
      train_size=args.train_size,
      image_information=ImageParams(width=32, height=32, in_channel=3),
      model_parameters=ModelParameters(
        patch_size=4,
        inner_dim=192,
        transformer_layers=12,
        num_head=3,
        embed_dropout=0.1,
        attn_dropout=0.0,
        mlp_dropout=0.1,
      ),
      hyperparameters=Hyperparameters(
        batch_size=1024,
        out_classes=num_classes,
        epochs=300,
        learning_rate=5e-4 * (1024 / 512),
        weight_decay=0.05,
      ),
    )
  # --- trying to run for 300 epochs like DeiT paper
  print("Starting the training on the unlearnable dataset...\n")
  evaluate_vit(
    num_runs=1,
    master_seed=200,
    test_name=f"deit_trial_unlearnable",
    dataset_path=args.unlearnable_path,
    train_size=1,
    image_information=ImageParams(width=32, height=32, in_channel=3),
    model_parameters=ModelParameters(
      patch_size=4,
      inner_dim=192,
      transformer_layers=12,
      num_head=3,
      embed_dropout=0.1,
      attn_dropout=0.0,
      mlp_dropout=0.1,
    ),
    hyperparameters=Hyperparameters(
      batch_size=1024,
      out_classes=num_classes,
      epochs=300,
      learning_rate=5e-4 * (1024 / 512),
      weight_decay=0.05,
    ),
  )

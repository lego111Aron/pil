import argparse

from common.types import DatasetName
from models.ViT.main import evaluate_vit
from models.ViT.tinydeit import DatasetParameters, HyperParameters, ImageParameters, ModelParameters

if __name__ == "__main__":
  parser = argparse.ArgumentParser(
    description="Evaluate the DeiT model on the clean and perturbed datasets"
  )

  # Dynamically build: "`cifar10`, `cifar100`, or `svhn`"
  *first_items, last_item = (f"`{d}`" for d in DatasetName)
  choices_text = f"{', '.join(first_items)}, or {last_item}"

  parser.add_argument(
    "--dataset",
    default=DatasetName.CIFAR10,
    type=DatasetName,
    choices=list(DatasetName),
    help=f"dataset, choose {choices_text}. "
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
    "--master_seed",
    default=200,
    type=int,
    help="Master seed for the ViT training",
  )

  parser.add_argument(
    "--show_clean_test",
    action="store_true",
    help="train the attacked model on a clean dataset for comparison.",
  )

  args = parser.parse_args()

  dataset_name = args.dataset
  num_classes = 10 if dataset_name != DatasetName.CIFAR100 else 100

  if args.show_clean_test:
    print("Starting the training on the clean dataset...\n")
    evaluate_vit(
      num_runs=1,
      master_seed=args.master_seed,
      test_name=f"deit_trial_clean_{dataset_name}_seed_{args.master_seed}",
      dataset_parameters=DatasetParameters(
        path=None, train_size=args.train_size, name=dataset_name
      ),
      image_information=ImageParameters(width=32, height=32, in_channel=3),
      model_parameters=ModelParameters(
        patch_size=4,
        inner_dim=192,
        transformer_layers=12,
        num_head=3,
        embed_dropout=0.1,
        attn_dropout=0.0,
        mlp_dropout=0.1,
      ),
      hyperparameters=HyperParameters(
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
    master_seed=args.master_seed,
    test_name=f"deit_trial_unlearnable_{dataset_name}_seed_{args.master_seed}",
    dataset_parameters=DatasetParameters(
      path=args.unlearnable_path, train_size=1, name=dataset_name
    ),
    image_information=ImageParameters(width=32, height=32, in_channel=3),
    model_parameters=ModelParameters(
      patch_size=4,
      inner_dim=192,
      transformer_layers=12,
      num_head=3,
      embed_dropout=0.1,
      attn_dropout=0.0,
      mlp_dropout=0.1,
    ),
    hyperparameters=HyperParameters(
      batch_size=1024,
      out_classes=num_classes,
      epochs=300,
      learning_rate=5e-4 * (1024 / 512),
      weight_decay=0.05,
    ),
  )

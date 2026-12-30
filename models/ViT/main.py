import os

import pandas as pd
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR

from models.ViT.dataloader import DataHandler
from models.ViT.evaluator import Evaluator
from models.ViT.tinydeit import (
  DatasetParameters,
  HyperParameters,
  ImageParameters,
  ModelParameters,
  ViT,
)
from models.ViT.training import Trainer


def evaluate_vit(
  num_runs,
  master_seed,
  test_name,
  dataset_parameters: DatasetParameters,
  image_information: ImageParameters,
  model_parameters: ModelParameters,
  hyperparameters: HyperParameters,
):
  NUM_RUNS = num_runs
  """ Checking MASTER_SEED
    1. MASTER_SEED = 42  --> used for trial runs (T0)
    2. MASTER_SEED = 100 --> used for base testing (F0)
    """
  MASTER_SEED = master_seed
  for i in range(NUM_RUNS):
    run_seed = i + MASTER_SEED
    Trainer.set_seed(seed=run_seed)
    print(f"\n--- Starting Run {i + 1}/{NUM_RUNS} (Seed: {run_seed}) ---")

    run_name = test_name + f"_{i + 1}"
    run_output_dir = f"../vision-transformer-results/{run_name}"
    local_model_path = os.path.join(run_output_dir, "best_model.pth")
    eval_results_dir = os.path.join(run_output_dir, "evaluation_results")
    history_path = os.path.join(run_output_dir, "training_history.csv")
    os.makedirs(run_output_dir, exist_ok=True)
    os.makedirs(eval_results_dir, exist_ok=True)

    img_info = image_information
    mparams = model_parameters
    hparams = hyperparameters

    data_handler = DataHandler(
      image_information=img_info,
      batch_size=hparams.batch_size,
      seed=master_seed,
      dataset_parameters=dataset_parameters,
    )
    train_loader, val_loader, test_loader = data_handler.get_dataloaders()

    base_model = ViT(mparams=mparams, hparams=hparams, img_info=img_info)
    base_optimizer = optim.AdamW(
      params=base_model.parameters(), lr=hparams.learning_rate, weight_decay=hparams.weight_decay
    )
    base_scaler = torch.amp.GradScaler(device="cuda")
    base_scheduler = OneCycleLR(
      optimizer=base_optimizer,
      max_lr=hparams.learning_rate,
      steps_per_epoch=len(train_loader),
      epochs=hparams.epochs,
    )

    trainer = Trainer(
      model=base_model,
      train_loader=train_loader,
      val_loader=val_loader,
      optimizer=base_optimizer,
      scaler=base_scaler,
      lr_scheduler=base_scheduler,
      epochs=hparams.epochs,
    )
    training_history = trainer._run_trainer(model_path=local_model_path)
    history_df = pd.DataFrame(training_history)
    history_df.to_csv(history_path, index=False)
    print(f"Training history saved to {history_path}")
    print("\n--- Training complete. Starting final evaluation on test set. ---")
    evaluator = Evaluator(
      model=base_model, test_loader=test_loader, device=trainer.device, output_dir=eval_results_dir
    )
    final_metrics = evaluator.evaluate(model_path=local_model_path)
    print("\n\n========== ViT Final metrics: ==========\n\n")
    print(final_metrics)

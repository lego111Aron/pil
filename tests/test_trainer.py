import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from trainer import train_model


class TrainerTests(unittest.TestCase):
    def test_non_finite_loss_stops_training_with_batch_location(self):
        model = nn.Linear(2, 2)
        inputs = torch.zeros(2, 2)
        labels = torch.zeros(2, dtype=torch.long)
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=1)

        def non_finite_criterion(logits, _labels):
            return logits.sum() * torch.tensor(float("nan"))

        with self.assertRaisesRegex(
            FloatingPointError, "epoch 1, batch 1"
        ):
            train_model(
                model,
                loader,
                loader,
                num_epochs=1,
                device="cpu",
                criterion=non_finite_criterion,
            )


if __name__ == "__main__":
    unittest.main()

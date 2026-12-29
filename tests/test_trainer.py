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

    def test_non_finite_gradient_stops_before_optimizer_update(self):
        class NonFiniteGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, logits):
                ctx.save_for_backward(logits)
                return logits.new_tensor(1.0)

            @staticmethod
            def backward(ctx, _gradient):
                (logits,) = ctx.saved_tensors
                return torch.full_like(logits, float("nan"))

        model = nn.Linear(2, 2)
        initial_parameters = [
            parameter.detach().clone() for parameter in model.parameters()
        ]
        inputs = torch.ones(2, 2)
        labels = torch.zeros(2, dtype=torch.long)
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=1)

        with self.assertRaisesRegex(
            FloatingPointError, "Non-finite gradient norm at epoch 1, batch 1"
        ):
            train_model(
                model,
                loader,
                loader,
                num_epochs=1,
                device="cpu",
                criterion=lambda logits, _labels: NonFiniteGradient.apply(logits),
            )

        for parameter, initial_parameter in zip(
            model.parameters(), initial_parameters
        ):
            self.assertTrue(torch.equal(parameter, initial_parameter))


if __name__ == "__main__":
    unittest.main()

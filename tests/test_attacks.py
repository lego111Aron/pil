import unittest

import torch
from torch import nn

from attacks import PILAdversary


class ConfidentClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[2000.0], [-2000.0]]))

    def forward(self, images):
        return self.linear(images.flatten(1))


class AttackTests(unittest.TestCase):
    def test_extreme_logits_produce_finite_attack_without_parameter_gradients(self):
        model = ConfidentClassifier()
        adversary = PILAdversary(
            model=model,
            num_classes=2,
            steps=2,
            device="cpu",
        )
        model.linear.weight.grad = torch.ones_like(model.linear.weight)

        poisoned = adversary.attack(
            torch.ones(2, 1, 1, 1),
            torch.tensor([0, 1]),
        )

        self.assertTrue(torch.isfinite(poisoned).all().item())
        self.assertIsNone(model.linear.weight.grad)


if __name__ == "__main__":
    unittest.main()

import unittest

import torch
from torch import nn

from models.linearmodel import LinearModel


class LinearModelTests(unittest.TestCase):
    def test_input_norm_is_independent_of_image_resolution(self):
        model = LinearModel(num_classes=2)
        model.fc1 = nn.Identity()
        model.fc2 = nn.Identity()

        for height, width in ((32, 32), (64, 64), (500, 754)):
            image = torch.ones(1, 3, height, width)
            output = model(image)
            self.assertAlmostEqual(
                torch.linalg.vector_norm(output).item(),
                LinearModel.reference_input_dim**0.5,
                places=2,
            )


if __name__ == "__main__":
    unittest.main()

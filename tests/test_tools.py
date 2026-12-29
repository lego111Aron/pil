import unittest

import torch
from torch.utils.data import TensorDataset
from torchvision import transforms

from tools import TransformedDataset


class TransformedDatasetTests(unittest.TestCase):
    def test_transform_is_applied_without_changing_labels_or_source(self):
        image = torch.tensor([[[0.0, 1.0]]])
        label = torch.tensor(3)
        dataset = TransformedDataset(
            TensorDataset(image.unsqueeze(0), label.unsqueeze(0)),
            transforms.RandomHorizontalFlip(p=1.0),
        )

        transformed_image, transformed_label = dataset[0]

        self.assertTrue(
            torch.equal(transformed_image, torch.tensor([[[1.0, 0.0]]]))
        )
        self.assertEqual(transformed_label.item(), 3)
        self.assertTrue(torch.equal(image, torch.tensor([[[0.0, 1.0]]])))


if __name__ == "__main__":
    unittest.main()

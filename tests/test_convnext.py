import unittest

import torch
import torch.nn.functional as F

from main import _build_parser
from models import ConvNeXtTiny


class ConvNeXtTests(unittest.TestCase):
    def test_convnext_tiny_handles_selected_dataset_image_sizes(self):
        model = ConvNeXtTiny(num_classes=47).eval()
        with torch.inference_mode():
            for size in (28, 32):
                output = model(torch.zeros(1, 3, size, size))
                self.assertEqual(tuple(output.shape), (1, 47))
                self.assertTrue(torch.isfinite(output).all().item())

    def test_convnext_tiny_can_train_on_28_pixel_inputs(self):
        model = ConvNeXtTiny(num_classes=47)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        images = torch.rand(2, 3, 28, 28)
        labels = torch.tensor([0, 1])

        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        self.assertTrue(torch.isfinite(loss).item())

    def test_main_cli_accepts_convnext_tiny(self):
        args = _build_parser().parse_args(["--attacked_model", "convnext_tiny"])
        self.assertEqual(args.attacked_model, "convnext_tiny")


if __name__ == "__main__":
    unittest.main()

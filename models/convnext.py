import torch.nn.functional as F
from torch import nn
from torchvision.models import convnext_tiny


class ConvNeXtTiny(nn.Module):
    """Torchvision ConvNeXt-Tiny with padding for inputs smaller than 32 pixels."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.model = convnext_tiny(weights=None, num_classes=num_classes)

    def forward(self, images):
        pad_height = max(0, 32 - images.shape[-2])
        pad_width = max(0, 32 - images.shape[-1])
        if pad_height or pad_width:
            left = pad_width // 2
            right = pad_width - left
            top = pad_height // 2
            bottom = pad_height - top
            images = F.pad(images, (left, right, top, bottom), mode="replicate")
        return self.model(images)

import math

from torch import nn


class LinearModel(nn.Module):
    reference_input_dim = 3 * 32 * 32

    def __init__(self, input_dim=None, num_classes=10):
        super(LinearModel, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = (
            nn.LazyLinear(num_classes, bias=False)
            if input_dim is None
            else nn.Linear(input_dim, num_classes, bias=False)
        )
        self.fc2 = nn.Linear(num_classes, num_classes, bias= False)

    def forward(self, x):
        x = self.flatten(x)
        input_scale = math.sqrt(self.reference_input_dim / x.shape[1])
        x = x * input_scale
        x = self.fc1(x)
        x = self.fc2(x)
        return x
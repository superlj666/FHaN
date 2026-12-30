import torch
from torch import nn

class FeatDataset(torch.utils.data.TensorDataset):
    """TensorDataset exposing .targets for split building."""

    @property
    def targets(self):
        return self.tensors[1]


class MLPHead(nn.Module):
    """MLP head for pretrained-backbone fine-tuning: in_dim -> 256 -> 10 (no bias).

    Mirrors FedNewton's `--training_mode head` setting but with a nonlinear
    head: all trainable parameters are two homogeneous FC blocks.
    """

    def __init__(self, in_dim=512, n_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 256, bias=False)
        self.fc2 = nn.Linear(256, n_classes, bias=False)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))



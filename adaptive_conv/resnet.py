"""Pre-activation ResNets for CIFAR with adaptive or fixed filter sizes."""

from typing import Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import AdaptiveConv2d, MultiKernelConv2d

Kernel = Union[str, int, Sequence[int]]


def make_conv(in_channels: int, out_channels: int, stride: int, kernel: Kernel) -> nn.Module:
    """Create a convolution for a kernel specification, see :class:`PreActResNet`."""
    if kernel == "adaptive":
        return AdaptiveConv2d(in_channels, out_channels, stride=stride, bias=False)
    sizes = [kernel] if isinstance(kernel, int) else list(kernel)
    # Distribute the output channels evenly over the filter sizes.
    splits = torch.arange(out_channels).tensor_split(len(sizes))
    channel_sizes = [k for k, split in zip(sizes, splits) for _ in split]
    conv = MultiKernelConv2d(in_channels, channel_sizes, stride, bias=False)
    for path in conv.paths:
        nn.init.kaiming_normal_(path.weight, nonlinearity="relu")
    return conv


class PreActBlock(nn.Module):
    """Pre-activation residual block with a parameter-free shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int, kernel: Kernel):
        super().__init__()
        self.stride = stride
        self.extra_channels = out_channels - in_channels
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = make_conv(in_channels, out_channels, stride, kernel)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = make_conv(out_channels, out_channels, 1, kernel)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        shortcut = x[:, :, :: self.stride, :: self.stride]
        return out + F.pad(shortcut, (0, 0, 0, 0, 0, self.extra_channels))


class PreActResNet(nn.Module):
    """CIFAR ResNet used in the depth and width analyses of the paper.

    Args:
        depth: Number of layers, ``6n + 2`` (the paper uses 20, 32, 44, 56 and 164).
        width: Channel multiplier ``k`` (the paper uses 1, 3, 5, 7 and 9).
        kernel: ``"adaptive"`` for Ada-CNN, an integer for a single-path baseline such
            as Model-3, or several integers for a multi-path baseline such as
            Model-{1, 3, 5}.
        num_classes: Number of output classes.
    """

    def __init__(
        self,
        depth: int = 20,
        width: int = 1,
        kernel: Kernel = "adaptive",
        num_classes: int = 10,
    ):
        super().__init__()
        if depth < 8 or (depth - 2) % 6 != 0:
            raise ValueError(f"depth must be 6n + 2 with n >= 1, got {depth}")
        channels = 16 * width
        self.conv = make_conv(3, channels, 1, kernel)
        blocks = []
        for stage in range(3):
            for i in range((depth - 2) // 6):
                out_channels = 16 * width * 2**stage
                stride = 2 if stage > 0 and i == 0 else 1
                blocks.append(PreActBlock(channels, out_channels, stride, kernel))
                channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(channels)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.blocks(self.conv(x))
        x = F.relu(self.bn(x)).mean(dim=(2, 3))
        return self.fc(x)

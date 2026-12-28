"""Pre-activation ResNets with adaptive or fixed filter sizes."""

from typing import Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import AdaptiveConv2d, MultiKernelConv2d

Kernel = Union[str, int, Sequence[int]]


def make_conv(
    in_channels: int, out_channels: int, stride: int, kernel: Kernel, canvas_size: int = 5
) -> nn.Module:
    """Create a convolution for a kernel specification, see :class:`PreActResNet`."""
    if kernel == "adaptive":
        return AdaptiveConv2d(in_channels, out_channels, canvas_size, stride, bias=False)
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


def make_stages(
    stage_channels: Sequence[int], stage_blocks: Sequence[int], kernel: Kernel
) -> nn.Sequential:
    """Stack residual blocks. Every stage but the first halves the resolution."""
    blocks = []
    in_channels = stage_channels[0]
    for stage, (out_channels, num_blocks) in enumerate(zip(stage_channels, stage_blocks)):
        for i in range(num_blocks):
            stride = 2 if stage > 0 and i == 0 else 1
            blocks.append(PreActBlock(in_channels, out_channels, stride, kernel))
            in_channels = out_channels
    return nn.Sequential(*blocks)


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
        channels = [16 * width, 32 * width, 64 * width]
        self.conv = make_conv(3, channels[0], 1, kernel)
        self.blocks = make_stages(channels, [(depth - 2) // 6] * 3, kernel)
        self.bn = nn.BatchNorm2d(channels[-1])
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.blocks(self.conv(x))
        x = F.relu(self.bn(x)).mean(dim=(2, 3))
        return self.fc(x)


class ImageNetPreActResNet(nn.Module):
    """ImageNet ResNet used in the large-scale experiments of the paper.

    The first layer of Ada-CNN learns filter sizes up to 7x7, all other layers up to
    5x5. The baselines use the standard 7x7 filters in the first layer.

    Args:
        depth: Number of layers, 18 or 34.
        kernel: Filter sizes, see :class:`PreActResNet`.
        num_classes: Number of output classes.
    """

    STAGE_BLOCKS = {18: (2, 2, 2, 2), 34: (3, 4, 6, 3)}

    def __init__(self, depth: int = 18, kernel: Kernel = "adaptive", num_classes: int = 1000):
        super().__init__()
        if depth not in self.STAGE_BLOCKS:
            raise ValueError(f"depth must be one of {list(self.STAGE_BLOCKS)}, got {depth}")
        stem_kernel = "adaptive" if kernel == "adaptive" else 7
        self.stem = nn.Sequential(
            make_conv(3, 64, 2, stem_kernel, canvas_size=7),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.blocks = make_stages((64, 128, 256, 512), self.STAGE_BLOCKS[depth], kernel)
        self.bn = nn.BatchNorm2d(512)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.blocks(self.stem(x))
        x = F.relu(self.bn(x)).mean(dim=(2, 3))
        return self.fc(x)

"""Convolutions whose filter sizes are learned by backpropagation."""

import copy
import math
from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Geometric mean of the inverse (approximated) mask over radii in [0, 4], Sec. 5.1.
INITIAL_SCALE = 3.289


def filter_mask(radius: Tensor, scale: Tensor, canvas_size: int) -> Tensor:
    """Build the differentiable mask of Eq. 7.

    A filter with radius ``r`` keeps every canvas position closer to the center
    than ``floor(|r|)``. The ring at distance ``floor(|r|)`` is weighted by the
    fractional part of ``|r|``, which is what makes the filter size trainable.

    Args:
        radius: Filter radii, one per output channel, of shape ``(C,)``.
        scale: Scalar tensor shared by all channels.
        canvas_size: Side length of the canvas, i.e. the largest filter size.

    Returns:
        Mask of shape ``(C, 1, canvas_size, canvas_size)``.
    """
    half = canvas_size // 2
    offset = torch.arange(-half, half + 1, device=radius.device).abs()
    distance = torch.maximum(offset[:, None], offset[None, :])

    r = radius.abs().view(-1, 1, 1, 1)
    r_floor = r.detach().floor()
    kernel_size = (2 * r_floor - 1).clamp(1, canvas_size)

    interior = (distance < r_floor).to(r.dtype)
    boundary = (distance == r_floor).to(r.dtype)
    return scale.abs() / kernel_size * (interior + boundary * (r - r_floor))


class AdaptiveConv2d(nn.Module):
    """2D convolution that learns the filter size of each output channel.

    Every filter lives on a ``canvas_size x canvas_size`` canvas and is multiplied
    by a mask parameterized by a per-channel ``radius`` and a per-layer ``scale``.
    The input is padded such that the output has spatial size ``ceil(input / stride)``.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        canvas_size: Largest filter size that can be learned. Must be odd.
        stride: Stride of the convolution.
        bias: Whether to add a learnable bias.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        canvas_size: int = 5,
        stride: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        if canvas_size < 1 or canvas_size % 2 == 0:
            raise ValueError(f"canvas_size must be a positive odd number, got {canvas_size}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.canvas_size = canvas_size
        self.stride = stride

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, canvas_size, canvas_size))
        self.radius = nn.Parameter(torch.empty(out_channels))
        self.scale = nn.Parameter(torch.empty(()))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # The paper draws the radii from N(2, 0.01), read here as variance 0.01.
        nn.init.normal_(self.radius, mean=2.0, std=0.1)
        nn.init.constant_(self.scale, INITIAL_SCALE)
        # He initialization divided by the mask value |s| / k. The mask provides the
        # 1 / k factor, so the standard deviation does not depend on the filter size.
        nn.init.normal_(self.weight, std=math.sqrt(2 / self.in_channels) / INITIAL_SCALE)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def masked_weight(self) -> Tensor:
        """Return the effective filters, i.e. the weights multiplied by the mask."""
        return self.weight * filter_mask(self.radius, self.scale, self.canvas_size)

    @torch.no_grad()
    def kernel_sizes(self) -> List[int]:
        """Return the size of the region kept by the mask for each output channel."""
        sizes = 2 * self.radius.abs().ceil() - 1
        return sizes.clamp(1, self.canvas_size).int().tolist()

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(x, self.masked_weight(), self.bias, self.stride, self.canvas_size // 2)

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, canvas_size={self.canvas_size}, "
            f"stride={self.stride}, bias={self.bias is not None}"
        )


class MultiKernelConv2d(nn.Module):
    """2D convolution with a fixed, individually chosen filter size per output channel.

    Args:
        in_channels: Number of input channels.
        kernel_sizes: Odd filter size of each output channel.
        stride: Stride of the convolution.
        bias: Whether to add a learnable bias.
    """

    def __init__(
        self, in_channels: int, kernel_sizes: Sequence[int], stride: int = 1, bias: bool = True
    ):
        super().__init__()
        sizes = torch.as_tensor(kernel_sizes)
        self.paths = nn.ModuleList(
            nn.Conv2d(in_channels, int((sizes == k).sum()), k, stride, k // 2, bias=bias)
            for k in sizes.unique().tolist()
        )
        # The paths are concatenated by filter size; this restores the channel order.
        self.register_buffer("order", sizes.argsort(stable=True).argsort())

    @classmethod
    @torch.no_grad()
    def from_adaptive(cls, conv: AdaptiveConv2d) -> "MultiKernelConv2d":
        """Crop the learned filters of ``conv`` and drop everything outside the mask."""
        sizes = conv.kernel_sizes()
        static = cls(conv.in_channels, sizes, conv.stride, conv.bias is not None)
        static.to(conv.weight.device, conv.weight.dtype)
        weight = conv.masked_weight()
        for path in static.paths:
            k = path.kernel_size[0]
            channels = [c for c, size in enumerate(sizes) if size == k]
            crop = slice((conv.canvas_size - k) // 2, (conv.canvas_size + k) // 2)
            path.weight.copy_(weight[channels][:, :, crop, crop])
            if conv.bias is not None:
                path.bias.copy_(conv.bias[channels])
        return static.train(conv.training)

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([path(x) for path in self.paths], dim=1)[:, self.order]


def to_static(model: nn.Module) -> nn.Module:
    """Return a copy of ``model`` with all adaptive layers replaced by static ones.

    The copy computes the same function without masks or unused weights.
    """
    if isinstance(model, AdaptiveConv2d):
        return MultiKernelConv2d.from_adaptive(model)
    model = copy.deepcopy(model)
    for module in list(model.modules()):
        for name, child in module.named_children():
            if isinstance(child, AdaptiveConv2d):
                setattr(module, name, MultiKernelConv2d.from_adaptive(child))
    return model

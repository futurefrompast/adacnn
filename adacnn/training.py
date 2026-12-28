"""Helpers for optimizing networks that contain :class:`AdaptiveConv2d` layers."""

from typing import Dict, Iterable, List

import torch
from torch import Tensor, nn

from .layers import AdaptiveConv2d


def adaptive_layers(model: nn.Module) -> List[AdaptiveConv2d]:
    """Return all adaptive layers of ``model``."""
    return [m for m in model.modules() if isinstance(m, AdaptiveConv2d)]


def filter_size_table(model: nn.Module) -> str:
    """Format the number of filters of each size per layer, as in Table 3 of the paper."""
    layers = adaptive_layers(model)
    sizes = range(1, max(layer.canvas_size for layer in layers) + 1, 2)
    rows = ["Layer " + " ".join(f"{f'{k}x{k}':>5}" for k in sizes) + "  Total"]
    for i, layer in enumerate(layers, start=1):
        learned = layer.kernel_sizes()
        counts = " ".join(f"{learned.count(k):>5}" for k in sizes)
        rows.append(f"{i:>5} {counts} {len(learned):>6}")
    return "\n".join(rows)


def param_groups(
    model: nn.Module, lr: float = 0.1, radius_lr: float = 0.01, scale_lr: float = 0.0001
) -> List[Dict]:
    """Split the parameters of ``model`` into optimizer groups with the paper's learning rates."""
    layers = adaptive_layers(model)
    radii = [layer.radius for layer in layers]
    scales = [layer.scale for layer in layers]
    mask_ids = {id(p) for p in radii + scales}
    others = [p for p in model.parameters() if id(p) not in mask_ids]
    groups = [
        {"params": others, "lr": lr},
        {"params": radii, "lr": radius_lr},
        {"params": scales, "lr": scale_lr},
    ]
    return [group for group in groups if group["params"]]


@torch.no_grad()
def normalize_mask_grads(model: nn.Module, eps: float = 1e-12) -> None:
    """Scale the radius and scale gradients of each layer to unit L2 norm, in place.

    Call this between ``loss.backward()`` and ``optimizer.step()``. With a gradient
    scaler, call it after ``scaler.unscale_(optimizer)``.
    """
    for layer in adaptive_layers(model):
        for param in (layer.radius, layer.scale):
            if param.grad is not None:
                param.grad.div_(param.grad.norm() + eps)


def path_regularizer(layers: Iterable[AdaptiveConv2d], g: float = 1.0) -> Tensor:
    """Squared path regularizer (Eq. 13) over consecutive adaptive layers.

    Penalizes the deviation from ``g`` of the product of mask magnitudes along every
    path of feature maps. The magnitude of a channel is approximated by
    ``|s| / (2|r| + 1)``.
    """
    squared, linear, num_paths = 1.0, 1.0, 1
    for layer in layers:
        magnitude = layer.scale.abs() / (2 * layer.radius.abs() + 1)
        squared = squared * magnitude.square().sum()
        linear = linear * magnitude.sum()
        num_paths *= layer.out_channels
    return squared - 2 * g * linear + g**2 * num_paths

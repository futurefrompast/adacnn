import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from adacnn import (
    AdaptiveConv2d,
    ImageNetPreActResNet,
    PreActResNet,
    adaptive_layers,
    filter_size_table,
    normalize_mask_grads,
    param_groups,
    path_regularizer,
    to_static,
)


def test_path_regularizer_matches_enumeration():
    """The factorized form (Eq. 13) equals the sum over all paths (Eq. 12)."""
    torch.manual_seed(0)
    layers = [AdaptiveConv2d(3, c).double() for c in (2, 3, 4)]
    magnitudes = [(x.scale.abs() / (2 * x.radius.abs() + 1)).tolist() for x in layers]
    expected = sum((math.prod(path) - 0.7) ** 2 for path in itertools.product(*magnitudes))
    assert path_regularizer(layers, g=0.7).item() == pytest.approx(expected)


def test_param_groups_cover_every_parameter_once():
    model = PreActResNet(depth=8)
    groups = param_groups(model, lr=0.1, radius_lr=0.01, scale_lr=0.0001)
    grouped = [id(p) for group in groups for p in group["params"]]
    assert sorted(grouped) == sorted(id(p) for p in model.parameters())
    assert [group["lr"] for group in groups] == [0.1, 0.01, 0.0001]
    assert len(param_groups(nn.Linear(2, 2))) == 1


def test_mask_gradients_have_unit_norm():
    torch.manual_seed(0)
    model = PreActResNet(depth=8)
    model(torch.randn(2, 3, 32, 32)).sum().backward()
    normalize_mask_grads(model)
    for layer in adaptive_layers(model):
        assert layer.radius.grad.norm().item() == pytest.approx(1, abs=1e-4)
        assert layer.scale.grad.abs().item() == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("kernel", ["adaptive", 3, 5, [3, 5], [1, 3, 5], [1, 3]])
def test_resnet_forward(kernel):
    model = PreActResNet(depth=8, width=2, kernel=kernel, num_classes=100)
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)


@pytest.mark.parametrize("depth", [20, 32, 44, 56, 164])
def test_resnet_layers_match_paper(depth):
    """Tables 1-5 of the supplementary material list depth - 1 adaptive layers."""
    layers = adaptive_layers(PreActResNet(depth=depth))
    n = (depth - 2) // 6
    assert len(layers) == depth - 1
    expected = [16] * (2 * n + 1) + [32] * 2 * n + [64] * 2 * n
    assert [layer.out_channels for layer in layers] == expected


@pytest.mark.parametrize("depth, blocks", [(18, (2, 2, 2, 2)), (34, (3, 4, 6, 3))])
def test_imagenet_resnet_layers_match_paper(depth, blocks):
    """Table 10 of the supplementary material."""
    layers = adaptive_layers(ImageNetPreActResNet(depth=depth))
    expected = [64]
    for channels, num_blocks in zip((64, 128, 256, 512), blocks):
        expected += [channels] * 2 * num_blocks
    assert [layer.out_channels for layer in layers] == expected
    assert [layer.canvas_size for layer in layers] == [7] + [5] * (depth - 2)


@pytest.mark.parametrize("kernel", ["adaptive", 3, [1, 3, 5]])
def test_imagenet_resnet_forward(kernel):
    model = ImageNetPreActResNet(kernel=kernel, num_classes=10)
    assert model.stem(torch.randn(1, 3, 224, 224)).shape == (1, 64, 56, 56)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 10)


def test_filter_size_table():
    layers = nn.Sequential(AdaptiveConv2d(3, 4, canvas_size=7), AdaptiveConv2d(4, 2))
    layers[0].radius.data = torch.tensor([0.5, 1.5, 2.5, 3.5])
    layers[1].radius.data = torch.tensor([2.5, 2.5])
    rows = [line.split() for line in filter_size_table(layers).splitlines()]
    assert rows == [
        ["Layer", "1x1", "3x3", "5x5", "7x7", "Total"],
        ["1", "1", "1", "1", "1", "4"],
        ["2", "0", "0", "2", "0", "2"],
    ]


def test_training_updates_masks_and_static_model_agrees():
    torch.manual_seed(0)
    model = PreActResNet(depth=8)
    before = [layer.radius.detach().clone() for layer in adaptive_layers(model)]
    optimizer = torch.optim.SGD(param_groups(model), momentum=0.9, nesterov=True)
    images, labels = torch.randn(16, 3, 32, 32), torch.arange(16) % 10
    losses = []
    for _ in range(15):
        loss = F.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        normalize_mask_grads(model)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 2
    for layer, radius in zip(adaptive_layers(model), before):
        assert not torch.equal(layer.radius, radius)

    model.eval()
    static = to_static(model)
    assert not adaptive_layers(static)
    torch.testing.assert_close(static(images), model(images), atol=1e-4, rtol=1e-4)

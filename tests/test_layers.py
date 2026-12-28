import math

import pytest
import torch
from torch import nn

from adaptive_conv import AdaptiveConv2d, MultiKernelConv2d, filter_mask, to_static


def reference_mask(r, s, canvas_size):
    """Element-by-element transcription of Eq. 7."""
    half = canvas_size // 2
    r_floor = math.floor(abs(r))
    d_r = abs(r) - r_floor
    k = 1 if r_floor == 0 else 2 * r_floor - 1
    mask = torch.zeros(canvas_size, canvas_size, dtype=torch.float64)
    for a in range(-half, half + 1):
        for b in range(-half, half + 1):
            distance = max(abs(a), abs(b))
            if distance < r_floor:
                mask[a + half, b + half] = abs(s) / k
            elif distance == r_floor:
                mask[a + half, b + half] = abs(s) / k * d_r
    return mask


@pytest.mark.parametrize("r", [0.0, 0.4, 1.0, 1.5, 2.0, 2.25, -2.25, 2.99, 3.0, 3.7])
@pytest.mark.parametrize("s", [3.289, -0.5])
def test_mask_matches_paper(r, s):
    radius = torch.tensor([r], dtype=torch.float64)
    mask = filter_mask(radius, torch.tensor(s, dtype=torch.float64), 5)
    torch.testing.assert_close(mask[0, 0], reference_mask(r, s, 5))


def test_radius_beyond_canvas_keeps_full_canvas():
    mask = filter_mask(torch.tensor([10.0]), torch.tensor(1.0), 5)
    torch.testing.assert_close(mask, torch.full((1, 1, 5, 5), 1 / 5))


@pytest.mark.parametrize("r", [0.4, 1.5, -1.5, 2.25])
def test_radius_gradient_matches_paper(r):
    """Eq. 8: only the boundary ring has a gradient, equal to sign(r) |s| / k."""
    s = 2.0
    radius = torch.tensor([r], dtype=torch.float64)
    jacobian = torch.autograd.functional.jacobian(
        lambda x: filter_mask(x, torch.tensor(s, dtype=torch.float64), 5)[0, 0], radius
    )[..., 0]
    r_floor = math.floor(abs(r))
    offset = torch.arange(-2, 3).abs()
    distance = torch.maximum(offset[:, None], offset[None, :])
    expected = (distance == r_floor).double() * math.copysign(s / max(2 * r_floor - 1, 1), r)
    torch.testing.assert_close(jacobian, expected)


def test_initialization_preserves_variance():
    """Eq. 1 with the ReLU gain: Var[w] = 2 / (k^2 c_in) for the masked weights."""
    torch.manual_seed(0)
    conv = AdaptiveConv2d(64, 512)
    nn.init.constant_(conv.radius, 2.0)
    variance = conv.masked_weight()[:, :, 1:4, 1:4].var().item()
    assert variance == pytest.approx(2 / (3**2 * 64), rel=0.02)


def test_even_canvas_is_rejected():
    with pytest.raises(ValueError):
        AdaptiveConv2d(3, 8, canvas_size=4)


def test_kernel_sizes():
    conv = AdaptiveConv2d(3, 7)
    conv.radius.data = torch.tensor([0.0, 0.5, 1.0, 1.1, 2.0, -2.1, 9.0])
    assert conv.kernel_sizes() == [1, 1, 1, 3, 3, 5, 5]


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("bias", [True, False])
def test_static_conversion_is_exact(stride, bias):
    torch.manual_seed(0)
    conv = AdaptiveConv2d(4, 32, canvas_size=7, stride=stride, bias=bias).double()
    nn.init.uniform_(conv.radius, -4.5, 4.5)
    if bias:
        nn.init.normal_(conv.bias)
    static = to_static(nn.Sequential(conv))
    assert isinstance(static[0], MultiKernelConv2d)
    assert {path.kernel_size[0] for path in static[0].paths} == {1, 3, 5, 7}
    for size in (15, 16):
        x = torch.randn(2, 4, size, size, dtype=torch.float64)
        torch.testing.assert_close(static(x), conv(x))

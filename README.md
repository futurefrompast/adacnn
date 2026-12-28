<div align="center">

# Learning Receptive Field Size by Learning Filter Size

**WACV 2019**

Yekang Lee<sup>1</sup> &nbsp; Heechul Jung<sup>1</sup> &nbsp; Dongyoon Han<sup>2</sup> &nbsp; Kyungsu Kim<sup>3</sup> &nbsp; Junmo Kim<sup>1</sup>

<sup>1</sup>KAIST &nbsp; <sup>2</sup>Clova AI Research, NAVER Corp. &nbsp; <sup>3</sup>Samsung Research

[![Paper](https://img.shields.io/badge/WACV_2019-Paper-1757ac)](https://doi.org/10.1109/WACV.2019.00133)
[![Python](https://img.shields.io/badge/Python-3.9+-3776ab?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<!-- Add next to the badges above once the arXiv ID is known:
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b)](https://arxiv.org/abs/XXXX.XXXXX)
-->

<img src="assets/teaser.png" width="780" alt="Objects of different sizes in a room and the network depth expected to recognize each">

<em>Objects of different sizes are recognized at different depths, because each layer of a
single-path network sees only one receptive field size.</em>

</div>

This is the PyTorch implementation of **Ada-CNN**, which learns the filter size of every channel
together with the weights.

- **One training run.** Filter sizes are learned by ordinary backpropagation, without an outer
  search loop.
- **Mixed filter sizes.** Each layer finds its own mix of 1×1, 3×3 and 5×5 filters.
- **Easy to use.** `AdaptiveConv2d` replaces a "same"-padded `nn.Conv2d`.
- **No masks at test time.** `to_static` crops the learned filters into ordinary convolutions.

> [!NOTE]
> The experiments in the paper were run with a Caffe implementation. This repository is a
> reimplementation, and the paper's accuracies have not been reproduced with it yet.

## Method

<div align="center">
<img src="assets/mask.png" width="820" alt="Fractional convolution and the differentiable masks for r at least 1 and r below 1">
</div>

Filter sizes are discrete, so they cannot be optimized by gradient descent directly. Ada-CNN
places each filter on a large *canvas* and multiplies it by a mask that depends on a continuous
radius *r*. When *r* ≥ 1, the mask value at position (*a*, *b*), measured from the center, is

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mask-equation-dark.svg">
  <img src="assets/mask-equation-light.svg" alt="M(a, b) = |s| / floor(k) if d < floor(|r|), |s| / floor(k) * D_r if d = floor(|r|), and 0 otherwise, where d = max(|a|, |b|)">
</picture>
</div>

The outer ring is weighted by the fractional part *D<sub>r</sub>*, which gives *r* a gradient: a
filter grows when a stronger ring lowers the loss and shrinks otherwise. The factor 1/⌊*k*⌋ keeps
the variance of the signal stable while the size changes. The radius *r* is learned per channel
and the scale *s* per layer.

## Installation

```bash
git clone https://github.com/futurefrompast/adacnn.git
cd adacnn
pip install -e ".[train]"
```

Requires Python 3.9+ and PyTorch 2.0+. `torchvision` is only needed for the training
scripts.

## Usage

Use `AdaptiveConv2d` in place of a "same"-padded `nn.Conv2d`:

```python
import torch
from torch import nn
from adacnn import AdaptiveConv2d, normalize_mask_grads, param_groups, to_static

model = nn.Sequential(
    AdaptiveConv2d(3, 64, canvas_size=5, bias=False),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    AdaptiveConv2d(64, 128, canvas_size=5, stride=2, bias=False),
)

# The radii and scales have their own learning rates.
optimizer = torch.optim.SGD(
    param_groups(model, lr=0.1, radius_lr=0.01, scale_lr=0.0001), momentum=0.9, nesterov=True
)

loss = model(torch.randn(8, 3, 32, 32)).square().mean()
loss.backward()
normalize_mask_grads(model)  # after backward(), before step()
optimizer.step()

print(model[0].kernel_sizes())  # learned filter size of each channel

# For inference: crop the filters and remove the masks. The outputs are the same.
static_model = to_static(model.eval())
```

With mixed precision, call `scaler.unscale_(optimizer)` before `normalize_mask_grads(model)`.

## Training on CIFAR-10/100

The dataset is downloaded to `data/` on the first run.

```bash
# Ada-CNN, 20 layers
python train.py --dataset cifar100 --depth 20 --output runs/ada-20

# Ada-CNN with the path regularizer
python train.py --dataset cifar100 --depth 20 --path-reg 1e-6 --output runs/ada-20-path

# Baselines: Model-3 and Model-{1,3,5}
python train.py --dataset cifar100 --depth 20 --kernel 3 --output runs/model-3
python train.py --dataset cifar100 --depth 20 --kernel 1,3,5 --output runs/model-135

# Wider network (k = 3)
python train.py --dataset cifar100 --depth 20 --width 3 --output runs/ada-20-k3
```

The defaults follow the paper: 96k iterations with batch size 128, Nesterov momentum, and a
learning rate of 0.1 that is divided by 10 after 64k and 80k iterations. At the end, the script
prints the learned filter sizes per layer and evaluates the static network.

## Training on ImageNet

Arrange the images in one folder per class:

```
imagenet/
├── train/n01440764/*.JPEG
└── val/n01440764/*.JPEG
```

```bash
# Ada-CNN, 18 layers, 8 GPUs
torchrun --nproc_per_node=8 train_imagenet.py --data-dir /path/to/imagenet --depth 18 --output runs/imagenet-18

# Baseline: Model-3 with 34 layers
torchrun --nproc_per_node=8 train_imagenet.py --data-dir /path/to/imagenet --depth 34 --kernel 3 --output runs/imagenet-34-model3

# Single GPU
python train_imagenet.py --data-dir /path/to/imagenet --depth 18

# Continue an interrupted run
torchrun --nproc_per_node=8 train_imagenet.py --data-dir /path/to/imagenet --depth 18 --output runs/imagenet-18 --resume runs/imagenet-18/last.pt
```

The defaults follow the paper: 750k iterations with a total batch size of 128, and a learning
rate of 0.1 that is divided by 10 after 300k, 450k and 600k iterations. Training uses scale
jittering (shorter side 256 to 480), 224×224 crops, flips and PCA color augmentation. Evaluation
uses a single 320×320 center crop. The first layer of Ada-CNN learns filter sizes up to 7×7.

## Loading a checkpoint

Both scripts save `last.pt` in the output folder after every evaluation:

```python
import torch
from adacnn import PreActResNet, filter_size_table, to_static

model = PreActResNet(depth=20, num_classes=100)  # or ImageNetPreActResNet(depth=18)
model.load_state_dict(torch.load("runs/ada-20/last.pt", map_location="cpu")["model"])

print(filter_size_table(model))  # learned filter sizes per layer
static_model = to_static(model.eval())
```

## Results reported in the paper

All numbers in this section come from the original Caffe implementation. Models are compared at
equal depth and number of channels, not at equal parameter count.

**CIFAR-100**, test error (%) by depth:

| Model         |    20 |    32 |    44 |    56 |   164 |
|---------------|------:|------:|------:|------:|------:|
| Model-3       | 31.80 | 29.21 | 28.62 | 28.00 | 25.85 |
| Model-5       | 32.11 | 30.94 | 29.61 | 29.19 | 28.20 |
| Model-{3,5}   | 31.52 | 30.21 | 28.89 | 28.51 | 26.25 |
| Model-{1,3,5} | 31.81 | 30.20 | 29.32 | 28.47 | 26.31 |
| Model-{1,3}   | 32.54 | 30.05 | 28.53 | 28.11 | 26.13 |
| **Ada-CNN**   | **31.08** | **29.20** | **28.06** | **27.54** | **25.79** |

<details>
<summary><b>CIFAR-10</b>, test error (%) by depth</summary>

| Model         |   20 |   32 |   44 |   56 |  164 |
|---------------|-----:|-----:|-----:|-----:|-----:|
| Model-3       | 7.76 | 6.82 | **5.95** | **5.92** | 5.44 |
| Model-5       | 8.08 | 7.23 | 7.00 | 6.79 | 6.28 |
| Model-{3,5}   | 7.66 | 6.64 | 6.75 | 6.25 | 5.50 |
| Model-{1,3,5} | 7.87 | 6.85 | 6.70 | 6.81 | 5.44 |
| Model-{1,3}   | 8.30 | 7.13 | 6.59 | 6.42 | 5.50 |
| **Ada-CNN**   | **7.17** | **6.34** | 6.03 | **5.92** | **5.34** |

</details>

<details>
<summary><b>ImageNet</b>, validation error (%) and loss curves</summary>

| Model         | 18 layers, top-1 | top-5 | 34 layers, top-1 | top-5 |
|---------------|------:|------:|------:|------:|
| Model-3       | 28.90 |  9.80 | 25.62 | **7.88** |
| Model-5       | 28.86 |  9.91 | 26.70 |  8.96 |
| Model-{3,5}   | 28.32 | **9.77** | 26.01 |  8.25 |
| Model-{1,3,5} | 29.08 | 10.18 | 26.12 |  8.37 |
| Model-{1,3}   | 30.48 | 10.83 | 26.48 |  8.37 |
| **Ada-CNN**   | **28.22** |  9.79 | **25.61** |  7.96 |

<div align="center">
<img src="assets/imagenet_loss.png" width="520" alt="Training and validation losses of 18-layer models on ImageNet">
</div>

</details>

<details>
<summary><b>Transfer learning</b>, test accuracy (%) of 18-layer models pre-trained on ImageNet</summary>

| Model         | Flower-102 | Stanford Dogs | Food-101 |
|---------------|------:|------:|------:|
| Model-3       | 87.40 | 77.62 | 83.08 |
| Model-5       | 88.63 | 76.71 | 81.89 |
| Model-{3,5}   | 89.40 | 77.35 | 82.83 |
| Model-{1,3,5} | 87.48 | 77.44 | 82.75 |
| Model-{1,3}   | 88.75 | 76.78 | 82.46 |
| **Ada-CNN**   | **89.80** | **78.15** | **83.26** |

</details>

## Implementation notes

The code follows the paper. Where the text leaves room for interpretation:

- **Mask boundary.** The boundary in Eq. 7 is the full square ring at distance `floor(|r|)`
  from the center, as drawn in Fig. 2(b).
- **Radius initialization.** `N(2, 0.01)` is read as variance 0.01, i.e. a standard deviation
  of 0.1.
- **Filter sizes.** The size reported for a channel is the region where the mask is non-zero,
  so `2 < |r| <= 3` counts as 5×5.
- **Radii beyond the canvas.** The normalization `1 / k` uses at most the canvas size.
- **CIFAR augmentation.** 4-pixel zero padding, random crop and horizontal flip.
- **ImageNet.** The batch size of 128 is the total over all GPUs, which gives 75 epochs. The
  baselines use a standard 7×7 first layer.

The bottleneck baseline and the fine-grained experiments are not included.

## Tests

```bash
pip install -e ".[train,dev]"
pytest
```

The tests check the mask and its gradient against Eqs. 7 and 8, the path regularizer against
explicit enumeration of all paths, and the equivalence of adaptive and static networks.

## Citation

```bibtex
@inproceedings{lee2019learning,
  title     = {Learning Receptive Field Size by Learning Filter Size},
  author    = {Lee, Yekang and Jung, Heechul and Han, Dongyoon and Kim, Kyungsu and Kim, Junmo},
  booktitle = {IEEE Winter Conference on Applications of Computer Vision (WACV)},
  pages     = {1203--1212},
  year      = {2019},
  doi       = {10.1109/WACV.2019.00133}
}
```

## License

The code is released under the [MIT License](LICENSE). The PNG figures in `assets/` are from the
paper, © 2019 IEEE, and are not covered by it.

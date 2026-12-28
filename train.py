"""Train Ada-CNN or a fixed-kernel baseline on CIFAR-10/100."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from adaptive_conv import (
    PreActResNet,
    adaptive_layers,
    normalize_mask_grads,
    param_groups,
    path_regularizer,
    to_static,
)

DATASETS = {
    # class, number of classes, channel means, channel standard deviations
    "cifar10": (datasets.CIFAR10, 10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": (datasets.CIFAR100, 100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--dataset", choices=DATASETS, default="cifar10")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", type=Path, default=Path("runs/ada-cnn"))
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument(
        "--kernel", default="adaptive", help='"adaptive", or fixed sizes such as "3" or "1,3,5"'
    )
    parser.add_argument("--iterations", type=int, default=96_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--radius-lr", type=float, default=0.01)
    parser.add_argument("--scale-lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument(
        "--path-reg", type=float, default=0.0, help="path regularizer weight (paper: 1e-6)"
    )
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def make_loaders(args):
    dataset, num_classes, mean, std = DATASETS[args.dataset]
    normalize = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    augment = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    train_set = dataset(
        args.data_dir, train=True, download=True, transform=transforms.Compose(augment + normalize)
    )
    test_set = dataset(
        args.data_dir, train=False, download=True, transform=transforms.Compose(normalize)
    )
    options = {"num_workers": args.workers, "pin_memory": args.device.startswith("cuda")}
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True, **options)
    test_loader = DataLoader(test_set, 500, **options)
    return train_loader, test_loader, num_classes


def cycle(loader):
    while True:
        yield from loader


@torch.no_grad()
def evaluate(model, loader, device):
    """Return the classification error in percent."""
    model.eval()
    correct = 0
    for images, labels in loader:
        predictions = model(images.to(device)).argmax(dim=1)
        correct += (predictions == labels.to(device)).sum().item()
    model.train()
    return 100 * (1 - correct / len(loader.dataset))


def print_filter_sizes(model):
    """Print the learned structure in the format of Table 3."""
    print(f"{'Layer':>5} {'1x1':>5} {'3x3':>5} {'5x5':>5} {'Total':>6}")
    for i, layer in enumerate(adaptive_layers(model), start=1):
        sizes = layer.kernel_sizes()
        counts = " ".join(f"{sizes.count(k):>5}" for k in (1, 3, 5))
        print(f"{i:>5} {counts} {len(sizes):>6}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, num_classes = make_loaders(args)
    adaptive = args.kernel == "adaptive"
    kernel = "adaptive" if adaptive else [int(k) for k in args.kernel.split(",")]
    model = PreActResNet(args.depth, args.width, kernel, num_classes).to(args.device)

    optimizer = torch.optim.SGD(
        param_groups(model, args.lr, args.radius_lr, args.scale_lr),
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    # Drops after 64k and 80k of 96k iterations.
    milestones = [args.iterations * 2 // 3, args.iterations * 5 // 6]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)

    start = time.time()
    batches = cycle(train_loader)
    for iteration in range(1, args.iterations + 1):
        images, labels = next(batches)
        logits = model(images.to(args.device, non_blocking=True))
        loss = F.cross_entropy(logits, labels.to(args.device, non_blocking=True))
        objective = loss
        if adaptive and args.path_reg > 0:
            penalty = sum(path_regularizer([b.conv1, b.conv2]) for b in model.blocks)
            objective = loss + args.path_reg * penalty

        optimizer.zero_grad()
        objective.backward()
        normalize_mask_grads(model)
        optimizer.step()
        scheduler.step()

        if iteration % 100 == 0:
            print(f"iter {iteration}  loss {loss.item():.4f}  time {time.time() - start:.0f}s")
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            error = evaluate(model, test_loader, args.device)
            print(f"iter {iteration}  test error {error:.2f}%")
            checkpoint = {"model": model.state_dict(), "args": vars(args), "test_error": error}
            torch.save(checkpoint, args.output / "last.pt")

    if adaptive:
        print_filter_sizes(model)
        static = to_static(model)
        print(
            f"static network: test error {evaluate(static, test_loader, args.device):.2f}%, "
            f"{count_parameters(static):,} parameters (canvas: {count_parameters(model):,})"
        )


if __name__ == "__main__":
    main()

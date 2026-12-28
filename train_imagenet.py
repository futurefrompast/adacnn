"""Train Ada-CNN or a fixed-kernel baseline on ImageNet, on one or several GPUs."""

import argparse
import itertools
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import datasets, transforms
from torchvision.transforms.functional import resize

from adacnn import (
    ImageNetPreActResNet,
    filter_size_table,
    normalize_mask_grads,
    param_groups,
    to_static,
)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data-dir", required=True, help="folder with train/ and val/")
    parser.add_argument("--output", default="runs/imagenet")
    parser.add_argument("--resume", help="checkpoint to continue from")
    parser.add_argument("--depth", type=int, choices=(18, 34), default=18)
    parser.add_argument(
        "--kernel", default="adaptive", help='"adaptive", or fixed sizes such as "3" or "1,3,5"'
    )
    parser.add_argument("--iterations", type=int, default=750_000)
    parser.add_argument("--batch-size", type=int, default=128, help="total over all GPUs")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--radius-lr", type=float, default=0.01)
    parser.add_argument("--scale-lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8, help="data loading workers per GPU")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


class RandomShortSide:
    """Resize the shorter side of an image to a random length."""

    def __init__(self, low, high):
        self.low, self.high = low, high

    def __call__(self, image):
        return resize(image, int(torch.randint(self.low, self.high + 1, ())))


class Lighting:
    """PCA color augmentation of AlexNet for images in [0, 1]."""

    EIGENVALUES = torch.tensor([0.2175, 0.0188, 0.0045])
    EIGENVECTORS = torch.tensor(
        [[-0.5675, 0.7192, 0.4009], [-0.5808, -0.0045, -0.8140], [-0.5836, -0.6948, 0.4203]]
    )

    def __call__(self, image):
        shift = self.EIGENVECTORS @ (0.1 * torch.randn(3) * self.EIGENVALUES)
        return image + shift.view(3, 1, 1)


def make_loaders(args, rank, world_size):
    root = Path(args.data_dir)
    train_set = datasets.ImageFolder(
        root / "train",
        transforms.Compose(
            [
                RandomShortSide(256, 480),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                Lighting(),
                transforms.Normalize(MEAN, STD),
            ]
        ),
    )
    val_set = datasets.ImageFolder(
        root / "val",
        transforms.Compose(
            [
                transforms.Resize(320),
                transforms.CenterCrop(320),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        ),
    )
    batch_size = args.batch_size // world_size
    options = {"num_workers": args.workers, "pin_memory": torch.cuda.is_available()}
    sampler = DistributedSampler(train_set, world_size, rank, seed=args.seed)
    train_loader = DataLoader(train_set, batch_size, sampler=sampler, drop_last=True, **options)
    # Every process evaluates its own part of the validation set.
    val_part = Subset(val_set, range(rank, len(val_set), world_size))
    val_loader = DataLoader(val_part, batch_size, **options)
    return train_loader, val_loader, len(train_set.classes)


def cycle(loader, start_epoch):
    for epoch in itertools.count(start_epoch):
        loader.sampler.set_epoch(epoch)
        yield from loader


@torch.no_grad()
def evaluate(model, loader, device):
    """Return the top-1 and top-5 errors in percent over all processes."""
    if dist.is_initialized():
        # The batch norm statistics differ between processes; use those of the first.
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)
    model.eval()
    counts = torch.zeros(3, device=device)
    for images, labels in loader:
        labels = labels.to(device, non_blocking=True)
        top5 = model(images.to(device, non_blocking=True)).topk(5).indices
        hits = top5 == labels[:, None]
        counts += torch.stack([hits[:, 0].sum(), hits.sum(), torch.tensor(len(labels)).to(device)])
    model.train()
    if dist.is_initialized():
        dist.all_reduce(counts)
    top1, top5, total = counts.tolist()
    return 100 * (1 - top1 / total), 100 * (1 - top5 / total)


def main():
    args = parse_args()
    # torchrun sets these variables; without it, train in a single process.
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    if args.batch_size % world_size != 0:
        raise ValueError(f"--batch-size must be divisible by the number of GPUs ({world_size})")

    def log(message):
        if rank == 0:
            print(message, flush=True)

    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, num_classes = make_loaders(args, rank, world_size)
    adaptive = args.kernel == "adaptive"
    kernel = "adaptive" if adaptive else [int(k) for k in args.kernel.split(",")]
    model = ImageNetPreActResNet(args.depth, kernel, num_classes).to(device)
    optimizer = torch.optim.SGD(
        param_groups(model, args.lr, args.radius_lr, args.scale_lr),
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    # Drops after 300k, 450k and 600k of 750k iterations.
    milestones = [args.iterations * i // 5 for i in (2, 3, 4)]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda iteration: 0.1 ** sum(iteration >= m for m in milestones)
    )

    first = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        first = checkpoint["iteration"] + 1

    network = model
    if world_size > 1:
        network = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )

    start = time.time()
    batches = cycle(train_loader, start_epoch=(first - 1) // len(train_loader))
    for iteration in range(first, args.iterations + 1):
        images, labels = next(batches)
        logits = network(images.to(device, non_blocking=True))
        loss = F.cross_entropy(logits, labels.to(device, non_blocking=True))
        optimizer.zero_grad()
        loss.backward()
        normalize_mask_grads(model)
        optimizer.step()
        scheduler.step()

        if iteration % 100 == 0:
            log(f"iter {iteration}  loss {loss.item():.4f}  time {time.time() - start:.0f}s")
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            top1, top5 = evaluate(model, val_loader, device)
            log(f"iter {iteration}  top-1 error {top1:.2f}%  top-5 error {top5:.2f}%")
            if rank == 0:
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "iteration": iteration,
                    "args": vars(args),
                }
                torch.save(checkpoint, output / "last.pt")

    if adaptive:
        log(filter_size_table(model))
        top1, top5 = evaluate(to_static(model), val_loader, device)
        log(f"static network: top-1 error {top1:.2f}%  top-5 error {top5:.2f}%")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

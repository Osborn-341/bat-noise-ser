"""CIFAR-10 loaders.

Only the two transforms the paper mentions for CIFAR-10 (random flip +
normalize) are applied.  Anything else changes the experiment and must be
recorded in ``deviations.md`` before being enabled.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

__all__ = ["CIFAR_MEAN", "CIFAR_STD", "build_loaders"]

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def build_loaders(
    root: str,
    batch_size: int = 128,
    num_workers: int = 4,
    val_size: int = 5000,
    seed: int = 0,
    download: bool = True,
    train_subset: Optional[int] = None,
    augment: bool = True,
) -> Dict[str, object]:
    """Return ``train`` / ``val`` / ``test`` loaders plus metadata.

    The 5k validation split is carved out of the 50k training set with a fixed
    seed, so the 10k test set is touched exactly once (see ``evaluate.py``).
    ``augment=False`` removes the random flip; the small-batch overfit check
    (stage 0A-3) must run with augmentation off.
    """
    train_tf = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    )

    train_full = datasets.CIFAR10(
        root, train=True, download=download, transform=train_tf if augment else eval_tf
    )
    val_full = datasets.CIFAR10(root, train=True, download=download, transform=eval_tf)
    test_set = datasets.CIFAR10(root, train=False, download=download, transform=eval_tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]

    if train_subset is not None:
        train_idx = train_idx[:train_subset]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    pin = torch.cuda.is_available()
    common = dict(num_workers=num_workers, pin_memory=pin)

    return {
        "train": DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False, **common),
        "val": DataLoader(val_set, batch_size=max(256, batch_size), shuffle=False, **common),
        "test": DataLoader(test_set, batch_size=max(256, batch_size), shuffle=False, **common),
        "num_train": len(train_set),
        "num_val": len(val_set),
        "num_test": len(test_set),
        "classes": train_full.classes,
        "val_indices": val_idx,
        "train_indices": train_idx,
    }

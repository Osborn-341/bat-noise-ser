"""CREMA-D dataset + loaders for training (stage 1, T1.7).

Cropping follows the manifest contract: training uses a random 2.5 s window
(time jitter), validation/test use the centred window.  Randomness comes from
torch's RNG so that `DataLoader` worker seeding makes runs reproducible.

SpecAugment is *not* applied here: it belongs to the mel branch inside the
model (paper eq. (1) augments `M` only), see ``ser.frontend.LogMelBranch``.
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ser.features import DEFAULT, crop_or_pad, load_wav

__all__ = ["LABELS", "CremaDataset", "make_loader", "split_frames"]

LABELS = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}


class CremaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str, train: bool, noise=None):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.train = train
        self.noise = noise  # optional NoiseMixer: applied to the evaluation crop only
        self.n = DEFAULT.n_samples

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        path = os.path.join(self.root, str(row["path"]).replace("/", os.sep))
        wav = load_wav(path, DEFAULT.sample_rate)

        info = None
        if self.train:
            if len(wav) >= self.n:
                start = int(torch.randint(0, len(wav) - self.n + 1, (1,)).item())
                clip = wav[start : start + self.n]
                info = {"start": start, "valid": self.n, "pad": 0}
            else:
                clip = np.zeros(self.n, dtype=np.float32)
                clip[: len(wav)] = wav
                info = {"start": 0, "valid": len(wav), "pad": self.n - len(wav)}
        else:
            clip, info = crop_or_pad(wav, self.n, mode="center")

        if self.noise is not None:
            clip = self.noise(clip, info, i)

        label = LABELS[str(row["emotion"])]
        return torch.from_numpy(np.ascontiguousarray(clip)).unsqueeze(0), label


def make_loader(
    df: pd.DataFrame,
    root: str,
    train: bool,
    batch_size: int = 48,
    num_workers: int = 4,
    seed: int = 0,
    noise=None,
) -> DataLoader:
    ds = CremaDataset(df, root, train=train, noise=noise)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train,
        generator=gen if train else None,
    )


def split_frames(df: pd.DataFrame, fold: dict) -> Dict[str, pd.DataFrame]:
    """Slice the index into train/val/test frames by actor for one fold."""
    out = {}
    for split in ("train", "val", "test"):
        actors = set(int(a) for a in fold[split])
        out[split] = df[df["actor"].isin(actors)].reset_index(drop=True)
    return out

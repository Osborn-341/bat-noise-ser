"""Tests for the CREMA-D dataset wrapper (stage 1, T1.7)."""

import json
import os

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ser.data import LABELS, CremaDataset, split_frames  # noqa: E402
from ser.features import DEFAULT  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "CREMA-D")
INDEX = os.path.join(ROOT, "crema_index.csv")
SPLITS = os.path.join(os.path.dirname(__file__), "..", "splits", "crema_5fold.json")

pytestmark = pytest.mark.skipif(not os.path.exists(INDEX), reason="CREMA-D not present")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(INDEX)


def test_item_shape_and_label(df):
    ds = CremaDataset(df.head(4), ROOT, train=False)
    x, y = ds[0]
    assert x.shape == (1, DEFAULT.n_samples)
    assert x.dtype == torch.float32
    assert 0 <= y < 6
    assert y == LABELS[str(df.iloc[0]["emotion"])]


def test_eval_mode_is_deterministic(df):
    ds = CremaDataset(df.head(2), ROOT, train=False)
    a, _ = ds[0]
    b, _ = ds[0]
    assert torch.equal(a, b), "evaluation crop must be the centred, deterministic one"


def test_train_mode_crop_is_random(df):
    long_clips = df[df["duration_sec"] > 3.0].head(2)
    assert len(long_clips) >= 1
    ds = CremaDataset(long_clips, ROOT, train=True)
    torch.manual_seed(0)
    a, _ = ds[0]
    changed = False
    for _ in range(5):
        b, _ = ds[0]
        if not torch.equal(a, b):
            changed = True
            break
    assert changed, "training crop should be random (time jitter)"


def test_split_frames_partition_by_actor(df):
    if not os.path.exists(SPLITS):
        pytest.skip("splits file not built")
    with open(SPLITS, "r", encoding="utf-8") as fh:
        folds = json.load(fh)["folds"]
    parts = split_frames(df, folds[0])
    assert sum(len(v) for v in parts.values()) == len(df)
    actors = {s: set(parts[s]["actor"]) for s in parts}
    assert not (actors["train"] & actors["val"])
    assert not (actors["train"] & actors["test"])
    assert not (actors["val"] & actors["test"])

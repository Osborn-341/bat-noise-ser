"""Tests for the CREMA-D speaker-disjoint split (stage 1, T1.2).

The checks are split into actor level and sample level on purpose: a sample
disjointness test does not prove speaker isolation, and vice versa.
"""

import os

import numpy as np
import pandas as pd
import pytest

from ser.splits import assign_split, build_folds, save_folds, load_folds, validate


def synthetic_df(n_actors=20, emotions=("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")):
    rows = []
    for a in range(1001, 1001 + n_actors):
        for e in emotions:
            for s in ("DFA", "IEO"):
                rows.append(
                    dict(path=f"AudioWAV/{a}_{s}_{e}_XX.wav", actor=a, sentence=s, emotion=e)
                )
    return pd.DataFrame(rows)


def test_folds_are_reproducible():
    df = synthetic_df()
    a = build_folds(df, n_folds=5, n_val_actors=3, seed=7)
    b = build_folds(df, n_folds=5, n_val_actors=3, seed=7)
    assert a == b

    c = build_folds(df, n_folds=5, n_val_actors=3, seed=8)
    assert a != c, "different seeds should produce different splits"


def test_actor_sets_are_disjoint_and_partitioned():
    df = synthetic_df()
    folds = build_folds(df, n_folds=5, n_val_actors=3, seed=0)
    report = validate(df, folds)

    all_actors = set(df["actor"])
    seen = []
    for f in folds:
        sets = {s: set(f[s]) for s in ("train", "val", "test")}
        assert not (sets["train"] & sets["val"])
        assert not (sets["train"] & sets["test"])
        assert not (sets["val"] & sets["test"])
        assert sets["train"] | sets["val"] | sets["test"] == all_actors
        seen.extend(sets["test"])
    assert len(seen) == len(all_actors)
    assert set(seen) == all_actors
    assert report["n_actors"] == len(all_actors)


def test_sample_level_partition():
    df = synthetic_df()
    folds = build_folds(df, n_folds=5, n_val_actors=3, seed=0)

    seen = []
    for f in folds:
        mask = assign_split(df, f)
        tr, va, te = set(df.loc[mask == "train", "path"]), set(df.loc[mask == "val", "path"]), set(
            df.loc[mask == "test", "path"]
        )
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert tr | va | te == set(df["path"])
        seen.extend(te)
    assert len(seen) == len(set(seen)) == len(df)


def test_every_split_has_all_classes():
    df = synthetic_df()
    folds = build_folds(df, n_folds=5, n_val_actors=3, seed=0)
    for f in folds:
        mask = assign_split(df, f)
        for split in ("train", "val", "test"):
            present = set(df.loc[mask == split, "emotion"])
            assert present == set(df["emotion"].unique())


def test_unassigned_actor_raises():
    df = synthetic_df(n_actors=10)
    folds = build_folds(df, n_folds=5, n_val_actors=2, seed=0)
    # drop training actors from one fold to simulate an unassigned actor
    folds[0]["train"] = folds[0]["train"][:-1]
    with pytest.raises(ValueError):
        assign_split(df, folds[0])


def test_bad_arguments():
    df = synthetic_df(n_actors=6)
    with pytest.raises(ValueError):
        build_folds(df, n_folds=10, n_val_actors=1)
    with pytest.raises(ValueError):
        build_folds(df, n_folds=5, n_val_actors=100)


def test_save_and_load(tmp_path):
    df = synthetic_df()
    folds = build_folds(df, n_folds=5, n_val_actors=3, seed=0)
    path = os.path.join(tmp_path, "folds.json")
    save_folds(path, folds, meta={"seed": 0})
    payload = load_folds(path)
    assert payload["meta"]["seed"] == 0
    assert payload["folds"][0]["test"] == list(folds[0]["test"])


# ---------------------------------------------------------------- real data

REAL_INDEX = os.path.join(
    os.path.dirname(__file__), "..", "data", "CREMA-D", "crema_index.csv"
)


@pytest.mark.skipif(not os.path.exists(REAL_INDEX), reason="CREMA-D index not present")
def test_real_crema_index():
    df = pd.read_csv(REAL_INDEX)
    assert len(df) == 7442
    assert df["actor"].nunique() == 91

    folds = build_folds(df, n_folds=5, n_val_actors=9, seed=0)
    report = validate(df, folds)

    assert report["n_actors"] == 91
    assert report["n_samples"] == 7442
    sizes = [f["actors"]["test"] for f in report["folds"]]
    assert sizes == sorted(sizes, reverse=True), "first folds should hold the remainder"
    assert sum(f["samples"]["test"] for f in report["folds"]) == 7442

"""Speaker-disjoint (actor-disjoint) k-fold splits for CREMA-D.

Two levels of equality are checked separately, because they are different
claims (review point 6):

* **actor level** -- no actor appears in more than one split of a fold, and
  every actor lands in exactly one outer test fold;
* **sample level** -- no sample appears twice within a fold, the three splits
  of a fold cover the index exactly, and the union of the test folds covers
  every sample exactly once.

A speaker-disjoint split cannot prevent the same *sentence* from appearing in
train and test (CREMA-D has 12 fixed sentences).  That is content overlap, not
speaker leakage; it is reported, not treated as a failure.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "build_folds",
    "assign_split",
    "class_distribution",
    "validate",
    "save_folds",
    "load_folds",
]


def build_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    n_val_actors: int = 9,
    seed: int = 0,
) -> List[Dict[str, Sequence[int]]]:
    """Return ``[{"fold": k, "train": [...], "val": [...], "test": [...]}, ...]``.

    Actors are shuffled once with ``seed``, cut into ``n_folds`` outer test
    blocks (the first blocks get the remainder, e.g. 91 -> 19/18/18/18/18),
    then ``n_val_actors`` actors are drawn from the remaining ones for
    validation.  Everything is deterministic for a given seed.
    """
    actors = sorted(int(a) for a in df["actor"].unique())
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if n_folds > len(actors):
        raise ValueError(f"n_folds={n_folds} > number of actors={len(actors)}")
    if n_val_actors < 1:
        raise ValueError("n_val_actors must be >= 1")
    if n_val_actors >= len(actors) - len(actors) // n_folds:
        raise ValueError("n_val_actors too large for the remaining actors")

    rng = np.random.default_rng(seed)
    shuffled = [actors[i] for i in rng.permutation(len(actors))]
    chunks = np.array_split(np.array(shuffled), n_folds)

    folds = []
    for k, test_block in enumerate(chunks):
        test = sorted(int(a) for a in test_block)
        remaining = [a for a in actors if a not in set(test)]
        pick = rng.choice(len(remaining), size=n_val_actors, replace=False)
        val = sorted(remaining[i] for i in np.sort(pick))
        train = [a for a in remaining if a not in set(val)]
        folds.append({"fold": k, "train": train, "val": val, "test": test})
    return folds


def assign_split(df: pd.DataFrame, fold: Dict[str, Sequence[int]]) -> pd.Series:
    """Map every row to ``train`` / ``val`` / ``test`` for one fold."""
    actor_to_split = {}
    for split in ("train", "val", "test"):
        for a in fold[split]:
            actor_to_split[int(a)] = split
    out = df["actor"].map(lambda a: actor_to_split.get(int(a)))
    if out.isna().any():
        missing = sorted(df.loc[out.isna(), "actor"].unique().tolist())
        raise ValueError(f"actors not assigned to any split: {missing}")
    return out


def class_distribution(df: pd.DataFrame, mask: pd.Series) -> Dict[str, float]:
    """Fraction of each emotion inside ``mask`` (omitted classes are absent)."""
    counts = df.loc[mask, "emotion"].value_counts(normalize=True)
    return {str(k): float(v) for k, v in counts.items()}


def validate(
    df: pd.DataFrame,
    folds: Sequence[Dict[str, Sequence[int]]],
    max_class_gap: float = 0.03,
) -> Dict[str, object]:
    """Run the actor-level and sample-level checks; raise on hard failures.

    Returns a report dict (fold sizes, class distributions, content overlap).
    """
    actors = set(int(a) for a in df["actor"].unique())
    samples = set(df["path"].tolist())
    report: Dict[str, object] = {"folds": [], "warnings": []}

    seen_test_actors: List[int] = []
    seen_test_samples: List[str] = []

    for fold in folds:
        k = fold["fold"]
        sets = {s: set(int(a) for a in fold[s]) for s in ("train", "val", "test")}

        # ---- actor level -------------------------------------------------
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and sets[a] & sets[b]:
                    raise AssertionError(f"fold {k}: actors shared by {a} and {b}")
        if sets["train"] | sets["val"] | sets["test"] != actors:
            raise AssertionError(f"fold {k}: actor union != all actors")
        seen_test_actors.extend(sorted(sets["test"]))

        # ---- sample level -------------------------------------------------
        split_of = assign_split(df, fold)
        masks = {s: split_of == s for s in ("train", "val", "test")}
        sample_sets = {s: set(df.loc[masks[s], "path"].tolist()) for s in masks}
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and sample_sets[a] & sample_sets[b]:
                    raise AssertionError(f"fold {k}: samples shared by {a} and {b}")
        if sample_sets["train"] | sample_sets["val"] | sample_sets["test"] != samples:
            raise AssertionError(f"fold {k}: sample union != full index")
        seen_test_samples.extend(sorted(sample_sets["test"]))

        # ---- class coverage ------------------------------------------------
        overall = df["emotion"].value_counts(normalize=True).to_dict()
        for s in ("train", "val", "test"):
            dist = class_distribution(df, masks[s])
            missing = set(overall) - set(dist)
            if missing:
                raise AssertionError(f"fold {k}: {s} misses classes {sorted(missing)}")
            gap = max(abs(dist[c] - overall[c]) for c in overall)
            if gap > max_class_gap:
                report["warnings"].append(
                    f"fold {k}: {s} class gap {gap:.3f} > {max_class_gap}"
                )

        report["folds"].append(
            {
                "fold": k,
                "actors": {s: len(sets[s]) for s in sets},
                "samples": {s: int(masks[s].sum()) for s in masks},
                "class_dist": {s: class_distribution(df, masks[s]) for s in masks},
            }
        )

    # ---- across folds ------------------------------------------------------
    if len(seen_test_actors) != len(actors) or len(set(seen_test_actors)) != len(actors):
        raise AssertionError("test actors across folds are not a partition of all actors")
    if len(seen_test_samples) != len(samples) or len(set(seen_test_samples)) != len(samples):
        raise AssertionError("test samples across folds are not a partition of the index")

    # content overlap (reported, not a failure)
    sentences = set(df["sentence"].unique())
    overlap = []
    for fold in folds:
        k = fold["fold"]
        split_of = assign_split(df, fold)
        tr = set(df.loc[split_of == "train", "sentence"])
        te = set(df.loc[split_of == "test", "sentence"])
        if tr & te:
            overlap.append({"fold": k, "shared_sentences": sorted(tr & te)})
    report["sentence_overlap"] = overlap
    report["n_sentences"] = len(sentences)
    report["n_actors"] = len(actors)
    report["n_samples"] = len(samples)
    return report


def save_folds(
    path: str,
    folds: Sequence[Dict[str, Sequence[int]]],
    meta: Dict[str, object] | None = None,
) -> None:
    payload = {"meta": meta or {}, "folds": [dict(f) for f in folds]}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)


def load_folds(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)

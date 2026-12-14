"""Subject-level train / test splits.

    >>> from egobrain_mini import split
    >>> split.names()
    ['5fold', 'cross_scene']
    >>> split.get()                               # the default, 'cross_scene': 34 train and 6 test subjects
    >>> split.get("5fold", fold=0)                # fold 0 is test, the other four folds train
    >>> split.side("P0012")
    'train'
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "subject_splits.json")


def _load() -> dict:
    with open(_FILE, encoding="utf-8") as f:
        return json.load(f)


def names() -> List[str]:
    return sorted(_load()["splits"])


def default() -> str:
    return _load()["default"]


def describe(name: Optional[str] = None) -> dict:
    return _load()["splits"][name or default()]


def get(name: Optional[str] = None, fold: Optional[int] = None) -> Dict[str, List[str]]:
    """{'train': [...], 'test': [...]} of subject IDs.

    ``name`` defaults to ``default()``. For a k-fold split, ``fold`` is the test fold and the other
    folds are train.
    """
    name = name or default()
    spec = describe(name)
    if "folds" in spec:
        folds = spec["folds"]
        if fold is None:
            raise ValueError(f"{name} is a {len(folds)}-fold split: pass fold=0..{len(folds) - 1}")
        k = len(folds)
        test = folds[fold % k]
        train = sorted(s for i, f in enumerate(folds) if i != fold % k for s in f)
        return {"train": train, "test": list(test)}
    if fold is not None:
        raise ValueError(f"{name} is a fixed split; do not pass fold")
    return {k: list(spec[k]) for k in ("train", "test")}


def side(subject_id: str, name: Optional[str] = None, fold: Optional[int] = None) -> str:
    """'train' or 'test' for one subject."""
    for k, subjects in get(name, fold).items():
        if subject_id in subjects:
            return k
    raise KeyError(f"{subject_id} is not in split {name or default()}")

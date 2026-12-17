"""Participant-disjoint splitters and a hard leak guard."""
from __future__ import annotations

from typing import Iterator

import numpy as np


class LeakGuard:
    """Raise ``ValueError`` when train/test participant sets overlap.

    Parameters
    ----------
    allow_leaky : bool, default False
        If True, overlap is permitted and only reported in the returned dict.
    """

    def __init__(self, allow_leaky: bool = False):
        self.allow_leaky = bool(allow_leaky)
        self.last_overlap: set = set()

    def check(self, groups, train_idx, test_idx) -> dict:
        groups = np.asarray(groups)
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)
        train_groups = set(groups[train_idx].tolist())
        test_groups = set(groups[test_idx].tolist())
        overlap = train_groups & test_groups
        self.last_overlap = overlap
        if overlap and not self.allow_leaky:
            preview = sorted(map(str, overlap))[:10]
            raise ValueError(
                f"Participant leakage detected: {len(overlap)} participant(s) appear in both "
                f"train and test ({preview}). Set allow_leaky=True only for deliberately leaky regimes."
            )
        return {"n_overlap": len(overlap), "overlap": sorted(map(str, overlap)),
                "leaky": bool(len(overlap) > 0), "allowed": bool(self.allow_leaky)}

    __call__ = check


def assert_no_group_overlap(groups_train, groups_test, allow_leaky: bool = False) -> None:
    """Convenience function variant of :class:`LeakGuard`."""
    guard = LeakGuard(allow_leaky=allow_leaky)
    gtr = np.asarray(groups_train); gte = np.asarray(groups_test)
    guard.check(np.concatenate([gtr, gte]), np.arange(len(gtr)), np.arange(len(gtr), len(gtr) + len(gte)))


def participant_balanced_weights(groups) -> np.ndarray:
    """Row weights giving each unique participant equal total weight (mean 1)."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    c = dict(zip(uniq.tolist(), counts.tolist()))
    w = np.array([1.0 / c[g] for g in groups], dtype=float)
    return w * (len(w) / w.sum())


class LOPOSplitter:
    """Leave-One-Participant-Out splitter with mandatory leak guard."""

    def __init__(self, allow_leaky: bool = False):
        self.guard = LeakGuard(allow_leaky=allow_leaky)

    def split(self, groups) -> Iterator[tuple[np.ndarray, np.ndarray, object]]:
        groups = np.asarray(groups)
        parts = np.unique(groups)
        # stable deterministic order (string order unless sortable naturally)
        try:
            parts = np.array(sorted(parts.tolist()))
        except Exception:
            parts = np.array(sorted(parts.tolist(), key=str))
        for p in parts:
            test_idx = np.where(groups == p)[0]
            train_idx = np.where(groups != p)[0]
            self.guard.check(groups, train_idx, test_idx)
            yield train_idx, test_idx, p

    def get_n_splits(self, groups) -> int:
        return int(len(np.unique(np.asarray(groups))))


class GroupedKFoldSplitter:
    """Grouped K-fold splitter (all rows of a participant stay in one fold)."""

    def __init__(self, n_splits: int = 5, shuffle: bool = False, seed: int = 0, allow_leaky: bool = False):
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.guard = LeakGuard(allow_leaky=allow_leaky)

    def split(self, groups) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        groups = np.asarray(groups)
        parts = np.array(sorted(np.unique(groups).tolist(), key=str))
        if self.n_splits < 2 or self.n_splits > len(parts):
            raise ValueError("n_splits must be between 2 and number of unique participants")
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            parts = parts[rng.permutation(len(parts))]
        chunks = np.array_split(parts, self.n_splits)
        for chunk in chunks:
            test_set = set(chunk.tolist())
            test_idx = np.where([g in test_set for g in groups])[0]
            train_idx = np.where([g not in test_set for g in groups])[0]
            self.guard.check(groups, train_idx, test_idx)
            yield train_idx, test_idx

    def get_n_splits(self, groups=None) -> int:
        return self.n_splits

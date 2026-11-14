"""Deterministic source-first MNIST split and leakage validation."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence
import numpy as np

TRAIN_SOURCE_COUNT = 60_000
VAL_SOURCE_COUNT = 6_000
TEST_SOURCE_COUNT = 10_000
DEFAULT_SPLIT_SEED = 42


def _integer_label(value) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("MNIST labels must be integer scalars, not bool")
    if isinstance(value, np.integer):
        result = int(value)
    elif type(value) is int:
        result = value
    elif hasattr(value, "item"):
        dtype = str(getattr(value, "dtype", ""))
        if dtype not in {"torch.uint8", "torch.int8", "torch.int16", "torch.int32", "torch.int64"}:
            raise TypeError("MNIST labels must have an integer dtype")
        result = value.item()
        if type(result) is not int:
            raise TypeError("MNIST labels must be integer scalars")
    else:
        raise TypeError("MNIST labels must be integer scalars")
    if not 0 <= result <= 9:
        raise ValueError("MNIST labels must be in 0..9")
    return result


def stratified_split_indices(labels: Sequence, *, val_size: int = VAL_SOURCE_COUNT,
                             seed: int = DEFAULT_SPLIT_SEED) -> tuple[list[int], list[int]]:
    """Return original-source train/validation indices with deterministic stratification."""
    values = [_integer_label(value) for value in labels]
    n = len(values)
    if type(val_size) is not int or not 0 < val_size < n:
        raise ValueError("val_size must be an integer between 1 and len(labels)-1")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    groups = {digit: np.asarray([i for i, value in enumerate(values) if value == digit], dtype=np.int64)
              for digit in range(10)}
    if any(group.size == 0 for group in groups.values()):
        raise ValueError("stratified split requires all ten MNIST labels")
    exact = {digit: groups[digit].size * val_size / n for digit in range(10)}
    allocation = {digit: int(np.floor(exact[digit])) for digit in range(10)}
    remainder = val_size - sum(allocation.values())
    ranked = sorted(range(10), key=lambda digit: (exact[digit] - allocation[digit], -digit), reverse=True)
    for digit in ranked[:remainder]:
        allocation[digit] += 1

    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for digit in range(10):
        shuffled = rng.permutation(groups[digit])
        count = allocation[digit]
        val_indices.extend(shuffled[:count].tolist())
        train_indices.extend(shuffled[count:].tolist())
    train_indices = rng.permutation(np.asarray(train_indices, dtype=np.int64)).tolist()
    val_indices = rng.permutation(np.asarray(val_indices, dtype=np.int64)).tolist()
    if len(train_indices) + len(val_indices) != n or set(train_indices) & set(val_indices):
        raise RuntimeError("internal split error: missing or duplicated source index")
    return train_indices, val_indices


def build_mnist_source_splits(train_targets: Sequence, test_targets: Sequence, *,
                              seed: int = DEFAULT_SPLIT_SEED) -> dict[str, list[str]]:
    """Lock original MNIST sources into 54k train, 6k val and original 10k test."""
    if len(train_targets) != TRAIN_SOURCE_COUNT:
        raise ValueError(f"MNIST train must contain {TRAIN_SOURCE_COUNT} images")
    if len(test_targets) != TEST_SOURCE_COUNT:
        raise ValueError(f"MNIST test must contain {TEST_SOURCE_COUNT} images")
    train_indices, val_indices = stratified_split_indices(
        train_targets, val_size=VAL_SOURCE_COUNT, seed=seed
    )
    for value in test_targets:
        _integer_label(value)
    splits = {
        "train": [f"mnist_train:{index}" for index in train_indices],
        "val": [f"mnist_train:{index}" for index in val_indices],
        "test": [f"mnist_test:{index}" for index in range(TEST_SOURCE_COUNT)],
    }
    assert_source_split_integrity(splits)
    return splits


def assert_source_split_integrity(source_splits: Mapping[str, Iterable[str]]) -> None:
    if set(source_splits) != {"train", "val", "test"}:
        raise ValueError("source_splits must contain exactly train, val and test")
    owner = {}
    for split, source_ids in source_splits.items():
        for source_id in source_ids:
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("source IDs must be non-empty strings")
            previous = owner.setdefault(source_id, split)
            if previous != split:
                raise ValueError(f"source leakage: {source_id} appears in {previous} and {split}")


def assert_no_source_leakage(records: Iterable[Mapping]) -> None:
    """Reject source/group leakage and duplicate sample IDs across manifest records."""
    source_owner, group_owner, sample_ids = {}, {}, set()
    for record in records:
        split = record.get("split")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"invalid split: {split!r}")
        key = (record.get("dataset_version"), record.get("sample_id"))
        if key in sample_ids:
            raise ValueError(f"duplicate sample_id: {key}")
        sample_ids.add(key)
        source_ids = record.get("source_ids")
        if not isinstance(source_ids, (list, tuple)) or not source_ids:
            raise ValueError("every record must contain source_ids")
        for source_id in source_ids:
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("source_ids must be non-empty strings")
            previous = source_owner.setdefault(source_id, split)
            if previous != split:
                raise ValueError(f"source leakage: {source_id} appears in {previous} and {split}")
        source_group = record.get("source_group")
        if source_group is not None:
            if not isinstance(source_group, str) or not source_group.strip():
                raise ValueError("source_group must be null or non-empty")
            previous = group_owner.setdefault(source_group, split)
            if previous != split:
                raise ValueError(f"source_group leakage: {source_group} appears in {previous} and {split}")

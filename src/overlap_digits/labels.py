"""Stable 65-class mapping for images containing one or two digits."""

from types import MappingProxyType


CLASS_COUNT = 65
CLASS_TO_LABELS: tuple[tuple[int, ...], ...] = (
    tuple((digit,) for digit in range(10))
    + tuple((first, second) for first in range(10) for second in range(first, 10))
)
LABELS_TO_CLASS = MappingProxyType(
    {labels: class_id for class_id, labels in enumerate(CLASS_TO_LABELS)}
)


def normalize_labels(labels: list[int] | tuple[int, ...]) -> list[int]:
    """Return a new sorted list of one or two Python int labels in 0..9."""
    if type(labels) not in (list, tuple):
        raise TypeError("labels must be a list or tuple of Python integers")
    if len(labels) not in (1, 2):
        raise ValueError("labels must contain exactly one or two digits")
    for label in labels:
        if type(label) is not int:
            raise TypeError("each label must be a Python int, not bool or float")
        if not 0 <= label <= 9:
            raise ValueError("each label must be in 0..9")
    return sorted(labels)


def encode_labels(labels: list[int] | tuple[int, ...]) -> int:
    """Encode one digit or an unordered pair, preserving duplicate digits."""
    return LABELS_TO_CLASS[tuple(normalize_labels(labels))]


def decode_class_id(class_id: int) -> list[int]:
    """Decode a class ID in 0..64 to a new list of one or two labels."""
    if type(class_id) is not int:
        raise TypeError("class_id must be a Python int, not bool or float")
    if not 0 <= class_id < CLASS_COUNT:
        raise ValueError("class_id must be in 0..64")
    return list(CLASS_TO_LABELS[class_id])

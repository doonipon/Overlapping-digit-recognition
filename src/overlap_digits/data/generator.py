"""Deterministic MNIST single/pair image generation for P02."""
from __future__ import annotations
from dataclasses import dataclass
import json
import random
import re
from typing import Mapping, Sequence
import numpy as np
from overlap_digits.labels import encode_labels, normalize_labels
from .image_ops import convert_to_numpy, place_digit, place_mask, calculate_overlap, get_overlap_bin

_SOURCE_ID = re.compile(r"^mnist_(train|test):(0|[1-9][0-9]*)$")

@dataclass(frozen=True)
class GeneratorConfig:
    canvas_size: int = 36
    source_image_size: int = 28
    offset_min: int = 0
    offset_max: int = 8
    pixel_min: float = 0.0
    pixel_max: float = 1.0
    mask_threshold: float = 0.1
    blend_mode: str = "sum_clip"
    schema_version: str = "1"
    dataset_version: str = "p02-mnist-v1"
    config_id: str = "configs/mnist_generator_v1.json"

    @classmethod
    def from_json(cls, path: str) -> "GeneratorConfig":
        """Load the immutable P02 config JSON referenced by Manifest config_id."""
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("config_version") != "1":
            raise ValueError("unsupported generator config_version")
        return cls(
            canvas_size=data["canvas_size"],
            source_image_size=data["source_image_size"],
            offset_min=data["offset_min"],
            offset_max=data["offset_max"],
            pixel_min=data["pixel_min"],
            pixel_max=data["pixel_max"],
            mask_threshold=data["mask_threshold"],
            blend_mode=data["blend_mode"],
            schema_version=data.get("schema_version", "1"),
            dataset_version=data["dataset_version"],
            config_id=data["config_id"],
        )

    def __post_init__(self):
        if type(self.canvas_size) is not int or type(self.source_image_size) is not int:
            raise TypeError("image sizes must be integers")
        if self.canvas_size < self.source_image_size:
            raise ValueError("canvas smaller than source image")
        if type(self.offset_min) is not int or type(self.offset_max) is not int:
            raise TypeError("offset bounds must be integers")
        if not 0 <= self.offset_min <= self.offset_max:
            raise ValueError("invalid offset range")
        if self.offset_max + self.source_image_size > self.canvas_size:
            raise ValueError("offset range exceeds canvas")
        if self.pixel_min != 0.0 or self.pixel_max != 1.0:
            raise ValueError("P02 v1 requires pixel range [0,1]")
        if not 0 <= self.mask_threshold <= 1:
            raise ValueError("mask_threshold must be in [0,1]")
        if self.blend_mode != "sum_clip":
            raise ValueError("P02 v1 requires sum_clip")
        if not self.config_id or self.config_id.startswith("/") or ".." in self.config_id.split("/"):
            raise ValueError("config_id must be a relative path")

def _image_array(image, config):
    """Validate MNIST source shape/range while reusing P01 conversion."""
    arr = convert_to_numpy(image)
    expected = (config.source_image_size, config.source_image_size)
    if arr.shape != expected:
        raise ValueError(f"source image must have shape {expected}")
    return arr

def _overlap(mask_a, mask_b):
    """Compatibility wrapper for existing P02 tests."""
    ratio, pixels = calculate_overlap(mask_a, mask_b)
    return ratio, pixels, get_overlap_bin(ratio)

def generate_synthetic_sample(source_lookup: Mapping, source_ids: Sequence[str], *,
        sample_id: str, split: str, seed: int, config: GeneratorConfig | None = None,
        offsets: Sequence[Sequence[int]] | None = None):
    """Return (1,H,W) float32 image and a complete Manifest v1 record.

    source_lookup maps canonical MNIST source IDs to (image, integer_label).
    The caller is responsible for source-first split assignment.
    """
    cfg = config or GeneratorConfig()
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be non-empty")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(source_ids, (list, tuple)) or len(source_ids) not in (1, 2):
        raise ValueError("source_ids must contain one or two IDs")
    ids = list(source_ids)
    for sid in ids:
        if not isinstance(sid, str) or not _SOURCE_ID.fullmatch(sid):
            raise ValueError(f"invalid canonical MNIST source ID: {sid!r}")
        expected_partition = "test" if split == "test" else "train"
        if not sid.startswith(f"mnist_{expected_partition}:"):
            raise ValueError(f"{split} samples must use mnist_{expected_partition} source IDs")
        if sid not in source_lookup:
            raise KeyError(f"missing source image: {sid}")
    if len(ids) == 2 and ids[0] == ids[1]:
        raise ValueError("a pair must use two distinct source IDs")

    images, raw_labels = [], []
    for sid in ids:
        img, label = source_lookup[sid]
        if hasattr(label, "item"):
            label = label.item()
        if type(label) is not int or not 0 <= label <= 9:
            raise ValueError("MNIST labels must be integer values in 0..9")
        images.append(_image_array(img, cfg))
        raw_labels.append(label)
    labels = normalize_labels(raw_labels)

    if offsets is None:
        rng = random.Random(seed)
        offsets = [[rng.randint(cfg.offset_min, cfg.offset_max),
                    rng.randint(cfg.offset_min, cfg.offset_max)] for _ in ids]
    if not isinstance(offsets, (list, tuple)) or len(offsets) != len(ids):
        raise ValueError("one [x,y] offset is required per source")
    normalized_offsets = []
    for point in offsets:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("each offset must be [x,y]")
        x, y = point
        if type(x) is not int or type(y) is not int:
            raise TypeError("offset coordinates must be integers")
        if not cfg.offset_min <= x <= cfg.offset_max or not cfg.offset_min <= y <= cfg.offset_max:
            raise ValueError("offset outside configured range")
        normalized_offsets.append([x, y])

    canvas = np.zeros((cfg.canvas_size, cfg.canvas_size), dtype=np.float32)
    masks = []
    for img, (x, y) in zip(images, normalized_offsets):
        h, w = img.shape
        mask = np.zeros_like(canvas, dtype=bool)
        place_mask(mask, img > cfg.mask_threshold, x, y)
        masks.append(mask)
        place_digit(canvas, img, x, y)

    if len(ids) == 1:
        blend_mode = overlap_ratio = overlap_bin = overlap_pixels = None
    else:
        overlap_ratio, overlap_pixels = calculate_overlap(masks[0], masks[1])\n        overlap_bin = get_overlap_bin(overlap_ratio)
        blend_mode = cfg.blend_mode

    record = {
        "schema_version": cfg.schema_version, "dataset_version": cfg.dataset_version,
        "sample_id": sample_id, "split": split, "domain": "synthetic",
        "labels": labels, "class_id": encode_labels(labels), "digit_count": len(labels),
        "source_ids": ids, "source_group": None, "seed": seed,
        "offsets": normalized_offsets, "blend_mode": blend_mode,
        "overlap_ratio": overlap_ratio, "overlap_bin": overlap_bin,
        "overlap_pixels": overlap_pixels, "config_id": cfg.config_id,
        "image_path": None, "label_status": "pending", "exclusion_reason": None,
    }
    return canvas[np.newaxis, :, :], record

def reconstruct_synthetic_sample(source_lookup: Mapping, record: Mapping, *,
                                  config: GeneratorConfig | None = None):
    """Reconstruct a synthetic image using the saved source IDs and offsets."""
    if record.get("domain") != "synthetic":
        raise ValueError("only synthetic records can be reconstructed")
    image, rebuilt = generate_synthetic_sample(
        source_lookup, record["source_ids"], sample_id=record["sample_id"],
        split=record["split"], seed=record["seed"], config=config,
        offsets=record["offsets"])
    for key in ("schema_version", "dataset_version", "config_id", "labels", "class_id", "digit_count", "blend_mode",
                "overlap_ratio", "overlap_bin", "overlap_pixels"):
        if record.get(key) != rebuilt[key]:
            raise ValueError(f"Manifest {key} disagrees with reconstructed sample")
    return imagedef generate_synthetic_sample(source_lookup: Mapping, source_ids: Sequence[str], *,
        sample_id: str, split: str, seed: int, config: GeneratorConfig | None = None,
        offsets: Sequence[Sequence[int]] | None = None):
    """Return (1,H,W) float32 image and a complete Manifest v1 record.

    source_lookup maps canonical MNIST source IDs to (image, integer_label).
    The caller is responsible for source-first split assignment.
    """
    cfg = config or GeneratorConfig()
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be non-empty")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(source_ids, (list, tuple)) or len(source_ids) not in (1, 2):
        raise ValueError("source_ids must contain one or two IDs")
    ids = list(source_ids)
    for sid in ids:
        if not isinstance(sid, str) or not _SOURCE_ID.fullmatch(sid):
            raise ValueError(f"invalid canonical MNIST source ID: {sid!r}")
        expected_partition = "test" if split == "test" else "train"
        if not sid.startswith(f"mnist_{expected_partition}:"):
            raise ValueError(f"{split} samples must use mnist_{expected_partition} source IDs")
        if sid not in source_lookup:
            raise KeyError(f"missing source image: {sid}")
    if len(ids) == 2 and ids[0] == ids[1]:
        raise ValueError("a pair must use two distinct source IDs")

    images, raw_labels = [], []
    for sid in ids:
        img, label = source_lookup[sid]
        if hasattr(label, "item"):
            label = label.item()
        if type(label) is not int or not 0 <= label <= 9:
            raise ValueError("MNIST labels must be integer values in 0..9")
        images.append(_image_array(img, cfg))
        raw_labels.append(label)
    labels = normalize_labels(raw_labels)

    if offsets is None:
        rng = random.Random(seed)
        offsets = [[rng.randint(cfg.offset_min, cfg.offset_max),
                    rng.randint(cfg.offset_min, cfg.offset_max)] for _ in ids]
    if not isinstance(offsets, (list, tuple)) or len(offsets) != len(ids):
        raise ValueError("one [x,y] offset is required per source")
    normalized_offsets = []
    for point in offsets:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("each offset must be [x,y]")
        x, y = point
        if type(x) is not int or type(y) is not int:
            raise TypeError("offset coordinates must be integers")
        if not cfg.offset_min <= x <= cfg.offset_max or not cfg.offset_min <= y <= cfg.offset_max:
            raise ValueError("offset outside configured range")
        normalized_offsets.append([x, y])

    canvas = np.zeros((cfg.canvas_size, cfg.canvas_size), dtype=np.float32)
    masks = []
    for img, (x, y) in zip(images, normalized_offsets):
        h, w = img.shape
        mask = np.zeros_like(canvas, dtype=bool)
        mask[y:y+h, x:x+w] = img > cfg.mask_threshold
        masks.append(mask)
        canvas[y:y+h, x:x+w] = np.clip(canvas[y:y+h, x:x+w] + img, 0, 1)

    if len(ids) == 1:
        blend_mode = overlap_ratio = overlap_bin = overlap_pixels = None
    else:
        overlap_ratio, overlap_pixels, overlap_bin = _overlap(masks[0], masks[1])
        blend_mode = cfg.blend_mode

    record = {
        "schema_version": cfg.schema_version, "dataset_version": cfg.dataset_version,
        "sample_id": sample_id, "split": split, "domain": "synthetic",
        "labels": labels, "class_id": encode_labels(labels), "digit_count": len(labels),
        "source_ids": ids, "source_group": None, "seed": seed,
        "offsets": normalized_offsets, "blend_mode": blend_mode,
        "overlap_ratio": overlap_ratio, "overlap_bin": overlap_bin,
        "overlap_pixels": overlap_pixels, "config_id": cfg.config_id,
        "image_path": None, "label_status": "pending", "exclusion_reason": None,
    }
    return canvas[np.newaxis, :, :], record

def reconstruct_synthetic_sample(source_lookup: Mapping, record: Mapping, *,
                                  config: GeneratorConfig | None = None):
    """Reconstruct a synthetic image using the saved source IDs and offsets."""
    if record.get("domain") != "synthetic":
        raise ValueError("only synthetic records can be reconstructed")
    image, rebuilt = generate_synthetic_sample(
        source_lookup, record["source_ids"], sample_id=record["sample_id"],
        split=record["split"], seed=record["seed"], config=config,
        offsets=record["offsets"])
    for key in ("schema_version", "dataset_version", "config_id", "labels", "class_id", "digit_count", "blend_mode",
                "overlap_ratio", "overlap_bin", "overlap_pixels"):
        if record.get(key) != rebuilt[key]:
            raise ValueError(f"Manifest {key} disagrees with reconstructed sample")
    return image

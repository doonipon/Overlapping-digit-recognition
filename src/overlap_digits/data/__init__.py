"""P01 shared image operations and P02 synthetic data/Manifest utilities."""
from .image_ops import convert_to_numpy, sample_position, place_digit, place_mask, calculate_overlap, get_overlap_bin
from .generator import GeneratorConfig, generate_synthetic_sample, reconstruct_synthetic_sample
from .manifest import MANIFEST_FIELDS, validate_manifest_record, write_manifest_jsonl
from .split import (
    stratified_split_indices, build_mnist_source_splits,
    assert_source_split_integrity, assert_no_source_leakage,
)
from .report import build_dataset_report, write_dataset_report, sha256_file

__all__ = [
    "convert_to_numpy", "sample_position", "place_digit", "place_mask",
    "calculate_overlap", "get_overlap_bin", "GeneratorConfig",
    "generate_synthetic_sample", "reconstruct_synthetic_sample",
    "MANIFEST_FIELDS", "validate_manifest_record", "write_manifest_jsonl",
    "stratified_split_indices", "build_mnist_source_splits",
    "assert_source_split_integrity", "assert_no_source_leakage",
    "build_dataset_report", "write_dataset_report", "sha256_file",
]

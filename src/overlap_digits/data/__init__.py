"""P02 MNIST generator, image operations, Manifest and dataset audit utilities."""
from .image_ops import convert_to_numpy, sample_position, place_digit, place_mask, calculate_overlap, get_overlap_bin
from .generator import GeneratorConfig, generate_synthetic_sample, reconstruct_synthetic_sample
from .manifest import MANIFEST_FIELDS, validate_manifest_record, write_manifest_jsonl
from .dataset import (audit_dataset, audit_manifests, assert_split_stability,
    resolve_config_path, load_record_config, image_sha256, verify_reconstruction,
    write_dataset_artifacts)

__all__ = [
    "convert_to_numpy", "sample_position", "place_digit", "place_mask",
    "calculate_overlap", "get_overlap_bin", "GeneratorConfig",
    "generate_synthetic_sample", "reconstruct_synthetic_sample",
    "MANIFEST_FIELDS", "validate_manifest_record", "write_manifest_jsonl",
    "audit_dataset", "audit_manifests", "assert_split_stability",
    "resolve_config_path", "load_record_config",
    "image_sha256", "verify_reconstruction", "write_dataset_artifacts",
]

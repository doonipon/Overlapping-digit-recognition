"""P01 shared image operations and P02 synthetic data/Manifest utilities."""
from .image_ops import convert_to_numpy, sample_position, place_digit, place_mask, calculate_overlap, get_overlap_bin\nfrom .generator import GeneratorConfig, generate_synthetic_sample, reconstruct_synthetic_sample
from .manifest import MANIFEST_FIELDS, validate_manifest_record, write_manifest_jsonl
__all__ = ["convert_to_numpy", "sample_position", "place_digit", "place_mask", "calculate_overlap", "get_overlap_bin", "GeneratorConfig", "generate_synthetic_sample", "reconstruct_synthetic_sample", "MANIFEST_FIELDS", "validate_manifest_record", "write_manifest_jsonl"]

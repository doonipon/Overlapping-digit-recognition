"""Đọc ảnh PNG đã xuất cùng manifest P02 để tạo batch cho P04."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from overlap_digits.data.dataset import audit_dataset, load_record_config, resolve_config_path
from overlap_digits.data.manifest import validate_manifest_record
from overlap_digits.data.splits import assert_source_membership, source_split_registry_fingerprint


class ManifestDataset(Dataset):
    """Đọc mẫu synthetic đã xác minh, trả ảnh float32 [1,36,36] và class ID.

    Đường dẫn ảnh tương đối với manifest. Ảnh thiếu hoặc không đúng định
    dạng làm phát sinh lỗi tại bước kiểm tra dữ liệu, trước khi huấn luyện.
    """

    def __init__(self, records: list[dict], sample_roots: dict[str, Path]) -> None:
        self.sample_roots = sample_roots
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        if record["image_path"] is None:
            raise ValueError("P04 requires exported PNG files for train and validation")
        root = self.sample_roots[record["sample_id"]]
        path = (root / record["image_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image path escapes the manifest directory")
        with Image.open(path) as image:
            if image.mode != "L" or image.size != (36, 36):
                raise ValueError("Expected a 36x36 grayscale image")
            # [H,W] uint8 → [1,H,W] float32. Chia 255 để giữ dải [0,1].
            pixels = np.array(image, dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).unsqueeze(0), record["class_id"]


def prepare_datasets(
    manifests: list[Path], registry_path: Path
) -> tuple[dict[str, ManifestDataset], dict]:
    """Kiểm tra schema, phiên bản, config và rò rỉ nguồn qua mọi manifest.

    Trả về Dataset train/val và dấu vết kiểm chứng. Test chỉ được đọc
    metadata để kiểm tra rò rỉ, không tạo Dataset cho split này. Lỗi
    schema, file, registry hoặc tập train/val rỗng dừng bước chuẩn bị.
    """
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_hash = source_split_registry_fingerprint(registry)
    sample_roots = {}
    manifest_indices = {}
    records = []
    manifest_hashes = []
    for manifest_index, path in enumerate(manifests):
        path = path.resolve()
        raw = path.read_bytes()
        manifest_hashes.append(hashlib.sha256(raw).hexdigest())
        for line in raw.decode("utf-8").splitlines():
            record = validate_manifest_record(json.loads(line))
            sample_id = record["sample_id"]
            sample_roots[sample_id] = path.parent
            manifest_indices[sample_id] = manifest_index
            records.append(record)
    audit = audit_dataset(records)
    assert_source_membership([r for r in records if r["domain"] == "synthetic"], registry)
    datasets = {}
    configs = {}
    for split in ("train", "val"):
        selected = [
            record for record in records
            if record["split"] == split and record["domain"] == "synthetic"
            and record["label_status"] == "verified"
        ]
        if not selected:
            raise ValueError(f"No verified synthetic samples in {split} split")
        for record in selected:
            config_id = record["config_id"]
            sample_id = record["sample_id"]
            config_key = f"{manifest_indices[sample_id]}/{config_id}"
            if config_key not in configs:
                root = sample_roots[sample_id]
                load_record_config(record, root)
                config_path = resolve_config_path(config_id, root)
                configs[config_key] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        dataset = ManifestDataset(selected, sample_roots)
        # Kiểm tra toàn bộ ảnh được dùng để phát hiện ảnh thiếu trước optimizer step.
        for index in range(len(dataset)):
            dataset[index]
        datasets[split] = dataset

    digest = manifest_hashes[0]
    if len(manifest_hashes) > 1:
        digest = hashlib.sha256("".join(manifest_hashes).encode("ascii")).hexdigest()
    return datasets, {
        "manifest_hash": digest,
        "manifest_sha256": manifest_hashes,
        "registry_fingerprint": registry_hash,
        "generator_config_sha256": configs,
        "audit": audit,
    }

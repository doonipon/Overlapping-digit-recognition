"""Pack the accepted E1 train and E0 validation into verified RAM-loadable arrays."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from PIL import Image
import torch

from experiments.e1 import train as core


ARRAYS = ("train_images.npy", "train_labels.npy", "val_images.npy", "val_labels.npy")
METADATA_FILES = ("manifest.jsonl", "config.json", "val.jsonl", "dataset_lock.json")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode_split(rows, read, images, labels):
    for index, row in enumerate(rows):
        raw = read(row["image_path"])
        if sha(raw) != row["png_sha256"]:
            raise ValueError(f"PNG SHA mismatch: {row['sample_id']}")
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (36, 36):
                raise ValueError(f"Invalid image: {row['sample_id']}")
            images[index] = np.asarray(image, dtype=np.uint8)
        labels[index] = row["class_id"]
        if (index + 1) % 10000 == 0:
            print(f"Verified and packed {index+1}/{len(rows)}", flush=True)


def build(data, e0, approval, receipt_file, output):
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    e0_sha = core.file_hash(e0)
    if e0_sha != receipt["e0"]["windows_original_zip_sha256"]:
        raise ValueError("Original E0 ZIP does not match the pinned SHA")
    cfg, report, train, val, _ = core.load_windows_accepted_training_inputs(data, e0, approval, receipt_file)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="packed-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        with zipfile.ZipFile(e0) as archive:
            names = archive.namelist()
            for name in ("dataset_lock.json", "val.jsonl", *(r["image_path"] for r in val)):
                if names.count(name) != 1:
                    raise ValueError(f"Ambiguous validation ZIP entry: {name}")
            for split, rows, read in (("train", train, lambda name: (data / name).read_bytes()),
                                      ("val", val, archive.read)):
                pixels = np.empty((len(rows), 36, 36), dtype=np.uint8)
                labels = np.empty(len(rows), dtype=np.uint8)
                encode_split(rows, read, pixels, labels)
                np.save(staging / f"{split}_images.npy", pixels, allow_pickle=False)
                np.save(staging / f"{split}_labels.npy", labels, allow_pickle=False)
            for name in ("dataset_lock.json", "val.jsonl"):
                (staging / name).write_bytes(archive.read(name))
        for name in ("manifest.jsonl", "config.json"):
            shutil.copyfile(data / name, staging / name)
        files = {name: {"sha256": core.file_hash(staging / name), "bytes": (staging / name).stat().st_size}
                 for name in (*ARRAYS, *METADATA_FILES)}
        meta = {"schema": "e2-packed-v1", "counts": {"train": len(train), "val": len(val)},
                "dtype": "uint8", "shape": [36, 36], "files": files,
                "train_manifest_sha256": report["manifest_sha256"], "e0_original_zip_sha256": e0_sha,
                "e0_lock_sha256": files["dataset_lock.json"]["sha256"],
                "approval_sha256": core.file_hash(approval), "windows_receipt_sha256": core.file_hash(receipt_file),
                "source_png_hashes_verified": len(train) + len(val), "test_images_decoded": 0}
        (staging / "packed_manifest.json").write_bytes((json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
        load(staging, core.file_hash(staging / "packed_manifest.json"), approval, receipt_file)
        staging.rename(output)
    return meta


class PackedDataset(torch.utils.data.Dataset):
    def __init__(self, rows, images, labels):
        if images.dtype != np.uint8 or images.shape != (len(rows), 36, 36) or not images.flags.c_contiguous:
            raise ValueError("Packed image shape/dtype mismatch")
        if labels.dtype != np.uint8 or labels.shape != (len(rows),):
            raise ValueError("Packed label shape/dtype mismatch")
        if not np.array_equal(labels, np.asarray([r["class_id"] for r in rows], dtype=np.uint8)):
            raise ValueError("Packed labels differ from Manifest order")
        self.rows, self.images, self.labels = rows, images, labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return torch.from_numpy((self.images[index].astype(np.float32) / 255)[None]), int(self.labels[index])


def load(root, expected_sha, approval, receipt_file):
    from experiments.e1.kaggle_training import validate_windows_acceptance_receipt

    root = Path(root)
    meta_file = root / "packed_manifest.json"
    raw = meta_file.read_bytes()
    if root.is_symlink() or meta_file.is_symlink() or sha(raw) != expected_sha:
        raise ValueError("Packed manifest does not match notebook SHA")
    meta = json.loads(raw)
    receipt = validate_windows_acceptance_receipt(json.loads(Path(receipt_file).read_text(encoding="utf-8")))
    files = meta["files"]
    if (meta["schema"] != "e2-packed-v1" or meta["counts"] != {"train": 120000, "val": 3250}
            or meta["dtype"] != "uint8" or meta["shape"] != [36, 36]
            or set(files) != set(ARRAYS) | set(METADATA_FILES)
            or meta["source_png_hashes_verified"] != 123250 or meta["test_images_decoded"] != 0
            or meta["train_manifest_sha256"] != receipt["e1"]["files_sha256"]["manifest.jsonl"]
            or files["manifest.jsonl"]["sha256"] != meta["train_manifest_sha256"]
            or files["config.json"]["sha256"] != receipt["e1"]["files_sha256"]["config.json"]
            or meta["e0_lock_sha256"] != receipt["e0"]["dataset_lock_sha256"]
            or meta["e0_original_zip_sha256"] != receipt["e0"]["windows_original_zip_sha256"]
            or meta["windows_receipt_sha256"] != core.file_hash(receipt_file)
            or meta["approval_sha256"] != receipt["approval"]["sha256"]
            or Path(approval).is_symlink() or core.file_hash(approval) != meta["approval_sha256"]):
        raise ValueError("Packed dataset provenance differs from accepted E0/E1")

    def checked_bytes(name):
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != files[name]["bytes"]:
            raise ValueError(f"Missing, linked, or unexpected size: {name}")
        data = path.read_bytes()
        if sha(data) != files[name]["sha256"]:
            raise ValueError(f"Packed file SHA mismatch: {name}")
        return data

    for name in METADATA_FILES:
        checked_bytes(name)
    train = core._read_accepted_e1_manifest(root / "manifest.jsonl", meta["train_manifest_sha256"])
    val, _ = core._read_locked_e0_validation(root, meta["e0_lock_sha256"])
    arrays = [np.load(io.BytesIO(checked_bytes(name)), allow_pickle=False) for name in ARRAYS]
    cfg = json.loads((root / "config.json").read_bytes())
    return cfg, meta, PackedDataset(train, *arrays[:2]), PackedDataset(val, *arrays[2:])


def main():
    parser = argparse.ArgumentParser()
    legacy = ("data", "e0", "approval", "receipt", "output")
    if __import__("sys").argv[1:2] == ["--preflight-only"]:
        from experiments.e2a import train
        parser.add_argument("--preflight-only", action="store_true", required=True)
        for name in ("data", "approval", "receipt", "output", "e2-config"):
            parser.add_argument("--" + name, required=True, type=Path)
        parser.add_argument("--expected-e2-config-sha256", required=True)
        parser.add_argument("--packed-sha", required=True)
        args = parser.parse_args()
        cfg, meta, training, validation = load(args.data, args.packed_sha, args.approval, args.receipt)
        variant, variant_sha = train.load_e2_config(args.e2_config, args.expected_e2_config_sha256)
        variant["_verified_sha256"] = variant_sha
        args.e0_zip = args.data
        args.windows_acceptance_evidence = args.receipt
        original = core.load_windows_accepted_training_inputs
        core.load_windows_accepted_training_inputs = lambda *_: accepted_inputs(
            cfg, meta, training, validation, args.packed_sha)
        try:
            train.run_preflight(variant, args, args.output)
        finally:
            core.load_windows_accepted_training_inputs = original
        return
    for name in legacy:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.e0, args.approval, args.receipt, args.output), indent=2))


def accepted_inputs(cfg, meta, training, validation, packed_sha):
    return cfg, {"manifest_sha256": meta["train_manifest_sha256"]}, training.rows, validation.rows, {
        "mode": "PACKED_E0_E1_VERIFIED", "packed_manifest_sha256": packed_sha,
        "source_png_hashes_verified_locally": meta["source_png_hashes_verified"],
    }


if __name__ == "__main__":
    main()

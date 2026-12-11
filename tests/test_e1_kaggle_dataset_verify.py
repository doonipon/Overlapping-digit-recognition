"""Focused regression tests for the read-only E1 Kaggle dataset audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from experiments.e1.kaggle_training import DATASET_HASH_FILES, verify_completed_dataset
from overlap_digits.labels import encode_labels


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fixture(
    root: Path, *, image_format: str = "PNG", mode: str = "L", corrupt_crc: bool = False
) -> dict[str, str]:
    (root / "images").mkdir(parents=True)
    config = {"schema": "fixture"}
    config_raw = json.dumps(config, sort_keys=True).encode()
    (root / "config.json").write_bytes(config_raw)
    config_hash = hashlib.sha256(config_raw).hexdigest()

    image_path = root / "images" / "e1-train-03-000000.png"
    Image.new(mode, (36, 36), 127).save(image_path, format=image_format)
    if corrupt_crc:
        payload = bytearray(image_path.read_bytes())
        offset = 8
        while offset < len(payload):
            size = int.from_bytes(payload[offset : offset + 4], "big")
            kind = bytes(payload[offset + 4 : offset + 8])
            crc_offset = offset + 8 + size
            if kind == b"IDAT":
                payload[crc_offset] ^= 0x01
                break
            offset = crc_offset + 4
        else:
            raise AssertionError("PNG fixture does not contain an IDAT chunk")
        image_path.write_bytes(payload)
    row = {
        "schema_version": "e1-experiment-v1",
        "sample_id": "e1-train-03-000000",
        "split": "train",
        "domain": "synthetic",
        "labels": [3],
        "class_id": encode_labels([3]),
        "digit_count": 1,
        "source_ids": ["mnist_train:0"],
        "seed": 42,
        "overlap_bin": None,
        "image_path": "images/e1-train-03-000000.png",
        "png_sha256": _sha(image_path),
    }
    manifest_raw = (json.dumps(row, sort_keys=True) + "\n").encode()
    (root / "manifest.jsonl").write_bytes(manifest_raw)
    manifest_hash = hashlib.sha256(manifest_raw).hexdigest()

    identity = {
        "requested": 1,
        "identity": {
            "config_sha256": config_hash,
            "E0": {
                "dataset_lock_sha256": "7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120",
                "payload_sha256": "PASS",
            },
        },
    }
    (root / "run_identity.json").write_text(json.dumps(identity), encoding="utf-8")
    report = {
        "status": "PASS",
        "requested": 1,
        "produced": 1,
        "replay_verified": 1,
        "failures": [],
        "test_images_read": 0,
        "training": "NOT RUN",
        "manifest_sha256": manifest_hash,
        "config_sha256": config_hash,
        "source_audit": {"cross_split_groups": [], "writer_disjoint_verified": False},
    }
    (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (root / "sampling.jsonl").write_text("{}\n", encoding="utf-8")
    db = sqlite3.connect(root / "journal.sqlite3")
    try:
        db.execute("CREATE TABLE samples (position INTEGER PRIMARY KEY, sample_id TEXT UNIQUE, record TEXT, statistic TEXT, pixel_sha TEXT)")
        db.execute("INSERT INTO samples VALUES (?,?,?,?,?)", (0, row["sample_id"], json.dumps(row, sort_keys=True), "{}", "a" * 64))
        db.commit()
    finally:
        db.close()

    report_hash = _sha(root / "report.json")
    (root / "state.json").write_text(json.dumps({
        "committed": 1, "report_sha256": report_hash, "requested": 1, "status": "COMPLETE",
    }), encoding="utf-8")
    stable = {name: _sha(root / name) for name in DATASET_HASH_FILES}
    (root / "hashes.json").write_text(json.dumps(stable), encoding="utf-8")
    return {
        "config.json": config_hash,
        "run_identity.json": _sha(root / "run_identity.json"),
        "manifest.jsonl": manifest_hash,
        "report.json": report_hash,
    }


class CompletedDatasetAuditTests(unittest.TestCase):
    def test_valid_png_dataset_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = _write_fixture(root)
            image_path = root / "images" / "e1-train-03-000000.png"
            original_open = Path.open
            image_open_count = 0

            def count_image_reads(path: Path, *args, **kwargs):
                nonlocal image_open_count
                if path == image_path:
                    image_open_count += 1
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", count_image_reads):
                result = verify_completed_dataset(root, expected_hashes=pins, expected_count=1)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["samples"], 1)
            self.assertEqual(image_open_count, 1)

    def test_png_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = _write_fixture(root)
            Image.new("L", (36, 36), 128).save(root / "images" / "e1-train-03-000000.png", format="PNG")
            with self.assertRaisesRegex(ValueError, "PNG missing/hash mismatch"):
                verify_completed_dataset(root, expected_hashes=pins, expected_count=1)

    def test_non_png_payload_with_png_suffix_is_rejected_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = _write_fixture(root, image_format="JPEG")
            with self.assertRaisesRegex(ValueError, "PNG contract mismatch"):
                verify_completed_dataset(root, expected_hashes=pins, expected_count=1)

    def test_bad_png_crc_is_rejected_even_when_its_hash_is_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = _write_fixture(root, corrupt_crc=True)
            with self.assertRaisesRegex(ValueError, "PNG contract mismatch"):
                verify_completed_dataset(root, expected_hashes=pins, expected_count=1)

    def test_journal_record_mismatch_is_rejected_after_its_hash_is_updated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = _write_fixture(root)
            db = sqlite3.connect(root / "journal.sqlite3")
            try:
                db.execute("UPDATE samples SET record=? WHERE position=0", ('{"sample_id":"tampered"}',))
                db.commit()
            finally:
                db.close()
            hashes = json.loads((root / "hashes.json").read_text(encoding="utf-8"))
            hashes["journal.sqlite3"] = _sha(root / "journal.sqlite3")
            (root / "hashes.json").write_text(json.dumps(hashes), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "journal record differs"):
                verify_completed_dataset(root, expected_hashes=pins, expected_count=1)


if __name__ == "__main__":
    unittest.main()

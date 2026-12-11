"""Tests for reusing owner-authorized Windows E1 acceptance on Kaggle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from io import BytesIO

from PIL import Image

from overlap_digits.labels import encode_labels
from experiments.e1.kaggle_training import validate_windows_acceptance_receipt
from experiments.e1.pipeline import file_hash
from experiments.e1.train import (
    _read_locked_e0_validation,
    load_windows_accepted_training_inputs,
)


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = ROOT / "experiments" / "e1" / "windows_acceptance_evidence.json"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class WindowsAcceptanceReuseTests(unittest.TestCase):
    def test_bundled_windows_receipt_records_accepted_scope_and_limits(self):
        receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        self.assertIs(validate_windows_acceptance_receipt(receipt), receipt)
        self.assertEqual(receipt["windows_acceptance"]["sample_count"], 120_000)
        self.assertEqual(receipt["approval"]["human_qa_scope"]["samples_reviewed"], 515)
        self.assertFalse(receipt["windows_acceptance"]["source_audit"]["writer_disjoint_verified"])
        self.assertIn("NOT VERIFIED", receipt["e0"]["generation_run_identity_original_zip"])
        approval_path = ROOT / "output" / "e1-training-gate" / "e1-120000-v1-a6c8ce5485ef4dcad1d1e8b78371425a539056c9ee490d0f4b540a809446aabb" / "approval.json"
        if approval_path.is_file():
            approval = json.loads(approval_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt["approval"]["human_qa_scope"], approval["human_qa_scope"])
            self.assertEqual(file_hash(approval_path), receipt["approval"]["sha256"])

    def test_bundled_receipt_rejects_changed_quotas_qa_and_provenance(self):
        original = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        cases = []
        for mutate in (
            lambda value: value["windows_acceptance"].update(sample_count=119_999),
            lambda value: value["windows_acceptance"]["human_qa"].update(samples_reviewed=514),
            lambda value: value["windows_acceptance"]["source_audit"].update(writer_disjoint_verified=True),
            lambda value: value["acceptance_origin"].update(timestamp_embedded=True),
            lambda value: value["e0"].update(generation_run_identity_original_zip="PASS"),
        ):
            candidate = json.loads(json.dumps(original))
            mutate(candidate)
            cases.append(candidate)
        for candidate in cases:
            with self.subTest(candidate=candidate["windows_acceptance"].get("sample_count")):
                with self.assertRaises(ValueError):
                    validate_windows_acceptance_receipt(candidate)

    def _fixture(self, base: Path):
        data = base / "e1"
        (data / "images").mkdir(parents=True)
        e0 = base / "e0"
        e0.mkdir()

        config_raw = json.dumps({"experiment": "E1-test", "model_seed": 42}).encode()
        config_hash = _sha(config_raw)
        (e0 / "images").mkdir()
        png_buffer = BytesIO()
        Image.new("L", (36, 36), 127).save(png_buffer, format="PNG")
        e0_png = png_buffer.getvalue()
        (e0 / "images" / "val.png").write_bytes(e0_png)
        val_row = {
            "sample_id": "e0-val-000001", "split": "val", "labels": [3], "class_id": encode_labels([3]),
            "image_path": "images/val.png", "label_status": "labeled",
        }
        val_raw = (json.dumps(val_row, separators=(",", ":")) + "\n").encode()
        e0_lock = {"manifest_hashes": {"val": _sha(val_raw)}, "file_sha256": {"images/val.png": _sha(e0_png)}}
        e0_lock_raw = json.dumps(e0_lock).encode()
        (e0 / "dataset_lock.json").write_bytes(e0_lock_raw)
        (e0 / "val.jsonl").write_bytes(val_raw)

        labels = [[3], [3, 3]]
        rows = []
        for index, item in enumerate(labels):
            rows.append({
                "split": "train", "labels": item, "class_id": encode_labels(item),
                "image_path": f"images/train-{index}.png", "png_sha256": str(index) * 64,
            })
        manifest_raw = b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows)
        (data / "manifest.jsonl").write_bytes(manifest_raw)
        # Only the first PNG is probed; the accepted 120k file tree is not pre-scanned.
        (data / rows[0]["image_path"]).write_bytes(b"\x89PNG\r\n\x1a\nfixture")

        identity = {"requested": 2, "identity": {"config_sha256": config_hash, "E0": {"dataset_lock_sha256": _sha(e0_lock_raw)}}}
        report = {"status": "PASS", "requested": 2, "produced": 2, "replay_verified": 2,
                  "failures": [], "manifest_sha256": _sha(manifest_raw),
                  "source_audit": {"cross_split_groups": [], "writer_disjoint_verified": False, "test_pixels_read": False}}
        state = {"committed": 2, "report_sha256": None, "requested": 2, "status": "COMPLETE"}
        payload_names = ("config.json", "run_identity.json", "manifest.jsonl", "report.json", "sampling.jsonl", "journal.sqlite3")
        approval = {
            "schema": "e1-owner-training-approval-v1", "manifest_sha256": _sha(manifest_raw),
            "config_sha256": config_hash, "run_identity_sha256": _sha(json.dumps(identity).encode()),
            "human_data_qa_pass": True, "mnist_writer_limitation_accepted": True,
            "human_qa_scope": {"samples_reviewed": 515},
            "writer_limitation": {"writer_disjoint_verified": False},
        }
        for name, value in (("config.json", config_raw), ("run_identity.json", json.dumps(identity).encode()),
                            ("report.json", json.dumps(report).encode())):
            (data / name).write_bytes(value)
        state["report_sha256"] = file_hash(data / "report.json")
        (data / "state.json").write_text(json.dumps(state), encoding="utf-8")
        (data / "sampling.jsonl").write_text("{}\n", encoding="utf-8")
        (data / "journal.sqlite3").write_bytes(b"sqlite fixture")
        recorded = {name: "f" * 64 for name in payload_names}
        for name in ("config.json", "run_identity.json", "manifest.jsonl", "report.json"):
            recorded[name] = file_hash(data / name) if name != "manifest.jsonl" else _sha(manifest_raw)
        (data / "hashes.json").write_text(json.dumps(recorded), encoding="utf-8")
        expected_files = {
            name: file_hash(data / name) for name in ("config.json", "run_identity.json", "report.json", "state.json", "hashes.json")
        }
        expected_files["manifest.jsonl"] = _sha(manifest_raw)
        approval_path = base / "approval.json"
        approval_path.write_text(json.dumps(approval), encoding="utf-8")
        receipt = {
            "schema": "e1-windows-acceptance-reuse-v1",
            "acceptance_origin": {"source": "test", "identity_embedded": False, "timestamp_embedded": False, "signature": "none"},
            "e1": {"files_sha256": expected_files, "recorded_payload_sha256": recorded,
                   "state": "COMPLETE", "report_sha256": expected_files["report.json"],
                   "config_sha256": config_hash, "run_identity_sha256": expected_files["run_identity.json"]},
            "e0": {"dataset_lock_sha256": _sha(e0_lock_raw)},
            "approval": {"sha256": file_hash(approval_path), "manifest_sha256": _sha(manifest_raw),
                         "human_data_qa_pass": True, "mnist_writer_limitation_accepted": True,
                         "human_qa_scope": approval["human_qa_scope"]},
        }
        receipt_path = base / "receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        return data, e0, approval_path, receipt_path, receipt, rows

    def test_training_input_loader_reuses_receipt_without_png_or_journal_sweep(self):
        with tempfile.TemporaryDirectory() as temp:
            data, e0, approval, receipt_path, receipt, expected_rows = self._fixture(Path(temp))
            with patch("experiments.e1.kaggle_training.validate_windows_acceptance_receipt", return_value=receipt):
                config, report, rows, val_rows, provenance = load_windows_accepted_training_inputs(
                    data, e0, approval, receipt_path, expected_e1_count=2, expected_e0_val_count=1
                )
            self.assertEqual(rows, expected_rows)
            self.assertEqual(len(val_rows), 1)
            self.assertEqual(val_rows[0]["png_sha256"], _sha((e0 / "images" / "val.png").read_bytes()))
            val_dataset = __import__("experiments.e1.train", fromlist=["e0_validation_data"]).e0_validation_data(val_rows, e0)
            image, class_id = val_dataset[0]
            self.assertEqual(tuple(image.shape), (1, 36, 36))
            self.assertEqual(class_id, encode_labels([3]))
            val_dataset.close()
            self.assertEqual(config["model_seed"], 42)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(provenance["mode"], "WINDOWS_ACCEPTANCE_REUSED")
            self.assertEqual(provenance["e1_pngs_preflight_scanned"], 0)
            self.assertFalse((data / expected_rows[1]["image_path"]).exists())
            # A fresh Kaggle kernel rebuilds in-memory state from the pinned receipt;
            # it must not fall back to the expensive full dataset verifier.
            with patch("experiments.e1.kaggle_training.validate_windows_acceptance_receipt", return_value=receipt), patch(
                "experiments.e1.kaggle_training.verify_completed_dataset", side_effect=AssertionError("full 120k audit must not run")
            ):
                _, report_again, rows_again, val_again, provenance_again = load_windows_accepted_training_inputs(
                    data, e0, approval, receipt_path, expected_e1_count=2, expected_e0_val_count=1
                )
            self.assertEqual(rows_again, expected_rows)
            self.assertEqual(len(val_again), 1)
            self.assertEqual(report_again["status"], "PASS")
            self.assertEqual(provenance_again["e1_pngs_preflight_scanned"], 0)

    def test_training_input_loader_rejects_manifest_or_e0_lock_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            data, e0, approval, receipt_path, receipt, rows = self._fixture(Path(temp))
            with patch("experiments.e1.kaggle_training.validate_windows_acceptance_receipt", return_value=receipt):
                original_manifest = (data / "manifest.jsonl").read_bytes()
                (data / "manifest.jsonl").write_bytes(original_manifest.replace(b"\n", b" \n"))
                with self.assertRaisesRegex(ValueError, "Manifest SHA"):
                    load_windows_accepted_training_inputs(data, e0, approval, receipt_path, expected_e1_count=2, expected_e0_val_count=1)
            with tempfile.TemporaryDirectory() as next_temp:
                data, e0, approval, receipt_path, receipt, rows = self._fixture(Path(next_temp))
                (e0 / "dataset_lock.json").write_text('{"manifest_hashes":{"val":"' + "0" * 64 + '"}}', encoding="utf-8")
                with patch("experiments.e1.kaggle_training.validate_windows_acceptance_receipt", return_value=receipt):
                    with self.assertRaisesRegex(ValueError, "E0 accepted lock SHA"):
                        load_windows_accepted_training_inputs(data, e0, approval, receipt_path, expected_e1_count=2, expected_e0_val_count=1)

    def test_e0_validation_reader_accepts_directory_or_zip_and_refuses_bad_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            png_buffer = BytesIO()
            Image.new("L", (36, 36), 64).save(png_buffer, format="PNG")
            png_bytes = png_buffer.getvalue()
            row = {"sample_id": "real-e0-val-1", "split": "val", "labels": [4], "class_id": encode_labels([4]),
                   "image_path": "images/v.png", "label_status": "labeled"}
            manifest = (json.dumps(row) + "\n").encode()
            lock = json.dumps({"manifest_hashes": {"val": _sha(manifest)},
                               "file_sha256": {"images/v.png": _sha(png_bytes)}}).encode()
            directory = base / "e0"
            (directory / "images").mkdir(parents=True)
            (directory / "dataset_lock.json").write_bytes(lock)
            (directory / "val.jsonl").write_bytes(manifest)
            (directory / "images" / "v.png").write_bytes(png_bytes)
            rows, _ = _read_locked_e0_validation(directory, _sha(lock), expected_count=1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["png_sha256"], _sha(png_bytes))
            archive = base / "e0.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("dataset_lock.json", lock)
                zipped.writestr("val.jsonl", manifest)
                zipped.writestr("images/v.png", png_bytes)
            zip_rows, _ = _read_locked_e0_validation(archive, _sha(lock), expected_count=1)
            self.assertEqual(len(zip_rows), 1)
            self.assertEqual(zip_rows[0]["png_sha256"], _sha(png_bytes))
            changed_manifest = manifest.replace(b'"val"', b'"changed"')
            changed_lock = json.dumps({"manifest_hashes": {"val": _sha(changed_manifest)}}).encode()
            (directory / "dataset_lock.json").write_bytes(changed_lock)
            (directory / "val.jsonl").write_bytes(manifest)
            with self.assertRaisesRegex(ValueError, "E0 validation Manifest SHA"):
                _read_locked_e0_validation(directory, _sha(changed_lock), expected_count=1)

    def test_e0_validation_rejects_hash_missing_from_lock_or_manifest_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            row = {"sample_id": "s1", "split": "val", "labels": [1], "class_id": encode_labels([1]),
                   "image_path": "images/one.png", "label_status": "labeled"}
            manifest = (json.dumps(row) + "\n").encode()
            lock = {"manifest_hashes": {"val": _sha(manifest)}, "file_sha256": {}}
            raw_lock = json.dumps(lock).encode()
            (base / "dataset_lock.json").write_bytes(raw_lock)
            (base / "val.jsonl").write_bytes(manifest)
            with self.assertRaisesRegex(ValueError, "Invalid E0 locked image hash"):
                _read_locked_e0_validation(base, _sha(raw_lock), expected_count=1)

            lock["file_sha256"]["images/one.png"] = "a" * 64
            row["png_sha256"] = "b" * 64
            conflict_manifest = (json.dumps(row) + "\n").encode()
            lock["manifest_hashes"]["val"] = _sha(conflict_manifest)
            raw_lock = json.dumps(lock).encode()
            (base / "dataset_lock.json").write_bytes(raw_lock)
            (base / "val.jsonl").write_bytes(conflict_manifest)
            with self.assertRaisesRegex(ValueError, "conflicts with dataset lock"):
                _read_locked_e0_validation(base, _sha(raw_lock), expected_count=1)


if __name__ == "__main__":
    unittest.main()

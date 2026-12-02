"""Dữ liệu và predictions MOCK để kiểm tra P05-B, không đo accuracy mô hình."""

import copy
import csv
from enum import Enum
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from overlap_digits.labels import encode_labels
from overlap_digits.predictions import (
    CSV_FIELDS, collect_predictions, load_evaluation_manifest,
    read_prediction_csv, validate_predictions, write_prediction_csv,
)
from overlap_digits.prediction_report import build_group_report, export_error_images, select_errors


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "manifest.jsonl"
        self.records = []
        for domain in ("synthetic", "real"):
            for labels in ([3], [3, 8], [3, 3]):
                i = len(self.records)
                self.records.append(dict(
                    schema_version="1", dataset_version="mock-only-v1", sample_id=f"mock-{i}",
                    split="test", domain=domain, labels=labels, class_id=encode_labels(labels),
                    digit_count=len(labels), source_ids=[f"mnist-test-{i * 2 + j:06d}" for j in range(len(labels))]
                    if domain == "synthetic" else [f"mock-original-{i}"], source_group=None,
                    seed=42 if domain == "synthetic" else None,
                    offsets=[[0, 0]] * len(labels) if domain == "synthetic" else None,
                    blend_mode="sum_clip" if domain == "synthetic" and len(labels) == 2 else None,
                    overlap_ratio=.2 if domain == "synthetic" and len(labels) == 2 else None,
                    overlap_bin="medium" if domain == "synthetic" and len(labels) == 2 else None,
                    overlap_pixels=2 if domain == "synthetic" and len(labels) == 2 else None,
                    config_id="configs/mock.json", image_path=f"images/mock-{i}.png",
                    label_status="verified", exclusion_reason=None))
        (self.root / "images").mkdir()
        for record in self.records:
            Image.new("L", (36, 36), color=127).save(self.root / record["image_path"])
        self.save_manifest()
        self.rows = [dict(run_id="mock-run", sample_id=r["sample_id"], true_class_id=r["class_id"],
                          pred_class_id=r["class_id"], inference_ms=1., status="ok") for r in self.records]
        self.rows[1].update(pred_class_id=encode_labels([3, 3]))
        self.rows[2].update(pred_class_id=None, inference_ms=None, status="error")

    def save_manifest(self, **kwargs):
        self.path.write_text("\n".join(json.dumps(r) for r in self.records) + "\n", encoding="utf-8")
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.manifest = load_evaluation_manifest(self.path, expected_sha256=self.sha,
                                                dataset_version="mock-only-v1", split="test", **kwargs)

    def validate(self, rows):
        return validate_predictions(rows, self.manifest, run_id="mock-run")

    def test_csv_roundtrip_preserves_error_and_schema(self):
        path = self.root / "predictions.csv"
        self.assertEqual(write_prediction_csv(path, reversed(self.rows), self.manifest, run_id="mock-run"), 6)
        actual = read_prediction_csv(path, self.manifest, run_id="mock-run")
        self.assertEqual(actual, list(reversed(self.rows)))
        with path.open(newline="", encoding="utf-8") as handle:
            raw = list(csv.reader(handle))
        self.assertEqual(raw[0], list(CSV_FIELDS))
        self.assertEqual(raw[4][3:5], ["", ""])
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_prediction_csv(path, self.rows, self.manifest, run_id="mock-run")
        self.assertEqual(before, path.read_bytes())

    def test_csv_roundtrip_normalizes_fraction_timing(self):
        """Timing Real hợp lệ phải xuất dạng số reader đọc được, kể cả dòng lỗi."""
        self.rows[0]["inference_ms"] = Fraction(1, 2)
        self.rows[2]["inference_ms"] = Fraction(1, 3)
        before = copy.deepcopy(self.rows)
        path = self.root / "fraction.csv"
        self.assertEqual(write_prediction_csv(path, self.rows, self.manifest,
                                              run_id="mock-run"), 6)
        actual = read_prediction_csv(path, self.manifest, run_id="mock-run")
        expected = [row | {"inference_ms": float(row["inference_ms"])
                           if row["inference_ms"] is not None else None}
                    for row in self.rows]
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0]["inference_ms"], 0.5)
        self.assertEqual(actual[2]["status"], "error")
        self.assertIsNone(actual[2]["pred_class_id"])
        self.assertEqual(self.rows, before)
        with path.open(newline="", encoding="utf-8") as handle:
            raw = list(csv.DictReader(handle))
        self.assertEqual(raw[0]["inference_ms"], "0.5")
        self.assertNotIn("/", raw[2]["inference_ms"])

    def test_coverage_true_labels_and_run_validation(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]],
                     self.rows + [self.rows[0] | {"sample_id": "extra"}],
                     [self.rows[0] | {"true_class_id": 0}] + self.rows[1:],
                     [self.rows[0] | {"run_id": "other"}] + self.rows[1:]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.validate(rows)
        path = self.root / "invalid.csv"
        with self.assertRaises(ValueError):
            write_prediction_csv(path, self.rows[:-1], self.manifest, run_id="mock-run")
        self.assertFalse(path.exists())

    def test_invalid_values_and_fields(self):
        changes = [dict(pred_class_id=x) for x in (True, -1, 65, 3., "3", None)]
        changes += [dict(inference_ms=x) for x in (True, -1, float("nan"), float("inf"), "1", None)]
        changes += [dict(true_class_id=True), dict(status="excluded"), dict(sample_id=""),
                    dict(status="error", pred_class_id=3), dict(extra=1)]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate([self.rows[0] | change] + self.rows[1:])
        row = dict(self.rows[0]); del row["status"]
        with self.assertRaises(ValueError):
            self.validate([row] + self.rows[1:])

    def test_csv_parser_rejects_malformed_rows(self):
        path = self.root / "bad.csv"
        cases = ["other,header\nx,y\n",
                 ",".join(CSV_FIELDS) + "\nmock-run,mock-0,3\n",
                 ",".join(CSV_FIELDS) + "\nmock-run,mock-0,3,3,1,ok,extra\n",
                 ",".join(CSV_FIELDS) + "\nmock-run,mock-0,3,3.0,1,ok\n"]
        for text in cases:
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_prediction_csv(path, self.manifest, run_id="mock-run")

    def test_manifest_lock_version_split_and_duplicates(self):
        for changes in (dict(expected_sha256="0" * 64), dict(dataset_version="other"), dict(split="val")):
            kwargs = dict(expected_sha256=self.sha, dataset_version="mock-only-v1", split="test") | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_evaluation_manifest(self.path, **kwargs)
        old = self.manifest
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            validate_predictions(self.rows, old, run_id="mock-run")
        self.records.append(copy.deepcopy(self.records[0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.save_manifest()

    def test_label_status_requires_explicit_mock_opt_in(self):
        self.records[0]["label_status"] = "pending"
        with self.assertRaises(ValueError):
            self.save_manifest()
        self.save_manifest(allow_pending=True)
        report = build_group_report(self.rows, self.manifest, run_id="mock-run", mock=True)
        self.assertTrue(report["pending_labels_allowed"])
        with self.assertRaisesRegex(ValueError, "verified"):
            build_group_report(self.rows, self.manifest, run_id="mock-run", checkpoint_ref="mock.pt")
        self.records[0].update(label_status="excluded", exclusion_reason="unusable mock")
        with self.assertRaises(ValueError):
            self.save_manifest(allow_pending=True)

    def test_collect_mock_adapter_retains_failed_and_invalid_predictions(self):
        calls = []
        def predict_mock(sample_id, image_path):
            calls.append((sample_id, image_path))
            if sample_id == "mock-1":
                raise OSError("sensitive text must not be logged")
            return True if sample_id == "mock-2" else 3
        rows, diagnostics = collect_predictions(self.manifest, run_id="mock-run", predict_one=predict_mock)
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["status"] for r in rows], ["ok", "error", "error", "ok", "ok", "ok"])
        self.assertEqual(diagnostics, [dict(sample_id="mock-1", exception_type="OSError"),
                                       dict(sample_id="mock-2", exception_type="ValueError")])
        self.assertTrue(all(r["inference_ms"] >= 0 for r in rows))
        self.assertEqual(len(calls), 6)

    def test_group_frame_has_all_six_groups_and_p05a_metrics(self):
        report = build_group_report(self.rows, self.manifest, run_id="mock-run", mock=True)
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(report["manifest_sha256"], self.sha)
        self.assertEqual(report["N"], 6)
        self.assertEqual([g["N"] for g in report["groups"]], [1] * 6)
        self.assertEqual([g["all_label_accuracy"] for g in report["groups"]], [1, 0, 0, 1, 1, 1])
        self.assertEqual([g["digit_count_accuracy"] for g in report["groups"]], [1, 1, 0, 1, 1, 1])
        self.assertTrue(all(g["metrics_status"] == "provided" for g in report["groups"]))
        self.assertEqual(report["metrics_provider"],
                         "overlap_digits.metrics:all_label_accuracy,digit_count_accuracy")
        self.assertEqual(sum(g["error_count"] for g in report["groups"]), 1)
        with self.assertRaisesRegex(ValueError, "checkpoint_ref"):
            build_group_report(self.rows, self.manifest, run_id="mock-run")

    def test_p05a_group_integration_hand_calculated_with_error_rows(self):
        """Mỗi nhóm có 3 mẫu: đúng, sai cùng số chữ số, error → 1/3 và 2/3."""
        records, rows = [], []
        for record in self.records:
            labels = record["labels"]
            wrong = encode_labels([4] if len(labels) == 1 else [4, 5])
            for suffix, prediction, status in (("correct", record["class_id"], "ok"),
                                                ("wrong", wrong, "ok"),
                                                ("error", None, "error")):
                sid = record["sample_id"] + "-" + suffix
                records.append(copy.deepcopy(record) | {"sample_id": sid})
                rows.append(dict(run_id="mock-run", sample_id=sid,
                                 true_class_id=record["class_id"], pred_class_id=prediction,
                                 inference_ms=None if status == "error" else 1., status=status))
        self.records = records
        self.save_manifest()
        before = copy.deepcopy(rows)
        report = build_group_report(list(reversed(rows)), self.manifest,
                                    run_id="mock-run", mock=True)
        self.assertEqual(report["N"], 18)
        for group in report["groups"]:
            self.assertEqual(group["N"], 3)
            self.assertEqual(group["error_count"], 1)
            self.assertAlmostEqual(group["all_label_accuracy"], 1 / 3)
            self.assertAlmostEqual(group["digit_count_accuracy"], 2 / 3)
        self.assertEqual(rows, before)

    def test_p05a_strenum_statuses_match_literal_strings_without_mutation(self):
        """Kiểm thử StrEnum thật khi Python cung cấp kiểu này (3.11+)."""
        try:
            from enum import StrEnum
        except ImportError:
            self.skipTest("enum.StrEnum requires Python 3.11+")
        class Status(StrEnum):
            OK = "ok"
            ERROR = "error"
        self.assert_status_report_matches_literals(Status)

    def test_p05a_string_enum_statuses_match_literal_strings_without_mutation(self):
        """Enum kế thừa str giữ regression hoạt động trên Python 3.10+."""
        class Status(str, Enum):
            OK = "ok"
            ERROR = "error"
        self.assert_status_report_matches_literals(Status)

    def assert_status_report_matches_literals(self, Status):
        expected = build_group_report(self.rows, self.manifest, run_id="mock-run", mock=True)
        rows = [row | {"status": Status(row["status"])} for row in self.rows]
        before = copy.deepcopy(rows)
        self.validate(rows)
        actual = build_group_report(rows, self.manifest, run_id="mock-run", mock=True)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["N"], 6)
        self.assertEqual([g["N"] for g in actual["groups"]], [1] * 6)
        self.assertEqual([g["error_count"] for g in actual["groups"]], [0, 0, 1, 0, 0, 0])
        self.assertEqual([g["all_label_accuracy"] for g in actual["groups"]], [1, 0, 0, 1, 1, 1])
        self.assertEqual([g["digit_count_accuracy"] for g in actual["groups"]], [1, 1, 0, 1, 1, 1])
        self.assertEqual(rows, before)
        for row, original in zip(rows, before):
            self.assertIs(row["status"], original["status"])
            self.assertIs(type(row["status"]), Status)

        errors = [row | dict(status=Status.ERROR, pred_class_id=None, inference_ms=None)
                  for row in rows]
        before_errors = copy.deepcopy(errors)
        literal_errors = [row | {"status": "error"} for row in errors]
        error_report = build_group_report(errors, self.manifest, run_id="mock-run", mock=True)
        self.assertEqual(error_report, build_group_report(
            literal_errors, self.manifest, run_id="mock-run", mock=True))
        self.assertEqual(error_report["N"], 6)
        for group in error_report["groups"]:
            self.assertEqual(group["N"], 1)
            self.assertEqual(group["error_count"], 1)
            self.assertEqual(group["all_label_accuracy"], 0.)
            self.assertEqual(group["digit_count_accuracy"], 0.)
            self.assertEqual(group["metrics_status"], "provided")
        self.assertEqual(errors, before_errors)
        self.assertTrue(all(row["status"] is Status.ERROR for row in errors))

    def test_p05a_all_errors_stay_in_denominator(self):
        """Nhóm toàn lỗi có N>0 và accuracy 0, không biến thành nhóm rỗng."""
        rows = [row | dict(status="error", pred_class_id=None, inference_ms=None)
                for row in self.rows]
        report = build_group_report(rows, self.manifest, run_id="mock-run", mock=True)
        self.assertEqual(report["N"], 6)
        for group in report["groups"]:
            self.assertEqual(group["N"], 1)
            self.assertEqual(group["error_count"], 1)
            self.assertEqual(group["all_label_accuracy"], 0.)
            self.assertEqual(group["digit_count_accuracy"], 0.)
            self.assertEqual(group["metrics_status"], "provided")

    def test_mock_metrics_adapter_receives_errors_without_reimplementing_metrics(self):
        calls = []
        # Bảng kết quả mock tính tay; không phải implementation metrics P05-A.
        expected = {"mock-0": (1., 1.), "mock-1": (0., 1.), "mock-2": (0., 0.),
                    "mock-3": (1., 1.), "mock-4": (1., 1.), "mock-5": (1., 1.)}
        def mock_metrics(rows):
            calls.extend(copy.deepcopy(rows))
            a, d = expected[rows[0]["sample_id"]]
            rows[0]["run_id"] = "mutation must not escape adapter"
            return dict(N=1, all_label_accuracy=a, digit_count_accuracy=d)
        before = copy.deepcopy(self.rows)
        report = build_group_report(self.rows, self.manifest, run_id="mock-run", mock=True,
                                    metrics_fn=mock_metrics, metrics_provider="MOCK hand-calculated fixture")
        self.assertEqual(self.rows, before)
        self.assertEqual(len(calls), 6)
        self.assertEqual(sum(r["status"] == "error" for r in calls), 1)
        self.assertEqual([g["all_label_accuracy"] for g in report["groups"]], [1, 0, 0, 1, 1, 1])
        self.assertEqual([g["digit_count_accuracy"] for g in report["groups"]], [1, 1, 0, 1, 1, 1])
        for output in (dict(N=0, all_label_accuracy=1, digit_count_accuracy=1),
                       dict(N=1, all_label_accuracy=1, digit_count_accuracy=1),
                       dict(N=1, all_label_accuracy=float("nan"), digit_count_accuracy=1)):
            with self.subTest(output=output), self.assertRaises(ValueError):
                build_group_report(self.rows, self.manifest, run_id="mock-run", mock=True,
                                   metrics_fn=lambda rows: output, metrics_provider="MOCK invalid")

    def test_empty_groups_have_N_zero_and_null_accuracy(self):
        self.records = self.records[:3]; self.rows = self.rows[:3]; self.save_manifest()
        report = build_group_report(self.rows, self.manifest, run_id="mock-run", mock=True)
        self.assertEqual([g["N"] for g in report["groups"]], [1, 1, 1, 0, 0, 0])
        self.assertTrue(all(g["metrics_status"] == "empty" for g in report["groups"][3:]))

    def test_error_selection_and_raw_image_copy_are_deterministic(self):
        report = select_errors(list(reversed(self.rows)), self.manifest, run_id="mock-run")
        self.assertEqual(report["total_errors"], 2)
        self.assertEqual([r["sample_id"] for r in report["selected"]], ["mock-1", "mock-2"])
        self.assertEqual(report["selected"][0]["predicted_labels"], [3, 3])
        self.assertIsNone(report["selected"][1]["predicted_labels"])
        destination = self.root / "error-images"
        copied = export_error_images(destination, self.rows, self.manifest, run_id="mock-run")
        for row in copied["selected"]:
            self.assertEqual((destination / row["copied_image"]).read_bytes(),
                             (self.root / row["image_path"]).read_bytes())
        self.assertEqual(json.loads((destination / "index.json").read_text())["total_errors"], 2)
        with self.assertRaises(FileExistsError):
            export_error_images(destination, self.rows, self.manifest, run_id="mock-run")
        limited = select_errors(self.rows, self.manifest, run_id="mock-run", limit=1)
        self.assertEqual(len(limited["selected"]), 1)
        self.assertEqual(limited["total_errors"], 2)

    def test_missing_error_image_keeps_record(self):
        (self.root / self.records[1]["image_path"]).unlink()
        report = export_error_images(self.root / "missing", self.rows, self.manifest, run_id="mock-run")
        self.assertEqual(report["total_errors"], 2)
        self.assertEqual(report["selected"][0]["image_status"], "unavailable")
        self.assertIsNone(report["selected"][0]["copied_image"])

    def test_default_selection_keeps_twenty_of_twenty_five_errors(self):
        template = self.records[0]
        self.records = [copy.deepcopy(template) | {"sample_id": f"mock-{i:02d}"} for i in range(25)]
        self.save_manifest()
        rows = [self.rows[0] | dict(sample_id=r["sample_id"], status="error",
                                    pred_class_id=None, inference_ms=None) for r in self.records]
        report = select_errors(list(reversed(rows)), self.manifest, run_id="mock-run")
        self.assertEqual(report["total_errors"], 25)
        self.assertEqual(len(report["selected"]), 20)
        self.assertEqual([r["sample_id"] for r in report["selected"]],
                         [f"mock-{i:02d}" for i in range(20)])

    def test_unsafe_and_corrupt_images_are_not_copied(self):
        for number, path in enumerate(("C:/private.png", "images/corrupt.png")):
            self.records[1]["image_path"] = path
            if number:
                (self.root / path).write_bytes(b"MOCK invalid PNG")
            self.save_manifest()
            report = export_error_images(self.root / f"unsafe-{number}", self.rows,
                                          self.manifest, run_id="mock-run")
            self.assertEqual(report["selected"][0]["image_status"], "unavailable")
            self.assertIsNone(report["selected"][0]["copied_image"])

    def test_png_bad_idat_crc_keeps_record_and_continues_export(self):
        """PNG còn đọc header nhưng CRC sai phải thành unavailable, không dừng export."""
        source = self.root / self.records[1]["image_path"]
        damaged = bytearray(source.read_bytes())
        position = 8
        while position < len(damaged):
            length = int.from_bytes(damaged[position:position + 4], "big")
            if damaged[position + 4:position + 8] == b"IDAT":
                damaged[position + 8 + length] ^= 1
                break
            position += 12 + length
        else:
            self.fail("PNG fixture must contain an IDAT chunk")
        source.write_bytes(damaged)
        with Image.open(source) as image, self.assertRaises(SyntaxError):
            image.verify()

        destination = self.root / "crc-error"
        report = export_error_images(destination, self.rows, self.manifest, run_id="mock-run")
        self.assertEqual(report["total_errors"], 2)
        first, second = report["selected"]
        self.assertEqual(first["sample_id"], "mock-1")
        self.assertEqual(first["image_status"], "unavailable")
        self.assertEqual(first["image_error_type"], "SyntaxError")
        self.assertIsNone(first["copied_image"])
        self.assertEqual(second["image_status"], "copied")
        self.assertEqual((destination / second["copied_image"]).read_bytes(),
                         (self.root / second["image_path"]).read_bytes())
        self.assertEqual(json.loads((destination / "index.json").read_text(encoding="utf-8")), report)
        self.assertEqual(source.read_bytes(), bytes(damaged))

    def test_syntax_error_outside_image_check_is_not_swallowed(self):
        """SyntaxError ở bước copy không thuộc ngoại lệ hỏng ảnh cần phục hồi."""
        with patch("overlap_digits.prediction_report.shutil.copyfile", side_effect=SyntaxError("copy defect")):
            with self.assertRaisesRegex(SyntaxError, "copy defect"):
                export_error_images(self.root / "copy-defect", self.rows, self.manifest, run_id="mock-run")


if __name__ == "__main__":
    unittest.main()

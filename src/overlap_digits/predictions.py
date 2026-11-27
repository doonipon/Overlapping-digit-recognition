"""Prediction CSV v1: khóa manifest, kiểm tra coverage và giữ dòng lỗi."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
from time import perf_counter

from overlap_digits.data.manifest import validate_manifest_record
from overlap_digits.labels import CLASS_COUNT


CSV_FIELDS = ("run_id", "sample_id", "true_class_id", "pred_class_id", "inference_ms", "status")


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _class_id(value):
    if type(value) is not int or not 0 <= value < CLASS_COUNT:
        raise ValueError("class ID must be a Python integer in 0..64")


@dataclass(frozen=True)
class EvaluationManifest:
    """Manifest đã khóa bằng hash bytes; đọc lại để phát hiện thay đổi giữa run."""

    path: Path
    sha256: str
    dataset_version: str
    split: str
    allow_pending: bool = False

    def records(self):
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError("evaluation Manifest hash changed")
        rows = [validate_manifest_record(json.loads(line))
                for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
        if not rows:
            raise ValueError("evaluation Manifest must not be empty")
        seen = set()
        for row in rows:
            if row["dataset_version"] != self.dataset_version or row["split"] != self.split:
                raise ValueError("Manifest dataset version or split does not match run")
            if row["sample_id"] in seen:
                raise ValueError("duplicate Manifest sample_id")
            seen.add(row["sample_id"])
            allowed = ("verified", "pending") if self.allow_pending else ("verified",)
            if row["label_status"] not in allowed:
                raise ValueError("evaluation requires verified labels; pending needs explicit opt-in")
        return rows


def load_evaluation_manifest(path, *, expected_sha256, dataset_version, split,
                             allow_pending=False):
    """Hash kỳ vọng phải lấy từ run/config đã khóa, không tự khóa theo file hiện tại."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 hex string")
    _text(dataset_version, "dataset_version")
    if split not in ("train", "val", "test") or type(allow_pending) is not bool:
        raise ValueError("invalid split or allow_pending flag")
    snapshot = EvaluationManifest(Path(path).resolve(), expected_sha256, dataset_version,
                                  split, allow_pending)
    snapshot.records()
    return snapshot


def validate_predictions(rows, manifest, *, run_id):
    """Một run phải phủ đúng tập sample_id và nhãn thật của manifest, kể cả error."""
    _text(run_id, "run_id")
    expected = {row["sample_id"]: row for row in manifest.records()}
    validated, seen = [], set()
    for raw in rows:
        if not isinstance(raw, dict) or set(raw) != set(CSV_FIELDS):
            raise ValueError("prediction row must have exactly the six CSV v1 fields")
        row = dict(raw)
        _text(row["sample_id"], "sample_id")
        if row["run_id"] != run_id:
            raise ValueError("prediction run_id does not match run")
        sid = row["sample_id"]
        if sid in seen or sid not in expected:
            raise ValueError("duplicate or unexpected prediction sample_id")
        seen.add(sid)
        _class_id(row["true_class_id"])
        if row["true_class_id"] != expected[sid]["class_id"]:
            raise ValueError("true_class_id does not match Manifest")
        if row["status"] not in ("ok", "error"):
            raise ValueError("prediction status must be ok or error")
        if row["status"] == "ok":
            _class_id(row["pred_class_id"])
            if row["inference_ms"] is None:
                raise ValueError("successful prediction requires inference_ms")
        elif row["pred_class_id"] is not None:
            raise ValueError("error prediction must have null pred_class_id")
        ms = row["inference_ms"]
        if ms is not None and (isinstance(ms, bool) or not isinstance(ms, Real)
                               or not math.isfinite(ms) or ms < 0):
            raise ValueError("inference_ms must be nonnegative and finite, or null on error")
        validated.append(row)
    if seen != set(expected):
        raise ValueError("missing prediction sample_id")
    return validated


def write_prediction_csv(path, rows, manifest, *, run_id):
    """Kiểm tra toàn bộ trước khi tạo file mới; không ghi đè output cũ."""
    rows = validate_predictions(rows, manifest, run_id=run_id)
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(
            row | {"inference_ms": float(row["inference_ms"])
                   if row["inference_ms"] is not None else None}
            for row in rows
        )
    return len(rows)


def read_prediction_csv(path, manifest, *, run_id):
    """CSV để ô rỗng cho null; không ép float/bool thành class ID."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError("unexpected Prediction CSV v1 header")
        for row in reader:
            if set(row) != set(CSV_FIELDS) or any(value is None for value in row.values()):
                raise ValueError("CSV row has missing or extra columns")
            for name in ("true_class_id", "pred_class_id"):
                value = row[name]
                if name == "pred_class_id" and value == "":
                    row[name] = None
                elif not re.fullmatch(r"[0-9]+", value):
                    raise ValueError("CSV class ID must be an integer")
                else:
                    row[name] = int(value)
            row["inference_ms"] = float(row["inference_ms"]) if row["inference_ms"] != "" else None
            rows.append(row)
    return validate_predictions(rows, manifest, run_id=run_id)


def collect_predictions(manifest, *, run_id, predict_one):
    """Adapter trả Python class ID; chỉ nhận sample_id/image_path, không nhận nhãn thật.

    Timing là wall time của callback. GPU adapter phải tự đồng bộ nếu dùng GPU.
    Lỗi callback hoặc output sai được giữ thành error; chỉ lưu exception type
    ở diagnostics, không ghi thông báo có thể chứa credential hoặc đường dẫn riêng.
    """
    _text(run_id, "run_id")
    rows, diagnostics = [], []
    for record in manifest.records():
        started = perf_counter()
        try:
            prediction = predict_one(record["sample_id"], record["image_path"])
            _class_id(prediction)
            status = "ok"
        except Exception as error:
            prediction, status = None, "error"
            diagnostics.append({"sample_id": record["sample_id"], "exception_type": type(error).__name__})
        rows.append(dict(run_id=run_id, sample_id=record["sample_id"],
                         true_class_id=record["class_id"], pred_class_id=prediction,
                         inference_ms=(perf_counter() - started) * 1000, status=status))
    return validate_predictions(rows, manifest, run_id=run_id), diagnostics

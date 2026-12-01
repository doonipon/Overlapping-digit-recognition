"""Báo cáo P05-B dùng hai metrics P05-A, không tự cài lại công thức."""

from copy import deepcopy
import json
import math
from numbers import Real
from pathlib import Path, PureWindowsPath
import shutil

from PIL import Image

from overlap_digits.labels import decode_class_id
from overlap_digits.metrics import all_label_accuracy, digit_count_accuracy
from overlap_digits.predictions import validate_predictions


DOMAINS = ("synthetic", "real")
DIGIT_GROUPS = ("single", "double_diff", "double_same")


def digit_group(record):
    labels = record["labels"]
    return "single" if len(labels) == 1 else "double_same" if labels[0] == labels[1] else "double_diff"


def p05a_metrics(rows):
    """Chuyển đủ dòng, kể cả error, sang giao diện metrics P05-A đã merge."""
    true_ids = [row["true_class_id"] for row in rows]
    pred_ids = [row["pred_class_id"] for row in rows]
    # P05-B đã validate giá trị; dùng str thuần cho hợp đồng kiểu chặt của P05-A.
    statuses = ["ok" if row["status"] == "ok" else "error" for row in rows]
    return dict(N=len(rows),
                all_label_accuracy=all_label_accuracy(true_ids, pred_ids, statuses),
                digit_count_accuracy=digit_count_accuracy(true_ids, pred_ids, statuses))


def build_group_report(rows, manifest, *, run_id, metrics_fn=None,
                       metrics_provider=None, mock=False, checkpoint_ref=None):
    """Adapter metrics(rows) trả N và hai accuracy; phải tính error là sai.

    Mặc định dùng P05-A thật; nhóm N=0 để null và không gọi metric batch rỗng.
    Callback tùy chọn nhận bản sao đầy đủ, bao gồm error, để kiểm thử adapter.
    """
    if type(mock) is not bool:
        raise ValueError("mock must be bool")
    if metrics_fn is None:
        metrics_fn = p05a_metrics
        metrics_provider = "overlap_digits.metrics:all_label_accuracy,digit_count_accuracy"
    if metrics_fn is not None and (not callable(metrics_fn) or not isinstance(metrics_provider, str)
                                    or not metrics_provider.strip()):
        raise ValueError("metrics adapter needs a callable and provider identifier")
    if not mock and (not isinstance(checkpoint_ref, str) or not checkpoint_ref.strip()):
        raise ValueError("non-mock report requires checkpoint_ref from the locked run")
    rows = validate_predictions(rows, manifest, run_id=run_id)
    records = {record["sample_id"]: record for record in manifest.records()}
    if not mock and any(record["label_status"] != "verified" for record in records.values()):
        raise ValueError("non-mock report requires verified evaluation labels")
    groups = []
    for domain in DOMAINS:
        for group in DIGIT_GROUPS:
            subset = [row for row in rows if records[row["sample_id"]]["domain"] == domain
                      and digit_group(records[row["sample_id"]]) == group]
            result = dict(domain=domain, group=group, N=len(subset),
                          error_count=sum(row["status"] == "error" for row in subset),
                          all_label_accuracy=None, digit_count_accuracy=None,
                          metrics_status="empty" if not subset else "pending_p05a")
            if metrics_fn is not None and subset:
                metrics = metrics_fn(deepcopy(subset))
                if not isinstance(metrics, dict) or type(metrics.get("N")) is not int or metrics["N"] != len(subset):
                    raise ValueError("metrics adapter must preserve N including error rows")
                for name in ("all_label_accuracy", "digit_count_accuracy"):
                    value = metrics.get(name)
                    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("metrics adapter must return finite accuracies in [0,1]")
                    if value > (len(subset) - result["error_count"]) / len(subset) + 1e-12:
                        raise ValueError("metrics adapter cannot count processing errors as correct")
                    result[name] = value
                result["metrics_status"] = "provided"
            groups.append(result)
    return dict(run_id=run_id, mode="mock" if mock else "evaluation",
                dataset_version=manifest.dataset_version, manifest_sha256=manifest.sha256,
                split=manifest.split, pending_labels_allowed=manifest.allow_pending,
                checkpoint_ref=checkpoint_ref, metrics_provider=metrics_provider,
                purpose="report_only; no checkpoint/config selection from test results",
                N=len(rows), groups=groups)


def select_errors(rows, manifest, *, run_id, limit=20):
    """Chọn lỗi theo sample_id tăng dần, kể cả lỗi xử lý; không chọn theo độ dễ nhìn."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive Python integer")
    rows = validate_predictions(rows, manifest, run_id=run_id)
    records = {record["sample_id"]: record for record in manifest.records()}
    errors = sorted((row for row in rows if row["status"] == "error"
                     or row["pred_class_id"] != row["true_class_id"]), key=lambda row: row["sample_id"])
    selected = []
    for row in errors[:limit]:
        record = records[row["sample_id"]]
        selected.append(dict(sample_id=row["sample_id"], status=row["status"],
                             true_labels=record["labels"],
                             predicted_labels=decode_class_id(row["pred_class_id"]) if row["status"] == "ok" else None,
                             domain=record["domain"], group=digit_group(record),
                             overlap_bin=record["overlap_bin"], image_path=record["image_path"]))
    return dict(run_id=run_id, manifest_sha256=manifest.sha256, total_errors=len(errors),
                selection_rule="sample_id ascending (lexicographic), first limit, includes processing errors",
                limit=limit, selected=selected)


def export_error_images(output_dir, rows, manifest, *, run_id, limit=20):
    """Chép nguyên ảnh, kèm index nhãn; ảnh thiếu không bị loại khỏi báo cáo lỗi."""
    report = select_errors(rows, manifest, run_id=run_id, limit=limit)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=False)
    root = manifest.path.parent.resolve()
    for number, row in enumerate(report["selected"], 1):
        row["copied_image"] = None
        try:
            relative = row["image_path"]
            if relative is None:
                raise FileNotFoundError("reconstructible synthetic has no saved PNG")
            if PureWindowsPath(relative).drive:
                raise ValueError("image path must not have a Windows drive")
            source = (root / relative).resolve()
            if not source.is_relative_to(root):
                raise ValueError("image path escapes Manifest directory")
            filename = f"{number:04d}{source.suffix}"
            try:
                with Image.open(source) as image:
                    image.verify()
            except SyntaxError as error:
                # Pillow có thể báo CRC PNG sai bằng SyntaxError khi verify.
                row["image_status"] = "unavailable"
                row["image_error_type"] = type(error).__name__
                continue
            shutil.copyfile(source, target / filename)
            row["copied_image"] = filename
            row["image_status"] = "copied"
        except (OSError, ValueError) as error:
            row["image_status"] = "unavailable"
            row["image_error_type"] = type(error).__name__
    with (target / "index.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return report

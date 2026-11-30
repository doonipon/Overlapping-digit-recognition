"""Chuẩn bị bộ ảnh P06-A và so sánh preprocessing chỉ trên real-dev."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageOps, __version__ as pillow_version
import torch

from overlap_digits.data.manifest import validate_manifest_record, write_manifest_jsonl
from overlap_digits.labels import decode_class_id, encode_labels, normalize_labels
from overlap_digits.preprocessing import PreprocessingConfig, preprocess_image


FIELDS = (
    "sample_id", "image_path", "source_id", "source_group", "method", "session",
    "labels", "difficulty", "reviewer", "label_status", "exclusion_reason", "variant",
)
SPLITS = ("val", "test")
GROUPS = ("single", "double_diff", "double_same")
DIFFICULTIES = ("none", "low", "medium", "high")


def _sha(data):
    """Băm bytes thành SHA-256 dạng hex để ràng buộc nội dung artifact với báo cáo."""
    return hashlib.sha256(data).hexdigest()


def _write_json(path, payload):
    """Ghi payload JSON hữu hạn vào path mới, báo lỗi nếu đường dẫn đã tồn tại."""
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _relative_file(root, name):
    """Giải đường dẫn POSIX tương đối trong data root và từ chối đường dẫn thoát root kể cả qua liên kết."""
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or ".." in relative.parts
            or any(c in name for c in ("\\", ":", "\0"))):
        raise ValueError("đường dẫn phải tương đối và nằm trong thư mục dữ liệu")
    target = (root / relative).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("đường dẫn phải trỏ tới file trong thư mục dữ liệu")
    return target


def _opaque_id(value):
    """Kiểm tra mã nội bộ chữ thường dùng cho mẫu, nguồn, nhóm và tên cấu hình."""
    return re.fullmatch(r"[a-z][a-z0-9_-]*", value) is not None


def _label_group(class_id):
    """Đổi class ID theo mapping chuẩn sang nhóm đơn, đôi lặp hoặc đôi khác."""
    labels = decode_class_id(class_id)
    if len(labels) == 1:
        return "single"
    return "double_same" if labels[0] == labels[1] else "double_diff"


def _read_metadata(path, root):
    """Đọc CSV UTF-8, kiểm tra từng hàng và ảnh, trả mẫu hợp lệ, danh sách lỗi và hash CSV gốc."""
    issues, samples, seen = [], [], set()
    raw = path.read_bytes()
    with BytesIO(raw) as buffer:
        with TextIOWrapper(buffer, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("header CSV phải khớp template")
            for row in reader:
                try:
                    if None in row or None in row.values():
                        raise ValueError("sai số cột CSV")
                    row = {key: value.strip() for key, value in row.items()}
                    sid = row["sample_id"]
                    if not _opaque_id(sid) or sid in seen:
                        raise ValueError("sample_id không hợp lệ hoặc bị trùng")
                    seen.add(sid)
                    status = row["label_status"]
                    if status not in ("pending", "verified", "excluded"):
                        raise ValueError("label_status không hợp lệ")
                    if bool(row["exclusion_reason"]) != (status == "excluded"):
                        raise ValueError("exclusion_reason chỉ dành cho ảnh excluded")
                    if not all(_opaque_id(row[k]) for k in ("source_id", "source_group")):
                        raise ValueError("thiếu hoặc sai mã nguồn/nhóm người viết")
                    if row["method"] not in ("paint", "paper_photo"):
                        raise ValueError("method phải là paint hoặc paper_photo")
                    if row["variant"] not in ("", "yes"):
                        raise ValueError("variant phải trống hoặc yes")
                    reviewer = row["reviewer"]
                    if reviewer and (not _opaque_id(reviewer) or reviewer == row["source_group"]):
                        raise ValueError("reviewer phải khác mã người viết")
                    if status == "verified" and not reviewer:
                        raise ValueError("ảnh verified thiếu người kiểm tra chéo")
                    labels = None
                    if row["labels"] or status == "verified":
                        if not re.fullmatch(r"[0-9](?:\s+[0-9])?", row["labels"]):
                            raise ValueError("labels cần một hoặc hai chữ số, cách nhau bằng khoảng trắng")
                        labels = normalize_labels([int(value) for value in row["labels"].split()])
                    difficulty = row["difficulty"]
                    is_double = labels is not None and len(labels) == 2
                    if difficulty and not is_double:
                        raise ValueError(f"{sid}: difficulty ch? ?p d?ng cho ?nh ??i")
                    if difficulty and difficulty not in DIFFICULTIES:
                        raise ValueError(f"{sid}: difficulty ph?i l? none, low, medium ho?c high")
                    if status == "verified" and is_double and not difficulty:
                        raise ValueError(f"{sid}: ?nh ??i verified thi?u difficulty")
                    if row["image_path"]:
                        relative = PurePosixPath(row["image_path"])
                        if relative.stem != sid:
                            raise ValueError("tên ảnh phải dùng sample_id")
                        if status == "excluded":
                            if relative.is_absolute() or ".." in relative.parts or any(
                                char in row["image_path"] for char in ("\\", ":", "\0")
                            ):
                                raise ValueError("đường dẫn ảnh excluded không an toàn")
                        else:
                            data = _relative_file(root, row["image_path"]).read_bytes()
                            try:
                                with Image.open(BytesIO(data)) as image:
                                    image.verify()
                                with Image.open(BytesIO(data)) as image:
                                    image.load()
                            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                                raise ValueError("ảnh hỏng hoặc không đọc được") from None
                            row["sha256"] = _sha(data)
                    elif status != "excluded":
                        raise ValueError("thiếu đường dẫn ảnh")
                    row["labels"] = labels
                    samples.append(row)
                except (ValueError, OSError, RuntimeError) as exc:
                    message = str(exc) if isinstance(exc, ValueError) else "ảnh thiếu hoặc đường dẫn không đọc được"
                    issues.append(f"dòng {reader.line_num}: {message}")
    if not samples and not issues:
        issues.append("CSV chưa có mẫu")
    return sorted(samples, key=lambda row: row["sample_id"]), issues, _sha(raw)


def _check_sources(samples, allocation):
    """Trả lỗi trùng bytes, sai nhóm, thiếu allocation hoặc biến thể không nhất quán với ảnh gốc."""
    issues, source_ids, hashes = [], {}, {}
    for row in samples:
        if row["label_status"] == "excluded":
            continue
        source = row["source_id"]
        related = source_ids.setdefault(source, [])
        related.append(row)
        digest = row["sha256"]
        sid = row["sample_id"]
        if digest in hashes:
            issues.append(f"{sid}: trùng hash với {hashes[digest]}")
        hashes[digest] = sid
        if row["label_status"] == "verified" and allocation is not None:
            if row["source_group"] not in allocation:
                issues.append(f"{sid}: nhóm nguồn chưa được chỉ định split")
    for source, rows in source_ids.items():
        if len({row["source_group"] for row in rows}) != 1:
            issues.append(f"{source}: cùng source_id xuất hiện ở nhiều nhóm người viết")
        if sum(row["variant"] == "" for row in rows) != 1:
            issues.append(f"{source}: cần đúng một ảnh gốc cho source_id")
        labels = {tuple(row["labels"]) for row in rows if row["label_status"] == "verified"}
        if len(labels) > 1:
            issues.append(f"{source}: nhãn verified của ảnh gốc và biến thể khác nhau")
    return issues


def _record(row, allocation, version, config_id):
    """Tạo bản ghi Manifest real từ metadata verified, allocation theo nhóm và config ID."""
    labels = row["labels"]
    return validate_manifest_record({
        "schema_version": "1", "dataset_version": version, "sample_id": row["sample_id"],
        "split": allocation[row["source_group"]], "domain": "real", "labels": labels,
        "class_id": encode_labels(labels), "digit_count": len(labels),
        "source_ids": [row["source_id"]], "source_group": row["source_group"],
        "seed": None, "offsets": None, "blend_mode": None, "overlap_ratio": None,
        "overlap_bin": None, "overlap_pixels": None, "config_id": config_id,
        "image_path": row["image_path"], "label_status": row["label_status"],
        "exclusion_reason": None,
    })


def write_template(path):
    """Tạo CSV trống để điền metadata thu thập."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(FIELDS)


def _split_lock_path(root, version):
    """Tạo đường dẫn khóa trong data root từ dataset version hợp lệ."""
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", version):
        raise ValueError("dataset version không hợp lệ")
    return root / f".p06-split-{version}.json"


def _finalization_paths(root, version):
    """Dùng cùng định danh version của khóa split cho khóa và quyền finalize mới."""
    _split_lock_path(root, version)
    return (root / f".p06-final-{version}.json", root / f".p06-ready-{version}.json")


def _publish_json(root, path, payload, *, replace=False):
    """Xuất JSON hoàn chỉnh cùng filesystem, với hard link độc quyền khi tạo mới."""
    with TemporaryDirectory(dir=root) as work:
        staged = Path(work) / "lock.json"
        _write_json(staged, payload)
        with staged.open("r+b") as handle:
            os.fsync(handle.fileno())
        if replace:
            os.replace(staged, path)
        else:
            os.link(staged, path)


def _split_identity(report):
    """Lấy các trường định danh split phải khớp khi prepare lại hoặc finalize."""
    return {key: report[key] for key in (
        "mode", "dataset_version", "metadata_sha256", "config_id", "config_sha256",
        "allocation", "verification",
    )} | {"splits": {name: {key: report["splits"][name][key] for key in ("samples", "sha256")}
                    for name in SPLITS}}


def _verify_split_lock(root, report):
    """Đối chiếu định danh báo cáo với khóa đã lưu, trả SHA-256 khóa nếu hợp lệ."""
    path = _split_lock_path(root, report["dataset_version"])
    raw = path.read_bytes()
    if report.get("errors") or json.loads(raw) != _split_identity(report):
        raise ValueError("báo cáo không khớp khóa split đã lưu")
    return _sha(raw)


def _emit_manifests(root, prefix, rows, report_path, report, *, lock=False):
    """Dựng và xuất Manifest cùng báo cáo bằng hard link không ghi đè, có thể tạo khóa split."""
    new_split_lock = None
    with TemporaryDirectory(dir=root) as work:
        scratch = Path(work)
        manifests = {}
        for split in SPLITS:
            name = f"{prefix}-{split}.jsonl"
            staged = scratch / name
            write_manifest_jsonl(rows[split], staged)
            manifests[root / name] = staged
            report["splits"][split].update(manifest=name, sha256=_sha(staged.read_bytes()))
        with report_path.open("x", encoding="utf-8", newline="\n") as handle:
            created = [report_path]
            try:
                if lock:
                    lock_path = _split_lock_path(root, report["dataset_version"])
                    snapshot = scratch / "split-lock.json"
                    _write_json(snapshot, _split_identity(report))
                    try:
                        os.link(snapshot, lock_path)
                        new_split_lock = lock_path
                    except FileExistsError:
                        _verify_split_lock(root, report)
                for path, staged in manifests.items():
                    os.link(staged, path)
                    created.append(path)
                json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            except Exception:
                handle.close()
                for path in created:
                    path.unlink()
                raise
    if new_split_lock is not None:
        _, ready = _finalization_paths(root, report["dataset_version"])
        _publish_json(root, ready, {"split_lock_sha256": _sha(new_split_lock.read_bytes())})


def prepare(root, metadata, report_path, *, allocation_path=None, config_id=None,
            version=None, prefix=None, mock=False):
    """Kiểm tra metadata, rồi xuất manifest verified nếu có phân bổ được duyệt."""
    root = root.resolve(strict=True)
    samples, issues, metadata_hash = _read_metadata(metadata, root)
    allocation, config_hash = None, None
    if allocation_path is not None:
        if (not version or (version.upper().startswith("MOCK-") != mock)
                or not prefix or not _opaque_id(prefix)):
            raise ValueError("cần version hợp lệ, tiền tố output và MOCK- cho dữ liệu mock")
        _split_lock_path(root, version)
        if not config_id:
            raise ValueError("cần đường dẫn config tương đối")
        config_data = _relative_file(root, config_id).read_bytes()
        _capsnet_config(json.loads(config_data))
        config_hash = _sha(config_data)
        allocation = json.loads(allocation_path.read_text(encoding="utf-8-sig"))
        if (not isinstance(allocation, dict) or not allocation
                or any(not _opaque_id(group) or split not in SPLITS
                       for group, split in allocation.items())):
            raise ValueError("allocation phải ánh xạ mã người viết sang val/test")
    issues.extend(_check_sources(samples, allocation))
    verified = [row for row in samples if row["label_status"] == "verified"]
    status = Counter(row["label_status"] for row in samples)
    report = {
        "mode": "MOCK" if mock else "real", "dataset_version": version,
        "metadata_sha256": metadata_hash, "config_id": config_id, "config_sha256": config_hash,
        "allocation": allocation, "label_status": {key: status[key] for key in
                                                   ("pending", "verified", "excluded")},
        "groups_verified": {key: sum(_label_group(encode_labels(row["labels"])) == key
                                     for row in verified) for key in GROUPS},
        "verification": {row["sample_id"]: {key: row.get(key) for key in
                         ("label_status", "reviewer", "difficulty", "sha256", "exclusion_reason")}
                         for row in samples},
        "errors": issues, "warnings": [], "splits": {}, "leakage": None,
    }
    if allocation is not None and not issues:
        split_rows = {split: [] for split in SPLITS}
        for row in verified:
            record = _record(row, allocation, version, config_id)
            split_rows[record["split"]].append(record)
        for split, records in split_rows.items():
            counts = Counter(_label_group(row["class_id"]) for row in records)
            groups = {row["source_group"] for row in records}
            report["splits"][split] = {
                "samples": len(records), "source_groups": len(groups),
                "label_groups": {key: counts[key] for key in GROUPS},
            }
            if not records:
                issues.append(f"{split}: không có mẫu verified")
            if len(groups) < 2 or any(counts[key] < 5 for key in GROUPS):
                report["warnings"].append(f"{split}: ít nhóm nguồn hoặc ít mẫu trong nhóm nhãn")
        left, right = (split_rows[split] for split in SPLITS)
        verification = report["verification"]
        leakage = {
            "source_id": sorted({row["source_ids"][0] for row in left}
                                & {row["source_ids"][0] for row in right}),
            "source_group": sorted({row["source_group"] for row in left}
                                   & {row["source_group"] for row in right}),
            "sha256": sorted({verification[row["sample_id"]]["sha256"] for row in left}
                             & {verification[row["sample_id"]]["sha256"] for row in right}),
        }
        report["leakage"] = leakage
        emitted = [row["sample_id"] for records in split_rows.values() for row in records]
        expected = {row["sample_id"] for row in verified}
        if any(leakage.values()) or len(emitted) != len(expected) or set(emitted) != expected:
            issues.append("split bị leakage hoặc sai coverage")
    if allocation is not None and not issues:
        _emit_manifests(root, prefix, split_rows, report_path, report, lock=True)
    else:
        _write_json(report_path, report)
    if issues:
        raise ValueError(f"kiểm tra thất bại ({len(issues)} lỗi), xem báo cáo")
    return report


def _capsnet_config(values):
    """Tạo config từ JSON và kiểm tra canvas 36×36 theo hợp đồng CapsNet."""
    config = PreprocessingConfig(**values)
    if config.canvas_size != 36:
        raise ValueError("cấu hình P06-A cho CapsNet cần canvas_size=36")
    return config


def _montage(output, rows, config_names, limit):
    # Giữ thứ tự mã mẫu trong mỗi tầng nhóm nhãn/độ khó; giữ cả mẫu lỗi.
    """Tạo bảng ảnh trước/sau theo nhóm nhãn và độ khó, trả danh sách ID được minh họa."""
    strata = {}
    for row in rows:
        if row["config"] != "baseline":
            continue
        strata.setdefault((row["group"], row["difficulty"]), []).append(row)
    chosen = sorted({row["sample_id"] for group in strata.values()
                     for row in group[:limit]})
    selection = set(chosen)
    width = 195
    for name in config_names:
        items = [row for row in rows if row["config"] == name and row["sample_id"] in selection]
        canvas = Image.new("RGB", (2 * width, 28 + 110 * len(items)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((5, 5), f"{name} | before / after", fill="black")
        for index, row in enumerate(items):
            y = 28 + 110 * index
            info = f'{row["sample_id"]} | {row["group"]} | {row["difficulty"] or "-"}'
            draw.text((5, y), info, fill="black")
            draw.text((5, y + 15), f'{row["status"]} | {row.get("shape", "-")}', fill="black")
            for key, left in (("before", 5), ("after", width + 5)):
                if row.get(key):
                    with Image.open(output / row[key]) as image:
                        thumb = ImageOps.contain(image.convert("RGB"), (width - 10, 76))
                        canvas.paste(thumb, (left, y + 30))
        canvas.save(output / f"montage-{name}.png")
    return chosen


def compare(manifest, split_report, output, candidates=None, *, limit=2, source_ref):
    """So sánh cấu hình có baseline trên toàn bộ Manifest real-dev đã pin."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit phải là số nguyên dương")
    if not re.fullmatch(r"[0-9a-f]{7,40}(?:\+worktree)?", source_ref):
        raise ValueError("source_ref cần Git SHA, hậu tố +worktree nếu có sửa local")
    root = manifest.parent.resolve(strict=True)
    raw = manifest.read_bytes()
    report_bytes = split_report.read_bytes()
    split = json.loads(report_bytes)
    if split.get("errors") or split.get("splits", {}).get("val", {}).get("sha256") != _sha(raw):
        raise ValueError("chỉ nhận Manifest real-dev đúng hash trong báo cáo split hợp lệ")
    records = [validate_manifest_record(json.loads(line)) for line in raw.splitlines() if line.strip()]
    if (not records or len({r["sample_id"] for r in records}) != len(records)
            or len(records) != split["splits"]["val"]["samples"]
            or any(r["domain"] != "real" or r["split"] != "val" or
                   r["label_status"] != "verified" or r["dataset_version"] != split["dataset_version"]
                   or r["config_id"] != split["config_id"] or not _opaque_id(r["sample_id"])
                   for r in records)):
        raise ValueError("Manifest cần chứa duy nhất ảnh real-dev verified của bộ dữ liệu đã pin")
    if _sha(_relative_file(root, split["config_id"]).read_bytes()) != split["config_sha256"]:
        raise ValueError("config dataset đã thay đổi")
    lock_hash = _verify_split_lock(root, split)
    configs = {"baseline": PreprocessingConfig()}
    if candidates is not None:
        provided = json.loads(candidates.read_text(encoding="utf-8-sig"))
        if not isinstance(provided, dict):
            raise ValueError("candidates phải là JSON object")
        for name, values in provided.items():
            if not _opaque_id(name) or name in configs:
                raise ValueError("tên ứng viên không hợp lệ hoặc trùng baseline")
            configs[name] = _capsnet_config(values)
    output.mkdir()
    for name, config in configs.items():
        _write_json(output / f"config-{name}.json", config.to_dict())
        (output / f"renders-{name}").mkdir()
    rows = []
    for record in sorted(records, key=lambda row: row["sample_id"]):
        sid = record["sample_id"]
        meta = split["verification"][sid]
        common = {"sample_id": sid, "group": _label_group(record["class_id"]),
                  "difficulty": meta["difficulty"], "before": None, "image_sha256": None}
        try:
            data = _relative_file(root, record["image_path"]).read_bytes()
            common["image_sha256"] = _sha(data)
            if common["image_sha256"] != meta["sha256"]:
                raise ValueError("hash ảnh đã thay đổi")
            with Image.open(BytesIO(data)) as image:
                image = ImageOps.exif_transpose(image)
                display_image = image.convert("RGBA")
                white = Image.new("RGBA", image.size, "white")
                before = f"before-{sid}.png"
                Image.alpha_composite(white, display_image).convert("RGB").save(output / before)
                common["before"] = before
                for name, config in configs.items():
                    row = dict(common, config=name, status="error")
                    try:
                        tensor = preprocess_image(image, config)
                        shape = list(tensor.shape)
                        finite = bool(torch.isfinite(tensor).all())
                        low, high = float(tensor.min()), float(tensor.max())
                        deterministic = torch.equal(tensor, preprocess_image(image, config))
                        if (shape != [1, 36, 36] or tensor.dtype != torch.float32 or not finite
                                or not 0 <= low <= high <= 1 or not deterministic):
                            raise ValueError("tensor sai hợp đồng")
                        after = f"renders-{name}/{sid}-after.png"
                        pixels = (tensor[0].numpy() * 255).round().astype(np.uint8)
                        Image.fromarray(pixels).save(output / after)
                        row.update(status="ok", after=after, shape=shape, dtype=str(tensor.dtype),
                                   finite=finite, minimum=low, maximum=high, deterministic=deterministic)
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        row["error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                    rows.append(row)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            rows.extend(dict(common, config=name, status="error", error=error) for name in configs)
    expected = {(record["sample_id"], name) for record in records for name in configs}
    actual = [(row["sample_id"], row["config"]) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError("coverage sai: cần đúng một kết quả cho mỗi cặp mẫu/config")
    chosen = _montage(output, rows, configs, limit)
    result = {"mode": split["mode"], "dataset_version": split["dataset_version"],
              "split_lock_sha256": lock_hash, "source_ref": source_ref, "manifest_sha256": _sha(raw),
              "split_report_sha256": _sha(report_bytes), "selected_config": None,
              "environment": {"python": platform.python_version(), "system": platform.system(),
                              "torch": torch.__version__, "numpy": np.__version__, "pillow": pillow_version},
              "configs": {name: {"sha256": _sha((output / f"config-{name}.json").read_bytes()),
                                 **{status: sum(r["status"] == status and r["config"] == name for r in rows)
                                    for status in ("ok", "error")}} for name in configs},
              "montage_policy": "sample_id tăng dần, tối đa limit mẫu mỗi nhóm nhãn/độ khó",
              "montage_limit": limit, "montage_sample_ids": chosen, "rows": rows}
    _write_json(output / "comparison.json", result)
    return result


def _finalization_inputs(root, metadata, split_report, comparison, *,
                         comparison_sha256, config_name, config_id):
    """Xác minh provenance và dựng nội dung Manifest kỳ vọng trong bộ nhớ."""
    if not _opaque_id(config_name):
        raise ValueError("tên config không hợp lệ")
    split_bytes = split_report.read_bytes()
    split = json.loads(split_bytes)
    lock_hash = _verify_split_lock(root, split)
    samples, issues, metadata_hash = _read_metadata(metadata, root)
    if metadata_hash != split["metadata_sha256"]:
        raise ValueError("hash collection đã thay đổi sau prepare")
    if issues or _check_sources(samples, split["allocation"]):
        raise ValueError("collection không còn hợp lệ theo allocation đã khóa")
    compared = comparison.read_bytes()
    if _sha(compared) != comparison_sha256:
        raise ValueError("SHA-256 comparison không khớp quyết định lựa chọn")
    result = json.loads(compared)
    expected = {
        "mode": split["mode"],
        "dataset_version": split["dataset_version"],
        "split_lock_sha256": lock_hash,
        "split_report_sha256": _sha(split_bytes),
        "manifest_sha256": split["splits"]["val"]["sha256"],
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("provenance comparison không khớp split đã khóa")
    planning_config = _relative_file(root, split["config_id"]).read_bytes()
    if _sha(planning_config) != split["config_sha256"]:
        raise ValueError("config dataset đã thay đổi")
    config = _relative_file(root, config_id).read_bytes()
    _capsnet_config(json.loads(config))
    config_hash = _sha(config)
    selected = result.get("configs", {}).get(config_name)
    if selected is None or selected.get("sha256") != config_hash:
        raise ValueError("config đã chọn không khớp comparison")

    rows = {}
    verified = [row for row in samples if row["label_status"] == "verified"]
    for name in SPLITS:
        spec = split["splits"][name]
        raw = _relative_file(root, spec["manifest"]).read_bytes()
        if _sha(raw) != spec["sha256"]:
            raise ValueError(f"Manifest {name} không khớp khóa split")
        records = [validate_manifest_record(json.loads(line)) for line in raw.splitlines()]
        for record in records:
            sample = split["verification"][record["sample_id"]]
            if _sha(_relative_file(root, record["image_path"]).read_bytes()) != sample["sha256"]:
                raise ValueError("hash ảnh đã thay đổi sau prepare")
        planned = [_record(row, split["allocation"], split["dataset_version"], split["config_id"])
                   for row in verified if split["allocation"].get(row["source_group"]) == name]
        if records != planned:
            raise ValueError(f"Manifest {name} không khớp collection và allocation")
        rows[name] = [dict(record, config_id=config_id) for record in records]

    selected_rows = [row for row in result["rows"] if row["config"] == config_name]
    counts = Counter(row["status"] for row in selected_rows)
    expected_ids = {record["sample_id"] for record in rows["val"]}
    if (len(selected_rows) != len(expected_ids)
            or {row["sample_id"] for row in selected_rows} != expected_ids
            or set(counts) - {"ok", "error"}
            or any(selected.get(status) != counts[status] for status in ("ok", "error"))):
        raise ValueError("coverage config đã chọn không khớp real-dev")
    report = dict(expected, comparison_sha256=comparison_sha256, selected_config=config_name,
                  metadata_sha256=split["metadata_sha256"], allocation=split["allocation"],
                  planning_manifest_hashes={name: split["splits"][name]["sha256"] for name in SPLITS},
                  config_id=config_id, config_sha256=config_hash, coverage=dict(counts),
                  splits={name: {"samples": len(rows[name])} for name in SPLITS})
    return rows, report


def _finalization_record(report, report_path, report_hash):
    """Tạo định danh của bộ artifact chính thức và hash provenance."""
    return {
        "format_version": 1, "status": "finalized",
        **{key: report[key] for key in (
            "dataset_version", "metadata_sha256", "split_lock_sha256",
            "comparison_sha256", "selected_config", "config_id", "config_sha256", "splits",
        )},
        "final_report": report_path.name,
        "final_report_sha256": report_hash,
    }


def finalize(root, metadata, split_report, comparison, report_path, *,
             comparison_sha256, config_name, config_id, prefix):
    """Giữ chỗ độc quyền theo version trước khi xuất bộ Manifest chính thức."""
    root = root.resolve(strict=True)
    if not _opaque_id(prefix):
        raise ValueError("prefix không hợp lệ")
    rows, report = _finalization_inputs(
        root, metadata, split_report, comparison, comparison_sha256=comparison_sha256,
        config_name=config_name, config_id=config_id)
    version = report["dataset_version"]
    lock, ready = _finalization_paths(root, version)
    if lock.exists():
        status = json.loads(lock.read_bytes()).get("status")
        raise FileExistsError(f"{version}: khóa finalize đã tồn tại ({status}); xem hướng dẫn xác minh")
    if not ready.is_file() or json.loads(ready.read_bytes()) != {
            "split_lock_sha256": report["split_lock_sha256"]}:
        raise ValueError(f"{version}: split lịch sử cần adoption trước khi dùng")
    if report_path.exists() or any((root / f"{prefix}-{name}.jsonl").exists() for name in SPLITS):
        raise FileExistsError("output finalize đã tồn tại")
    pending = dict(report, format_version=1, status="pending", final_report=report_path.name,
                   intended_manifests={name: f"{prefix}-{name}.jsonl" for name in SPLITS})
    _publish_json(root, lock, pending)
    _emit_manifests(root, prefix, rows, report_path, report)
    _publish_json(root, lock, _finalization_record(report, report_path, _sha(report_path.read_bytes())),
                  replace=True)
    return report


def adopt_finalization(root, metadata, split_report, comparison, report_path, *,
                       report_sha256, verify_only=False):
    """Xác minh hoặc đăng ký bộ artifact qua báo cáo finalize đã được pin hash."""
    root = root.resolve(strict=True)
    raw = report_path.read_bytes()
    if _sha(raw) != report_sha256:
        raise ValueError("SHA-256 báo cáo finalize không khớp evidence")
    official = json.loads(raw)
    rows, expected = _finalization_inputs(
        root, metadata, split_report, comparison, comparison_sha256=official["comparison_sha256"],
        config_name=official["selected_config"], config_id=official["config_id"])
    if expected != dict(official, splits={name: {"samples": official["splits"][name]["samples"]}
                                        for name in SPLITS}):
        raise ValueError("provenance báo cáo finalize không khớp artifact")
    for name, spec in official["splits"].items():
        manifest = _relative_file(root, spec["manifest"]).read_bytes()
        if _sha(manifest) != spec["sha256"]:
            raise ValueError(f"SHA-256 Manifest cuối {name} không khớp")
        if [validate_manifest_record(json.loads(line)) for line in manifest.splitlines()] != rows[name]:
            raise ValueError(f"Manifest cuối {name} không khớp split và config")
    record = _finalization_record(official, report_path, report_sha256)
    lock, _ = _finalization_paths(root, record["dataset_version"])
    if verify_only:
        if json.loads(lock.read_bytes()) != record:
            raise ValueError("artifact không khớp khóa finalize đã đăng ký")
        return record

    # Manifest do pipeline cũ xuất nằm trong root, dù báo cáo ở vị trí tùy chọn.
    split = json.loads(split_report.read_bytes())
    for name in SPLITS:
        allowed_hashes = {split["splits"][name]["sha256"], official["splits"][name]["sha256"]}
        for path in root.glob(f"*-{name}.jsonl"):
            blob = path.read_bytes()
            if _sha(blob) not in allowed_hashes and any(
                    json.loads(line).get("dataset_version") == record["dataset_version"]
                    for line in blob.splitlines()):
                raise ValueError(f"Manifest {name} mâu thuẫn với bộ artifact được duyệt")
    _publish_json(root, lock, record)
    return record


def main(argv=None):
    """Phân tích đối số CLI, gọi pipeline tương ứng và trả mã thoát cho shell."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template")
    template.add_argument("output", type=Path)
    for command in ("check", "prepare"):
        data = commands.add_parser(command)
        data.add_argument("root", type=Path)
        data.add_argument("metadata", type=Path)
        data.add_argument("report", type=Path)
        data.add_argument("--mock", action="store_true")
        if command == "prepare":
            data.add_argument("--allocation", required=True, type=Path)
            data.add_argument("--config", required=True)
            data.add_argument("--version", required=True)
            data.add_argument("--prefix", required=True)
    dev = commands.add_parser("compare")
    dev.add_argument("manifest", type=Path)
    dev.add_argument("split_report", type=Path)
    dev.add_argument("output", type=Path)
    dev.add_argument("--candidates", type=Path)
    dev.add_argument("--limit", type=int, default=2)
    dev.add_argument("--source-ref", required=True)
    final = commands.add_parser("finalize")
    for name in ("root", "metadata", "split_report", "comparison", "report"):
        final.add_argument(name, type=Path)
    for name in ("comparison-sha256", "config-name", "config-id", "prefix"):
        final.add_argument("--" + name, required=True)
    adoption = commands.add_parser("adopt")
    for name in ("root", "metadata", "split_report", "comparison", "report"):
        adoption.add_argument(name, type=Path)
    adoption.add_argument("--report-sha256", required=True)
    adoption.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "template":
            write_template(args.output)
        elif args.command == "compare":
            compare(args.manifest, args.split_report, args.output, args.candidates,
                    limit=args.limit, source_ref=args.source_ref)
        elif args.command == "finalize":
            finalize(args.root, args.metadata, args.split_report, args.comparison, args.report,
                     comparison_sha256=args.comparison_sha256, config_name=args.config_name,
                     config_id=args.config_id, prefix=args.prefix)
        elif args.command == "adopt":
            adopt_finalization(args.root, args.metadata, args.split_report, args.comparison,
                               args.report, report_sha256=args.report_sha256,
                               verify_only=args.verify_only)
        else:
            prepare(args.root, args.metadata, args.report, mock=args.mock,
                    allocation_path=getattr(args, "allocation", None),
                    config_id=getattr(args, "config", None), version=getattr(args, "version", None),
                    prefix=getattr(args, "prefix", None))
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        print(f"P06-A: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

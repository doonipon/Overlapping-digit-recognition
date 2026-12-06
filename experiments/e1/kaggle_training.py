"""Kaggle-only helpers for pinned E1 inputs and durable epoch checkpoints.

This module never creates or changes an E1 dataset or Manifest. It validates
an existing completed run and packages completed training epochs for a private Kaggle Dataset checkpoint sink.
Read-back uses the latest artifact plus exact receipt hashes; Kaggle API 2.0.2
does not expose the dataset-view/version enumeration used by older drafts.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import sqlite3
import shutil
import tempfile
import time
from typing import Any
import zipfile

import torch
from PIL import Image

from overlap_digits.labels import encode_labels
from overlap_digits.training.checkpoint import validate_checkpoint


SNAPSHOT_SCHEMA = "e1-kaggle-checkpoint-snapshot-v1"
CHECKPOINT_FILES = (
    "best.pt",
    "last.pt",
    "history.json",
    "benchmark.json",
    "best_validation.json",
)
SNAPSHOT_FILES = frozenset((*CHECKPOINT_FILES, "checkpoint_receipt.json", "checkpoint_receipt.sha256"))
DATASET_HASH_FILES = (
    "config.json",
    "run_identity.json",
    "manifest.jsonl",
    "report.json",
    "sampling.jsonl",
    "journal.sqlite3",
)
E1_ACCEPTED_SAMPLE_COUNT = 120_000


def sha256_file(path: str | Path) -> str:
    """Tính SHA-256 streaming để không nạp artifact lớn vào RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_windows_acceptance_receipt(receipt: Any) -> dict[str, Any]:
    """Kiểm tra receipt Windows đã được pin vào source bundle, không tái audit dataset."""
    if not isinstance(receipt, dict) or receipt.get("schema") != "e1-windows-acceptance-reuse-v1":
        raise ValueError("Windows acceptance receipt schema mismatch")
    origin = receipt.get("acceptance_origin", {})
    if not isinstance(origin.get("source"), str) or not origin["source"].strip():
        raise ValueError("Windows acceptance provenance is missing")
    if origin.get("identity_embedded") is not False or origin.get("timestamp_embedded") is not False or origin.get("signature") != "none":
        raise ValueError("Windows acceptance receipt must not invent reviewer identity, time, or signature")

    accepted = receipt.get("windows_acceptance", {})
    if accepted.get("status") != "PASS" or accepted.get("sample_count") != E1_ACCEPTED_SAMPLE_COUNT or accepted.get("png_count") != E1_ACCEPTED_SAMPLE_COUNT:
        raise ValueError("Windows evidence does not record a COMPLETE 120,000-sample run")
    if accepted.get("replay_verified") != E1_ACCEPTED_SAMPLE_COUNT or accepted.get("journal_integrity") != "ok":
        raise ValueError("Windows evidence is missing replay or journal acceptance")
    if accepted.get("groups") != {"single": 10_000, "different": 90_000, "repeated": 20_000}:
        raise ValueError("Windows evidence group quotas do not match the accepted dataset")
    if accepted.get("overlap_bins") != {"none": 27_500, "low": 27_500, "medium": 27_500, "high": 27_500}:
        raise ValueError("Windows evidence overlap quotas do not match the accepted dataset")
    if accepted.get("classes") != 65 or accepted.get("class_counts") != {"single_classes_0_to_9": 1000, "pair_classes_10_to_64": 2000}:
        raise ValueError("Windows evidence class quota is missing or inconsistent")
    source_audit = accepted.get("source_audit", {})
    if source_audit.get("cross_split_groups") != [] or source_audit.get("writer_disjoint_verified") is not False or source_audit.get("test_pixels_read") is not False:
        raise ValueError("Windows source/test-set acceptance or limitation is inconsistent")
    qa = accepted.get("human_qa", {})
    if qa.get("status") != "PASS" or qa.get("samples_reviewed") != 515 or any(qa.get(name) != "515/515 PASS" for name in ("readability", "label_correctness", "image_quality")):
        raise ValueError("Windows evidence does not record Human QA 515/515")
    if qa.get("covers_entire_120000_dataset_individually") is not False:
        raise ValueError("Human QA scope must retain its 515-sample limitation")

    e1 = receipt.get("e1", {})
    file_hashes = e1.get("files_sha256", {})
    required_pins = {"config.json", "run_identity.json", "manifest.jsonl", "report.json", "state.json", "hashes.json"}
    if set(file_hashes) != required_pins or any(not _is_sha256(value) for value in file_hashes.values()):
        raise ValueError("Windows E1 metadata SHA pins are incomplete")
    recorded = e1.get("recorded_payload_sha256", {})
    if set(recorded) != set(DATASET_HASH_FILES) or any(not _is_sha256(value) for value in recorded.values()):
        raise ValueError("Windows E1 payload hash record is incomplete")
    for name in ("config.json", "run_identity.json", "manifest.jsonl", "report.json"):
        if file_hashes[name] != recorded[name]:
            raise ValueError("Windows E1 metadata pin differs from accepted payload hash: " + name)
    if e1.get("state") != "COMPLETE" or e1.get("report_sha256") != file_hashes["report.json"] or e1.get("config_sha256") != file_hashes["config.json"] or e1.get("run_identity_sha256") != file_hashes["run_identity.json"]:
        raise ValueError("Windows E1 state/report/config identity is inconsistent")

    approval = receipt.get("approval", {})
    if not _is_sha256(approval.get("sha256")) or approval.get("manifest_sha256") != file_hashes["manifest.jsonl"] or approval.get("human_data_qa_pass") is not True or approval.get("mnist_writer_limitation_accepted") is not True:
        raise ValueError("Owner approval is missing or not bound to the accepted E1 data")
    e0 = receipt.get("e0", {})
    if e0.get("dataset_lock_sha256") != "7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120":
        raise ValueError("Accepted E0 lock SHA mismatch")
    if not _is_sha256(e0.get("windows_original_zip_sha256")):
        raise ValueError("Windows E0 original-archive evidence is missing")
    if e0.get("generation_run_identity_original_zip", "").startswith("PASS"):
        raise ValueError("Do not conflate E1 generation provenance with later E0 ZIP verification")
    return receipt


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _verify_png_bytes(path: Path) -> str:
    """Đọc PNG đúng một lần; dùng cùng byte để băm và kiểm tra hợp đồng ảnh."""
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    with Image.open(BytesIO(payload)) as opened:
        if opened.format != "PNG" or opened.mode != "L" or opened.size != (36, 36):
            raise ValueError("PNG contract mismatch")
        opened.verify()
    return digest


def verify_source_bundle(
    source_zip: str | Path,
    *,
    expected_sha256: str,
    expected_base_commit: str,
    destination: str | Path,
) -> dict[str, Any]:
    """Xác minh archive code pin và mọi file trước khi giải nén an toàn."""
    archive_path = Path(source_zip)
    target = Path(destination)
    if sha256_file(archive_path) != expected_sha256:
        raise ValueError("Source bundle SHA-256 mismatch")
    if target.exists():
        raise FileExistsError("Thư mục source extraction đã tồn tại")
    target.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            if len(names) != len(set(names)):
                raise ValueError("Source archive có tên file trùng")
            if any(item.is_dir() for item in infos):
                raise ValueError("Source archive phải dùng danh sách file rõ ràng")
            manifest_name = "source_manifest.json"
            if names.count(manifest_name) != 1:
                raise ValueError("Source archive thiếu source_manifest.json")
            manifest = json.loads(archive.read(manifest_name))
            expected_files = manifest.get("files")
            if not isinstance(expected_files, dict) or manifest.get("base_commit") != expected_base_commit:
                raise ValueError("Source manifest/base commit không khớp")
            if set(names) != set(expected_files) | {manifest_name}:
                raise ValueError("Source archive có file thừa hoặc thiếu")
            for name, expected in expected_files.items():
                posix = PurePosixPath(name)
                if posix.is_absolute() or ".." in posix.parts or not posix.parts:
                    raise ValueError(f"Source archive có path không an toàn: {name}")
                info = archive.getinfo(name)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"Source archive có symlink: {name}")
                payload = archive.read(name)
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError(f"Source file hash mismatch: {name}")
                output = target.joinpath(*posix.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(payload)
            (target / manifest_name).write_bytes(archive.read(manifest_name))
        return manifest
    except Exception:
        shutil.rmtree(target)
        raise


def verify_source_directory(
    source_dir: str | Path,
    *,
    expected_manifest_sha256: str,
    expected_base_commit: str,
    destination: str | Path,
) -> dict[str, Any]:
    """Verify a pinned extracted source tree and copy it without repacking.

    The pinned source_manifest and every payload file are checked. Since the
    original archive is absent, this proves payload integrity but cannot prove
    the SHA-256 of the original ZIP container.
    """
    source_input = Path(source_dir)
    target = Path(destination)
    if source_input.is_symlink() or not source_input.is_dir():
        raise ValueError("Source directory must be a real directory")
    source = source_input.resolve()
    if target.exists():
        raise FileExistsError("Source extraction target already exists")
    manifest_path = source / "source_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("Extracted source is missing source_manifest.json")
    if sha256_file(manifest_path) != expected_manifest_sha256:
        raise ValueError("Source manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict) or manifest.get("base_commit") != expected_base_commit:
        raise ValueError("Source manifest/base commit mismatch")
    if not expected_files:
        raise ValueError("Source manifest has no payload files")

    expected_names = {"source_manifest.json"}
    for name in expected_files:
        posix = PurePosixPath(name)
        if posix.is_absolute() or ".." in posix.parts or not posix.parts or "\\" in name:
            raise ValueError(f"Unsafe source path: {name}")
        expected_names.add(posix.as_posix())
    actual_names: set[str] = set()
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlink in extracted source directory")
        if path.is_file():
            actual_names.add(path.relative_to(source).as_posix())
    if actual_names != expected_names:
        raise ValueError("Extracted source file set differs from pinned manifest")

    target.mkdir(parents=True, exist_ok=False)
    try:
        for name, expected in expected_files.items():
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError(f"Malformed source file SHA-256: {name}")
            posix = PurePosixPath(name)
            source_file = source.joinpath(*posix.parts)
            if not source_file.is_file() or sha256_file(source_file) != expected:
                raise ValueError(f"Source payload hash mismatch: {name}")
            target_file = target.joinpath(*posix.parts)
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target_file)
            if sha256_file(target_file) != expected:
                raise ValueError(f"Copied source payload hash mismatch: {name}")
        copied_manifest = target / "source_manifest.json"
        shutil.copyfile(manifest_path, copied_manifest)
        if sha256_file(copied_manifest) != expected_manifest_sha256:
            raise ValueError("Copied source manifest hash mismatch")
        return manifest
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def verify_completed_dataset(
    data_dir: str | Path,
    *,
    expected_hashes: dict[str, str],
    expected_count: int = 120_000,
    progress: Any = None,
) -> dict[str, Any]:
    """Kiểm tra một dataset E1 đã COMPLETE; không sinh hay sửa Manifest."""
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise ValueError("E1 data directory missing")
    pinned_names = {"config.json", "run_identity.json", "manifest.jsonl", "report.json"}
    if set(expected_hashes) != pinned_names:
        raise ValueError("Pinned E1 hash file set mismatch")
    for name, expected in expected_hashes.items():
        if name not in {"config.json", "run_identity.json", "manifest.jsonl", "report.json"}:
            raise ValueError(f"Unexpected pinned E1 file: {name}")

    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    identity = json.loads((root / "run_identity.json").read_text(encoding="utf-8"))
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    hashes = json.loads((root / "hashes.json").read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or report.get("requested") != expected_count or report.get("failures") != []:
        raise ValueError("E1 report is not a complete PASS run")
    if report.get("produced") != expected_count or report.get("replay_verified") != expected_count:
        raise ValueError("E1 report sample/replay count mismatch")
    if report.get("test_images_read") != 0 or report.get("training") != "NOT RUN":
        raise ValueError("E1 report does not preserve the no-test/no-training gate")
    if state != {
        "committed": expected_count,
        "report_sha256": expected_hashes["report.json"],
        "requested": expected_count,
        "status": "COMPLETE",
    }:
        raise ValueError("E1 state is not bound to the pinned COMPLETE report")
    identity_data = identity.get("identity", {})
    if identity.get("requested") != expected_count:
        raise ValueError("E1 identity quota mismatch")
    if report.get("manifest_sha256") != expected_hashes["manifest.jsonl"]:
        raise ValueError("E1 report manifest pin mismatch")
    if report.get("config_sha256") != expected_hashes["config.json"]:
        raise ValueError("E1 report config pin mismatch")
    if identity_data.get("config_sha256") != expected_hashes["config.json"]:
        raise ValueError("E1 identity config pin mismatch")
    e0 = identity_data.get("E0", {})
    if e0.get("dataset_lock_sha256") != "7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120":
        raise ValueError("E1 identity E0 lock mismatch")
    if e0.get("payload_sha256") != "PASS":
        raise ValueError("E1 identity does not record verified E0 payload")
    audit = report.get("source_audit", {})
    if audit.get("cross_split_groups") != [] or audit.get("writer_disjoint_verified") is not False:
        raise ValueError("E1 source audit is missing or inconsistent with the locked writer limitation")

    stable_hashes = hashes
    if set(stable_hashes) != set(DATASET_HASH_FILES):
        raise ValueError("E1 hashes.json file set mismatch")
    # Hash mỗi metadata artifact một lần. Manifest được hash ngay khi stream
    # các dòng bên dưới; nhờ đó không phải đọc lại file 93 MB chỉ để xác minh pin.
    for name in DATASET_HASH_FILES:
        if name == "manifest.jsonl":
            continue
        actual_hash = sha256_file(root / name)
        if actual_hash != stable_hashes[name]:
            raise ValueError(f"E1 stored file hash mismatch: {name}")
        if name in expected_hashes and actual_hash != expected_hashes[name]:
            raise ValueError(f"Pinned E1 hash mismatch: {name}")

    sample_ids: set[str] = set()
    image_paths: set[str] = set()
    class_counts = [0] * 65
    group_counts = {"single": 0, "different": 0, "repeated": 0}
    overlap_counts = {"none": 0, "low": 0, "medium": 0, "high": 0}
    manifest_digest = hashlib.sha256()
    manifest_count = 0
    db = sqlite3.connect(f"file:{root / 'journal.sqlite3'}?mode=ro", uri=True)
    records = None
    try:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("E1 journal SQLite integrity failed")
        records = db.execute("SELECT position,sample_id,record,pixel_sha FROM samples ORDER BY position")
        with (root / "manifest.jsonl").open("rb") as stream:
          for line_number, raw_line in enumerate(stream, start=1):
            manifest_digest.update(raw_line)
            line = raw_line.decode("utf-8")
            row = json.loads(line)
            sample_id = row.get("sample_id")
            class_id = row.get("class_id")
            labels = row.get("labels")
            image_name = row.get("image_path")
            if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
                raise ValueError(f"Invalid or duplicate sample_id at line {line_number}")
            if row.get("split") != "train" or type(class_id) is not int or not 0 <= class_id < 65:
                raise ValueError(f"Invalid E1 train split/class at line {line_number}")
            if type(labels) is not list or encode_labels(labels) != class_id:
                raise ValueError(f"Manifest labels/class mismatch at line {line_number}")
            if not isinstance(image_name, str):
                raise ValueError(f"Missing image_path at line {line_number}")
            relative = PurePosixPath(image_name)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "images":
                raise ValueError(f"Unsafe image_path at line {line_number}")
            if image_name in image_paths or not image_name.endswith(".png"):
                raise ValueError(f"Duplicate/invalid image_path at line {line_number}")
            image = root.joinpath(*relative.parts)
            if image.is_symlink() or not image.is_file():
                raise ValueError(f"PNG missing/hash mismatch at line {line_number}")
            try:
                image_hash = _verify_png_bytes(image)
            except (OSError, ValueError, SyntaxError, EOFError) as exc:
                raise ValueError(f"PNG contract mismatch at line {line_number}") from exc
            if image_hash != row.get("png_sha256"):
                raise ValueError(f"PNG missing/hash mismatch at line {line_number}")

            journal_row = next(records, None)
            if journal_row is None or journal_row[0] != line_number - 1 or journal_row[1] != sample_id:
                raise ValueError("E1 journal order/sample identity mismatch")
            if json.loads(journal_row[2]) != row:
                raise ValueError("E1 journal record differs from pinned Manifest")

            sample_ids.add(sample_id)
            image_paths.add(image_name)
            manifest_count += 1
            class_counts[class_id] += 1
            if len(labels) == 1:
                group_counts["single"] += 1
            elif labels[0] == labels[1]:
                group_counts["repeated"] += 1
            else:
                group_counts["different"] += 1
            overlap_bin = row.get("overlap_bin")
            if len(labels) == 2:
                if overlap_bin not in overlap_counts:
                    raise ValueError(f"Invalid pair overlap bin at line {line_number}")
                overlap_counts[overlap_bin] += 1
            elif overlap_bin is not None:
                raise ValueError(f"Single digit unexpectedly has overlap bin at line {line_number}")
            if progress is not None and line_number % 10_000 == 0:
                progress("manifest_png_hashes", line_number, expected_count)

        if manifest_count != expected_count:
            raise ValueError("Manifest row count mismatch")
        manifest_hash = manifest_digest.hexdigest()
        if manifest_hash != stable_hashes["manifest.jsonl"]:
            raise ValueError("E1 stored file hash mismatch: manifest.jsonl")
        if manifest_hash != expected_hashes["manifest.jsonl"]:
            raise ValueError("Pinned E1 hash mismatch: manifest.jsonl")
        if next(records, None) is not None:
            raise ValueError("E1 journal record count mismatch")
    finally:
        if records is not None:
            records.close()
        db.close()

    image_root = root / "images"
    disk_images: set[str] = set()
    for path in image_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlink in E1 images directory")
        if path.is_file():
            if path.suffix.lower() != ".png":
                raise ValueError("Unexpected non-PNG file in E1 images directory")
            disk_images.add(path.relative_to(root).as_posix())
    if disk_images != image_paths:
        raise ValueError("Manifest/image PNG set mismatch")
    if expected_count == 120_000:
        if group_counts != {"single": 10_000, "different": 90_000, "repeated": 20_000}:
            raise ValueError(f"E1 group quota mismatch: {group_counts}")
        expected_classes = [1000] * 10 + [2000] * 55
        if class_counts != expected_classes:
            raise ValueError("E1 class quota mismatch")
        if overlap_counts != {name: 27_500 for name in overlap_counts}:
            raise ValueError(f"E1 overlap quota mismatch: {overlap_counts}")
        if report.get("class_counts") != {str(class_id): count for class_id, count in enumerate(expected_classes)}:
            raise ValueError("E1 report class counts differ from the pinned Manifest")
        expected_report_overlap = {**overlap_counts, "single": 10_000}
        if report.get("overlap_counts") != expected_report_overlap:
            raise ValueError("E1 report overlap/group counts differ from the pinned Manifest")

    return {
        "status": "PASS",
        "samples": expected_count,
        "groups": group_counts,
        "classes": 65,
        "overlap_bins": overlap_counts,
        "manifest_sha256": expected_hashes["manifest.jsonl"],
        "config_sha256": expected_hashes["config.json"],
        "identity_sha256": expected_hashes["run_identity.json"],
    }


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Checkpoint không phải file thường: {path.name}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return validate_checkpoint(checkpoint)


def _checkpoint_pair(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    last = _load_checkpoint(directory / "last.pt")
    best = _load_checkpoint(directory / "best.pt")
    for name in ("last", "best"):
        item = last if name == "last" else best
        if not isinstance(item.get("optimizer_state"), dict):
            raise ValueError(f"{name}.pt thiếu optimizer state")
        if not item["optimizer_state"].get("state"):
            raise ValueError(f"{name}.pt không có moment optimizer để resume")
        e1_state = item.get("e1_state")
        if not isinstance(e1_state, dict):
            raise ValueError(f"{name}.pt thiếu E1 resume state")
        for key in ("config_hash", "source_tree_sha256"):
            value = e1_state.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name}.pt có {key} không hợp lệ")

    identity_fields = (
        "run_id",
        "seed",
        "code_commit",
        "config",
        "preprocessing",
        "input_size",
        "dataset_version",
        "manifest_hash",
        "class_mapping_version",
    )
    if any(last[field] != best[field] for field in identity_fields):
        raise ValueError("best.pt và last.pt không thuộc cùng run/input")
    if last["best_epoch"] != best["epoch"]:
        raise ValueError("best.pt epoch không khớp best_epoch trong last.pt")
    if last["epoch"] < best["epoch"]:
        raise ValueError("best.pt không thể mới hơn last.pt")

    history = last.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("last.pt thiếu lịch sử epoch đã hoàn thành")
    history_file = json.loads((directory / "history.json").read_text(encoding="utf-8"))
    if history_file != history or history[-1].get("epoch") != last["epoch"]:
        raise ValueError("history.json không khớp last.pt")
    if not (directory / "benchmark.json").is_file():
        raise ValueError("Thiếu benchmark.json")
    if not (directory / "best_validation.json").is_file():
        raise ValueError("Thiếu best_validation.json")
    return last, best


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def create_snapshot(run_dir: str | Path, snapshot_dir: str | Path) -> dict[str, Any]:
    """Đóng gói checkpoint epoch hoàn tất; dừng nếu nguồn thay đổi lúc copy."""
    source = Path(run_dir).resolve()
    destination = Path(snapshot_dir).resolve()
    if not source.is_dir():
        raise ValueError("Thư mục training output không tồn tại")
    if destination.exists():
        raise FileExistsError("Không ghi đè snapshot checkpoint cũ")
    last, _ = _checkpoint_pair(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        for name in CHECKPOINT_FILES:
            source_file = source / name
            before = sha256_file(source_file)
            shutil.copyfile(source_file, staging / name)
            after = sha256_file(source_file)
            copied = sha256_file(staging / name)
            if before != after or copied != before:
                raise RuntimeError(f"Checkpoint đổi trong khi tạo snapshot: {name}")

        copied_last, _ = _checkpoint_pair(staging)
        if copied_last["epoch"] != last["epoch"] or copied_last["run_id"] != last["run_id"]:
            raise RuntimeError("Snapshot metadata đổi trong khi sao chép")
        receipt = {
            "schema": SNAPSHOT_SCHEMA,
            "run_id": last["run_id"],
            "epoch": last["epoch"],
            "best_epoch": last["best_epoch"],
            "manifest_sha256": last["manifest_hash"],
            "config_sha256": last["e1_state"]["config_hash"],
            "source_tree_sha256": last["e1_state"]["source_tree_sha256"],
            "optimizer_state_present": True,
            "files": {name: sha256_file(staging / name) for name in CHECKPOINT_FILES},
        }
        _atomic_json(staging / "checkpoint_receipt.json", receipt)
        _atomic_json(staging / "checkpoint_receipt.sha256", {"sha256": sha256_file(staging / "checkpoint_receipt.json")})
        verify_snapshot(staging)
        os.replace(staging, destination)
        return receipt
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def create_snapshot_when_ready(
    run_dir: str | Path,
    snapshot_dir: str | Path,
    *,
    attempts: int = 12,
    retry_delay_seconds: float = 2.0,
    sleep_fn: Any,
) -> dict[str, Any]:
    """Wait briefly for the runner's sequential epoch files to become consistent.

    The training runner atomically replaces last.pt, then writes history and
    best_validation.json. A polling notebook can observe that short interval;
    retrying a bounded number of times avoids treating this normal write order
    as corruption while still failing closed if a complete epoch never appears.
    """
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    if type(retry_delay_seconds) not in (int, float) or retry_delay_seconds < 0:
        raise ValueError("retry_delay_seconds must be non-negative")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return create_snapshot(run_dir, snapshot_dir)
        except (OSError, ValueError, RuntimeError, EOFError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 == attempts:
                break
            sleep_fn(retry_delay_seconds)
    assert last_error is not None
    raise RuntimeError(
        f"No consistent completed epoch became available after {attempts} checks"
    ) from last_error


def verify_snapshot(snapshot_dir: str | Path) -> dict[str, Any]:
    """Xác minh mọi byte và metadata trong snapshot trước upload/resume."""
    directory = Path(snapshot_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Snapshot phải là thư mục thường")
    names = {item.name for item in directory.iterdir()}
    if names != SNAPSHOT_FILES:
        raise ValueError(f"Tập file snapshot sai; nhận được {sorted(names)}")
    receipt_path = directory / "checkpoint_receipt.json"
    sidecar = json.loads((directory / "checkpoint_receipt.sha256").read_text(encoding="utf-8"))
    if sidecar != {"sha256": sha256_file(receipt_path)}:
        raise ValueError("SHA receipt sai")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != SNAPSHOT_SCHEMA or receipt.get("optimizer_state_present") is not True:
        raise ValueError("Snapshot receipt/version không hợp lệ")
    if set(receipt.get("files", {})) != set(CHECKPOINT_FILES):
        raise ValueError("Receipt thiếu hoặc thừa artifact")
    for name, expected in receipt["files"].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Checksum snapshot sai: {name}")
    last, best = _checkpoint_pair(directory)
    expected_metadata = {
        "run_id": last["run_id"],
        "epoch": last["epoch"],
        "best_epoch": last["best_epoch"],
        "manifest_sha256": last["manifest_hash"],
        "config_sha256": last["e1_state"]["config_hash"],
        "source_tree_sha256": last["e1_state"]["source_tree_sha256"],
    }
    if any(receipt.get(field) != value for field, value in expected_metadata.items()):
        raise ValueError("Receipt không khớp checkpoint")
    if best["epoch"] != receipt["best_epoch"]:
        raise ValueError("Best checkpoint không khớp receipt")
    return receipt


def restore_snapshot(snapshot_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Khôi phục bản snapshot đã verify vào output mới, không sửa nguồn."""
    receipt = verify_snapshot(snapshot_dir)
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError("Không ghi đè output training; chọn thư mục mới")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for name in CHECKPOINT_FILES:
            shutil.copyfile(Path(snapshot_dir) / name, destination / name)
        copied = _checkpoint_pair(destination)[0]
        if copied["epoch"] != receipt["epoch"] or copied["run_id"] != receipt["run_id"]:
            raise RuntimeError("Khôi phục checkpoint không khớp receipt")
    except Exception:
        shutil.rmtree(destination)
        raise
    return receipt


_KAGGLE_DATASET_ROOT_AUX_FILES = {"README.md", "README.txt", "dataset-metadata.json"}


def _checkpoint_dataset_files(root: str | Path) -> list[Path]:
    """Liệt kê file remote an toàn; chỉ cho tài liệu mặc định tại root."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Checkpoint read-back root missing or linked")
    files = []
    for base, directories, filenames in os.walk(root, followlinks=False):
        base = Path(base)
        for name in directories:
            if (base / name).is_symlink():
                raise ValueError("Symlink directory in Kaggle checkpoint read-back")
        for name in filenames:
            path = base / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Symlink or non-file in Kaggle checkpoint read-back")
            if name in _KAGGLE_DATASET_ROOT_AUX_FILES and path.parent != root:
                raise ValueError("Kaggle dataset auxiliary file must be at read-back root")
            files.append(path)
    for name in _KAGGLE_DATASET_ROOT_AUX_FILES:
        if sum(path.name == name for path in files) > 1:
            raise ValueError(f"Kaggle dataset has duplicate auxiliary file: {name}")
    return files


def normalize_downloaded_snapshot(download_root: str | Path, destination: str | Path) -> Path:
    """Lấy snapshot hợp lệ; cho phép tối đa một README.md/txt ở root."""
    root = Path(download_root)
    all_files = _checkpoint_dataset_files(root)
    allowed = SNAPSHOT_FILES | _KAGGLE_DATASET_ROOT_AUX_FILES
    if any(path.name not in allowed for path in all_files):
        raise ValueError("Checkpoint sink có file ngoài allowlist")
    receipts = [path for path in all_files if path.name == "checkpoint_receipt.json"]
    if len(receipts) != 1:
        raise ValueError("Checkpoint sink cần đúng một checkpoint receipt")
    parent = receipts[0].parent
    snapshot_files = [path for path in all_files if path.name in SNAPSHOT_FILES]
    if any(path.parent != parent for path in snapshot_files):
        raise ValueError("Checkpoint snapshot files must share one directory")
    if {path.name for path in snapshot_files} != SNAPSHOT_FILES or len(snapshot_files) != len(SNAPSHOT_FILES):
        raise ValueError("Checkpoint sink snapshot file set thiếu hoặc trùng")
    target = Path(destination)
    if target.exists():
        raise FileExistsError("Không ghi đè snapshot download")
    target.mkdir(parents=True, exist_ok=False)
    try:
        for name in SNAPSHOT_FILES:
            source = parent / name
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"Snapshot download thiếu hoặc có symlink: {name}")
            shutil.copyfile(source, target / name)
        verify_snapshot(target)
        return target
    except Exception:
        shutil.rmtree(target)
        raise


def verify_private_dataset_metadata(metadata: Any) -> None:
    """Fail-closed trừ khi Kaggle API trả metadata xác nhận is_private=True."""
    if isinstance(metadata, dict):
        # Kaggle API 2.x writes DatasetMetadataResponse.info as the root JSON,
        # while some wrappers retain the response's outer ``info`` object.
        inner = metadata.get("info", metadata)
        privacy = inner.get("is_private", inner.get("isPrivate")) if isinstance(inner, dict) else None
    else:
        privacy = getattr(metadata, "is_private", getattr(metadata, "isPrivate", None))
    if privacy is not True:
        raise ValueError("Kaggle checkpoint dataset privacy is not verified Private")


_SINK_READY = {"READY", "COMPLETE", "COMPLETED", "SUCCESS"}
_SINK_PENDING = {"PENDING", "PROCESSING", "QUEUED", "RUNNING", "UPLOADING"}
_SINK_ALLOWED_FILES = {"checkpoint_receipt.json", "checkpoint_receipt.sha256", *_KAGGLE_DATASET_ROOT_AUX_FILES}


def _sink_state(value: Any) -> str:
    """Validate privacy and normalize Kaggle API 2.x dataset status."""
    if not isinstance(value, dict):
        raise ValueError("Kaggle checkpoint sink state must be a metadata/status object")
    metadata = value.get("metadata", value)
    verify_private_dataset_metadata(metadata)
    status = value.get("status")
    status = str(getattr(status, "value", status)).strip().upper() if status is not None else ""
    if status not in _SINK_READY | _SINK_PENDING:
        raise ValueError("Kaggle checkpoint sink has unknown or failed status")
    return status


def _validate_attempts(attempts: int) -> None:
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("Checkpoint polling attempts must be a positive integer")


def _download_fresh(download: Any, handle: str, parent: Path, attempt: int) -> Path:
    """Download latest into a unique, previously absent directory (no shared cache path)."""
    parent.mkdir(parents=True, exist_ok=False)
    target = parent / f"fresh-{attempt:02d}-{os.urandom(8).hex()}"
    if target.exists():
        raise FileExistsError("Refusing to reuse a checkpoint read-back directory")
    result = download(handle, target)
    root = Path(result) if result is not None else target
    if not root.exists():
        root = target
    resolved_target = target.resolve()
    resolved_root = root.resolve()
    try:
        resolved_root.relative_to(resolved_target)
    except ValueError as exc:
        raise ValueError("Kaggle download escaped its unique read-back directory") from exc
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlink in Kaggle checkpoint read-back")
    return root


def _wait_ready(state_info: Any, handle: str, *, attempts: int, sleep_fn: Any) -> str:
    _validate_attempts(attempts)
    last = "dataset status not available"
    for attempt in range(attempts):
        status = _sink_state(state_info(handle))
        if status in _SINK_READY:
            return status
        last = status
        if attempt + 1 < attempts:
            sleep_fn(min(5 * (attempt + 1), 30))
    raise RuntimeError(f"Kaggle checkpoint sink did not become ready after {attempts} polls: {last}")


def _find_unique_probe_receipt(remote: Path) -> Path:
    receipt_files = [p for p in remote.rglob("checkpoint_receipt.json") if p.is_file() and not p.is_symlink()]
    if len(receipt_files) != 1:
        raise ValueError("Checkpoint storage probe receipt missing or ambiguous")
    return receipt_files[0]


def _verify_probe_readback(remote: Path, expected: dict[str, Any], expected_raw: bytes, run_id: str) -> str:
    all_files = _checkpoint_dataset_files(remote)
    if any(path.name not in _SINK_ALLOWED_FILES for path in all_files):
        raise ValueError("Checkpoint storage probe found unexpected files")
    receipt_path = _find_unique_probe_receipt(remote)
    actual_raw = receipt_path.read_bytes()
    actual = json.loads(actual_raw)
    sidecars = [path for path in all_files if path.name == "checkpoint_receipt.sha256"]
    if len(sidecars) != 1 or sidecars[0].parent != receipt_path.parent:
        raise ValueError("Checkpoint storage probe SHA sidecar missing or ambiguous")
    sidecar_path = sidecars[0]
    if not sidecar_path.is_file() or sidecar_path.is_symlink():
        raise ValueError("Checkpoint storage probe SHA sidecar missing")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256(expected_raw).hexdigest()
    if actual != expected or actual.get("run_id") != run_id or actual_raw != expected_raw:
        raise ValueError("Checkpoint storage probe receipt/run_id mismatch")
    if sidecar != {"sha256": expected_sha} or hashlib.sha256(actual_raw).hexdigest() != expected_sha:
        raise ValueError("Checkpoint storage probe SHA-256 mismatch")
    return expected_sha


def probe_checkpoint_sink(
    *,
    handle: str,
    run_id: str,
    upload: Any,
    download: Any,
    state_info: Any,
    scratch_root: str | Path,
    attempts: int = 12,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Upload once, then poll latest with fresh downloads until the exact nonce round-trips."""
    if not isinstance(handle, str) or handle.count("/") != 1:
        raise ValueError("Kaggle checkpoint dataset handle must be owner/slug")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Checkpoint probe requires a run_id")
    _validate_attempts(attempts)
    root = Path(scratch_root)
    root.mkdir(parents=True, exist_ok=False)
    probe_dir = root / "probe-upload"
    probe_dir.mkdir()
    probe = {"schema": "e1-kaggle-storage-probe-v1", "run_id": run_id, "nonce": os.urandom(16).hex()}
    raw = json.dumps(probe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (probe_dir / "checkpoint_receipt.json").write_bytes(raw)
    (probe_dir / "checkpoint_receipt.sha256").write_text(
        json.dumps({"sha256": hashlib.sha256(raw).hexdigest()}, sort_keys=True), encoding="utf-8"
    )
    try:
        initial_status = _wait_ready(state_info, handle, attempts=attempts, sleep_fn=sleep_fn)
        # Upload exactly once. Retries below only poll/read; they never overwrite or re-upload.
        upload(handle, probe_dir)
        last_error = "fresh read-back has not appeared"
        observed_status = initial_status
        for attempt in range(attempts):
            attempt_root = root / f"poll-{attempt:02d}"
            try:
                observed_status = _sink_state(state_info(handle))
            except ValueError:
                raise
            except Exception as exc:
                observed_status = "UNAVAILABLE"
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if observed_status not in _SINK_READY:
                    last_error = f"dataset status is {observed_status}"
                else:
                    try:
                        remote = _download_fresh(download, handle, attempt_root, attempt)
                        probe_sha = _verify_probe_readback(remote, probe, raw, run_id)
                        return {"status": "PASS", "run_id": run_id, "sink_status": observed_status,
                                "probe_sha256": probe_sha, "readback_attempts": attempt + 1}
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                sleep_fn(min(5 * (attempt + 1), 30))
        raise RuntimeError(f"Checkpoint storage round-trip failed after {attempts} polls (status={observed_status}): {last_error}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def inspect_checkpoint_sink_for_new_run(
    *,
    handle: str,
    run_id: str,
    download: Any,
    state_info: Any,
    scratch_root: str | Path,
    attempts: int = 8,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Inspect latest sink safely; never probe over an existing training checkpoint."""
    _validate_attempts(attempts)
    root = Path(scratch_root)
    root.mkdir(parents=True, exist_ok=False)
    last_error = "no readable latest dataset"
    try:
        for attempt in range(attempts):
            try:
                status = _sink_state(state_info(handle))
            except ValueError:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if status not in _SINK_READY:
                    last_error = f"latest dataset is not ready: {status}"
                else:
                    try:
                        remote = _download_fresh(download, handle, root / f"inspect-{attempt:02d}", attempt)
                        files = _checkpoint_dataset_files(remote)
                        break
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                sleep_fn(min(5 * (attempt + 1), 30))
        else:
            raise RuntimeError(f"Could not inspect checkpoint sink after {attempts} polls: {last_error}")
        if any(path.name in CHECKPOINT_FILES for path in files):
            raise ValueError("Sink already contains a training checkpoint; choose resume")
        if any(path.name not in _SINK_ALLOWED_FILES for path in files):
            raise ValueError("New-run sink contains unexpected files; select a fresh private sink or resume")
        receipts = [path for path in files if path.name == "checkpoint_receipt.json"]
        if len(receipts) > 1:
            raise ValueError("New-run sink has multiple receipts")
        sidecars = [path for path in files if path.name == "checkpoint_receipt.sha256"]
        if len(sidecars) > 1:
            raise ValueError("New-run sink has multiple receipt SHA sidecars")
        recoverable_partial = bool(sidecars) != bool(receipts)
        if receipts:
            receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
            if receipt.get("schema") == SNAPSHOT_SCHEMA:
                raise ValueError("Sink already contains a training checkpoint; choose resume")
            if receipt.get("schema") != "e1-kaggle-storage-probe-v1" or receipt.get("run_id") != run_id:
                raise ValueError("Sink has a probe or run for a different run_id")
            if not isinstance(receipt.get("nonce"), str) or len(receipt["nonce"]) != 32:
                raise ValueError("Existing sink probe receipt is malformed")
            if sidecars:
                try:
                    sidecar = json.loads(sidecars[0].read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    sidecar = None
                if sidecar != {"sha256": sha256_file(receipts[0])}:
                    recoverable_partial = True
            else:
                recoverable_partial = True
        elif files and any(path.name not in _KAGGLE_DATASET_ROOT_AUX_FILES for path in files):
            raise ValueError("Checkpoint sink has ambiguous content")
        return {"status": "PASS", "sink_status": status, "existing_probe": bool(receipts),
                "recoverable_partial_probe": recoverable_partial}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def publish_snapshot_round_trip(
    *,
    handle: str,
    snapshot_dir: str | Path,
    expected_receipt: dict[str, Any],
    upload: Any,
    download: Any,
    state_info: Any,
    scratch_root: str | Path,
    attempts: int = 20,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Upload once, then prove the exact snapshot is readable from a fresh latest download."""
    _validate_attempts(attempts)
    local_receipt = verify_snapshot(snapshot_dir)
    if local_receipt != expected_receipt:
        raise ValueError("Local snapshot receipt differs from expected checkpoint")
    initial_status = _wait_ready(state_info, handle, attempts=attempts, sleep_fn=sleep_fn)
    upload(handle, Path(snapshot_dir))
    root = Path(scratch_root)
    root.mkdir(parents=True, exist_ok=False)
    last_error = "fresh snapshot is not yet readable"
    observed_status = initial_status
    try:
        for attempt in range(attempts):
            attempt_root = root / f"poll-{attempt:02d}"
            try:
                observed_status = _sink_state(state_info(handle))
            except ValueError:
                raise
            except Exception as exc:
                observed_status = "UNAVAILABLE"
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if observed_status not in _SINK_READY:
                    last_error = f"dataset status is {observed_status}"
                else:
                    try:
                        remote_root = _download_fresh(download, handle, attempt_root, attempt)
                        normalized = normalize_downloaded_snapshot(remote_root, attempt_root / "normalized")
                        actual = verify_snapshot(normalized)
                        if actual == local_receipt:
                            return {**actual, "sink_status": observed_status, "readback_attempts": attempt + 1}
                        last_error = "latest remote snapshot receipt/checksums differ from local snapshot"
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                sleep_fn(min(5 * (attempt + 1), 30))
        raise RuntimeError(f"Checkpoint round-trip failed after {attempts} polls (status={observed_status}): {last_error}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def download_latest_snapshot(
    *,
    handle: str,
    download: Any,
    state_info: Any,
    destination: str | Path,
    scratch_root: str | Path,
    attempts: int = 12,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Read and verify the current checkpoint snapshot without relying on unsupported version APIs."""
    _validate_attempts(attempts)
    target = Path(destination)
    if target.exists():
        raise FileExistsError("Refusing to overwrite a local checkpoint snapshot")
    target.parent.mkdir(parents=True, exist_ok=True)
    root = Path(scratch_root)
    root.mkdir(parents=True, exist_ok=False)
    last_error = "latest checkpoint is not yet readable"
    status = ""
    try:
        for attempt in range(attempts):
            attempt_root = root / f"poll-{attempt:02d}"
            try:
                status = _sink_state(state_info(handle))
            except ValueError:
                raise
            except Exception as exc:
                status = "UNAVAILABLE"
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if status not in _SINK_READY:
                    last_error = f"dataset status is {status}"
                else:
                    try:
                        remote = _download_fresh(download, handle, attempt_root, attempt)
                        normalized = normalize_downloaded_snapshot(remote, attempt_root / "normalized")
                        receipt = verify_snapshot(normalized)
                        shutil.move(str(normalized), str(target))
                        return {**receipt, "sink_status": status, "readback_attempts": attempt + 1}
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                sleep_fn(min(5 * (attempt + 1), 30))
        raise RuntimeError(f"Checkpoint read-back failed after {attempts} polls (status={status}): {last_error}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
        if not target.exists():
            shutil.rmtree(target, ignore_errors=True)

